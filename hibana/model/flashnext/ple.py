# SPDX-License-Identifier: Apache-2.0
"""Prefix-lookup n-gram embeddings (the PLE before decoder layer 1).

Each token reads 16 rows of a 320M-row FP8 table (8 heads for bigrams, 8 for trigrams; 160 bytes
per row): hash(token, previous tokens) mod the head's vocabulary plus the head's offset. The table
stays on the host as memory maps of the checkpoint's shards; the page cache holds the hot rows. On two Sparks
each rank instead holds its half of the heads in device memory and the ranks all-gather the rows.
The rows project to a key per residual stream and one value; a per-stream gate from the key and
the stream's own norm scales the value, and a depth-wise causal convolution over time (kernel 4,
dilation 3) adds a short-range mix. The convolution's nine-row window per sequence is per-slot
state next to the GDN states.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROW_BYTES = 160
_PAGE = mmap.PAGESIZE
_NATIVE_SRC = Path(__file__).resolve().parents[2] / "kernels" / "csrc" / "ple_gather.cpp"
_native_module = None


def _native():
    """The native gather (kernels/csrc/ple_gather.cpp), built on first use like the CUDA kernels."""
    global _native_module
    if _native_module is None:
        import hashlib
        from torch.utils.cpp_extension import load
        revision = hashlib.sha256(_NATIVE_SRC.read_bytes()).hexdigest()[:16]
        _native_module = load(name=f"hibana_ple_gather_{revision}", sources=[str(_NATIVE_SRC)], extra_cflags=["-O3"], verbose=False)
    return _native_module


class PleTable:
    """The FP8 shards on the host: file descriptors for `gather`, which reads the rows a step needs, and memory maps
    for the reference gather. A token's sixteen rows are scattered over the 51 GB table, so a serial gather pays
    sixteen NVMe latencies when they are not in the page cache (several milliseconds per step); `gather` overlaps
    them across a native thread pool."""

    THREADS = 64  # the gather's pool: enough reads in flight to overlap the misses' NVMe latency

    def __init__(self, snap: Path, weight_map: dict[str, str], name: str, shards: int, row_bytes: int = ROW_BYTES):
        # One row is a token's whole n-gram vector at FP8: `heads * row_bytes == ple_embed_dim` (the forward
        # reshapes the gathered rows to [T, ple_dim]). 3.8fn's 16 heads x 160 B = 2560, Qwen4-35B-A3B's
        # 16 x 128 B = 2048, so the width follows the checkpoint rather than this module's default.
        self.row_bytes = row_bytes
        self.maps: list[np.memmap] = []
        self.fds: list[int] = []
        self.offsets: list[int] = []  # byte offset of each shard's first row within its file
        self.hits = self.misses = 0  # rows read from the page cache / blocking
        self._prefetcher = None  # one background thread for `prefetch`, started on first use
        starts = []
        rows = 0
        opened: dict[str, tuple[int, dict]] = {}
        for i in range(shards):
            tensor = f"{name}.shard_{i}.weight"
            file = weight_map[tensor]
            if file not in opened:
                with open(snap / file, "rb") as fh:
                    (n,) = struct.unpack("<Q", fh.read(8))
                    header = json.loads(fh.read(n))
                opened[file] = (8 + n, header)
            base, header = opened[file]
            meta = header[tensor]
            if meta["dtype"] != "F8_E4M3" or meta["shape"][1] != self.row_bytes:
                raise ValueError(f"unexpected PLE shard layout for {tensor}: {meta}")
            begin, end = meta["data_offsets"]
            count = meta["shape"][0]
            if end - begin != count * self.row_bytes:
                raise ValueError(f"PLE shard {tensor} byte extent mismatch")
            self.maps.append(np.memmap(snap / file, dtype=np.uint8, mode="r", offset=base + begin, shape=(count, self.row_bytes)))
            self.fds.append(os.open(snap / file, os.O_RDONLY))
            self.offsets.append(base + begin)
            starts.append(rows)
            rows += count
        self.starts = np.asarray(starts, dtype=np.int64)
        self.rows = rows
        for m in self.maps:
            m._mmap.madvise(mmap.MADV_RANDOM)  # a fault reads its own page, not a readahead window of neighbours
        self._fds_t = torch.tensor(self.fds, dtype=torch.int32)
        self._offsets_t = torch.tensor(self.offsets, dtype=torch.int64)
        self._starts_t = torch.from_numpy(self.starts.copy())

    def gather(self, rows: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """rows: int64 array of any shape -> uint8 [..., row_bytes] (into `out` when given, contiguous), read by the
        native pool without the GIL (kernels/csrc/ple_gather.cpp): `preadv2(RWF_NOWAIT)` copies the rows the page cache
        holds, then the others are read blocking, one per pool thread, so their NVMe latencies overlap. A filesystem
        that refuses RWF_NOWAIT (ZFS) sends every row to the blocking pass."""
        flat = rows.reshape(-1)
        n = flat.shape[0]
        out = np.empty((n, self.row_bytes), dtype=np.uint8) if out is None else out.reshape(n, self.row_bytes)
        if n:
            shard = np.searchsorted(self.starts, flat, side="right") - 1
            local = flat - self.starts[shard]
            hits, misses, errors = _native().gather(self._fds_t, self._offsets_t, torch.from_numpy(shard.astype(np.int64)),
                                                    torch.from_numpy(local.astype(np.int64)), torch.from_numpy(out), self.THREADS)
            if errors:
                raise OSError(f"PLE gather: {errors} of {n} rows could not be read")
            self.hits += hits
            self.misses += misses
        return out.reshape(*rows.shape, self.row_bytes)

    def prefetch(self, rows: np.ndarray) -> None:
        """Start reading `rows` into the page cache without waiting: `POSIX_FADV_WILLNEED` on each distinct page
        they touch, from a background thread. The kernel queues the reads and returns, so a later gather of the
        same rows finds them cached instead of waiting on the NVMe."""
        rows = np.array(rows, dtype=np.int64).reshape(-1)  # a copy: the caller's array may change
        if rows.size == 0:
            return
        if self._prefetcher is None:
            from concurrent.futures import ThreadPoolExecutor
            self._prefetcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-prefetch")
        self._prefetcher.submit(self._advise, rows)

    def _advise(self, rows: np.ndarray) -> None:
        """The distinct pages of `rows` (both pages of a row across a page boundary), each advised once."""
        flat = np.unique(rows)
        shard = np.searchsorted(self.starts, flat, side="right") - 1
        first = np.asarray(self.offsets, dtype=np.int64)[shard] + (flat - self.starts[shard]) * self.row_bytes
        pages = np.concatenate([first & -_PAGE, (first + self.row_bytes - 1) & -_PAGE])
        keys = np.unique(np.stack([np.concatenate([shard, shard]), pages], 1), axis=0)
        fds, advise, page, need = self.fds, os.posix_fadvise, _PAGE, os.POSIX_FADV_WILLNEED
        for s, offset in keys.tolist():
            advise(fds[s], offset, page, need)

    def copy_rows(self, first: int, out: torch.Tensor, chunk_bytes: int = 256 << 20) -> None:
        """Rows first .. first + len(out) into `out` (uint8 [n, row_bytes], any device), shard by shard: large sequential
        reads into a pinned buffer (the maps are MADV_RANDOM, which would fault one page at a time), and each range's
        pages leave the page cache once copied."""
        n = out.shape[0]
        step = max(1, chunk_bytes // self.row_bytes)
        stage = torch.empty((step, self.row_bytes), dtype=torch.uint8, pin_memory=out.is_cuda)
        flat = memoryview(stage.numpy().reshape(-1))
        done = 0
        for s in range(len(self.maps)):
            lo, count = int(self.starts[s]), self.maps[s].shape[0]
            a, b = max(first, lo), min(first + n, lo + count)
            if a >= b:
                continue
            fd, start = self.fds[s], self.offsets[s] + (a - lo) * self.row_bytes
            os.posix_fadvise(fd, start, (b - a) * self.row_bytes, os.POSIX_FADV_SEQUENTIAL)
            for i in range(a, b, step):
                j = min(i + step, b)
                want, got = (j - i) * self.row_bytes, 0
                while got < want:
                    r = os.preadv(fd, [flat[got:want]], start + (i - a) * self.row_bytes + got)
                    if r <= 0:
                        raise OSError(f"PLE shard {s}: short read at row {i}")
                    got += r
                out[i - first:j - first].copy_(stage[:j - i])
                done += j - i
            os.posix_fadvise(fd, start, (b - a) * self.row_bytes, os.POSIX_FADV_DONTNEED)
        if done != n:
            raise ValueError(f"PLE rows {first}..{first + n} run past the table ({self.rows} rows)")

    def gather_mapped(self, rows: np.ndarray) -> np.ndarray:
        """The memory-map gather (serial page faults); kept as the reference for tests."""
        flat = rows.reshape(-1)
        out = np.empty((flat.shape[0], self.row_bytes), dtype=np.uint8)
        shard = np.searchsorted(self.starts, flat, side="right") - 1
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            out[sel] = self.maps[s][flat[sel] - self.starts[s]]
        return out.reshape(*rows.shape, self.row_bytes)


class ResidentRows:
    """A tensor-parallel rank's share of the PLE heads in device memory. Rank r of n holds heads
    [r * heads / n, (r + 1) * heads / n), whose rows are one contiguous region of the table (each head's vocabulary
    follows the last's): 23.8 GiB of the 47.7 on each of two Sparks. A forward's rows gather on the device and the
    ranks all-gather them, so every rank sees the bytes the host gather reads and nothing waits on the disk."""

    def __init__(self, table: PleTable, offsets: torch.Tensor, vocab_sizes: torch.Tensor, rank: int, size: int,
                 device: torch.device, log=print):
        from hibana.distributed import div_even
        heads = len(vocab_sizes)
        per = div_even(heads, size)
        self.heads, self.per, self.h0 = heads, per, rank * per
        h1 = self.h0 + per
        if any(int(offsets[h + 1]) != int(offsets[h] + vocab_sizes[h]) for h in range(self.h0, h1 - 1)):
            raise ValueError("PLE heads of one rank must be contiguous in the table")
        self.base = int(offsets[self.h0])
        self.row_bytes = table.row_bytes
        n = int(offsets[h1 - 1] + vocab_sizes[h1 - 1]) - self.base
        started = time.perf_counter()
        self.rows = torch.empty((n, self.row_bytes), dtype=torch.uint8, device=device)
        table.copy_rows(self.base, self.rows)
        log(f"  PLE: heads {self.h0}-{h1 - 1} resident on this rank ({n * self.row_bytes / 2**30:.1f} GiB, "
            f"{time.perf_counter() - started:.0f}s)")

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """ids int64 [N, heads] (table rows, host or device) -> device uint8 [N, heads, row_bytes]: this rank's heads
        from its rows, the others' through one all-gather (skipped on single-rank for zero-overhead CUDA Graph)."""
        local = ids[:, self.h0:self.h0 + self.per]
        if local.device != self.rows.device:
            local = local.to(self.rows.device, non_blocking=True)
        if self.base:
            local = local - self.base
        part = self.rows.index_select(0, local.reshape(-1)).view(ids.shape[0], self.per * self.row_bytes)
        if self.per == self.heads:
            return part.view(ids.shape[0], self.heads, self.row_bytes)
        from hibana.distributed import all_gather
        return all_gather(part).view(ids.shape[0], self.heads, self.row_bytes)



class PleGpuLruCache:
    """SlackTier (arXiv:2611.13413) bounded GPU row-level 8-way exact LRU cache for PLE tables.

    Holds ~1 GiB of hot FP8 PLE rows directly in GPU memory (e.g. ~8.3M rows for Qwen4 at 128 B/row)
    with a zero-GIL C++ 8-way LRU tag directory and NVMe cold fallback (`PleTable`). Inside CUDA Graphs
    (`decode` and `verify`), `gather_slots` performs a single in-graph `index_select` with zero host sync
    and bit-exact output (`max_abs_diff == 0.0` vs full `ResidentRows`).
    """

    WAYS = 8
    DEFAULT_MAX_OVERFLOW = 4096
    PREFILL_CHUNK_ROWS = 16384

    def __init__(self, table: PleTable, budget_mb: int, device: torch.device,
                 max_overflow: int | None = None, log=print):
        if budget_mb <= 0:
            raise ValueError(f"PleGpuLruCache budget_mb must be > 0, got {budget_mb}")
        self.table = table
        self.budget_mb = int(budget_mb)
        self.device = torch.device(device)
        self.row_bytes = table.row_bytes
        budget_bytes = self.budget_mb * 1024 * 1024
        if max_overflow is None:
            # Cap overflow at 4096 rows (0.5 MiB for Qwen4) or <= 1/8 of tiny test budgets
            max_overflow = min(self.DEFAULT_MAX_OVERFLOW, max(64, budget_bytes // (8 * self.row_bytes)))
        self.max_overflow = int(max_overflow)
        overflow_bytes = self.max_overflow * self.row_bytes
        headroom_bytes = min(4 * 1024 * 1024, budget_bytes // 16)
        usable_bytes = max(self.WAYS * self.row_bytes, budget_bytes - overflow_bytes - headroom_bytes)
        self.num_sets = max(1, usable_bytes // (self.WAYS * self.row_bytes))
        self.cache_slots = self.num_sets * self.WAYS
        self.total_slots = self.cache_slots + self.max_overflow
        started = time.perf_counter()
        self.data = torch.zeros((self.total_slots, self.row_bytes), dtype=torch.uint8, device=self.device)
        self.dir = _native().PleLruDir(self.num_sets, self.max_overflow)
        self._pin = self.device.type == "cuda"
        self._slots_pin: torch.Tensor | None = None
        self._miss_slots_pin: torch.Tensor | None = None
        self._miss_rows_pin: torch.Tensor | None = None
        self._dev_miss_slots: torch.Tensor | None = None
        self._dev_miss_rows: torch.Tensor | None = None
        self._col_slots_cpu: torch.Tensor | None = None
        self._upload_event = torch.cuda.Event() if self._pin else None
        self._upload_pending = False
        self.graph_gathers = 0
        if log is not None:
            log(f"  PLE: SlackTier GPU LRU cache ({self.bytes / 2**20:.1f} MiB, "
                f"{self.cache_slots:,} rows = {self.num_sets:,}x{self.WAYS}-way + {self.max_overflow} overflow, "
                f"{time.perf_counter() - started:.2f}s)")

    @property
    def bytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    def _wait_staging(self) -> None:
        if self._upload_pending and self._upload_event is not None:
            if not self._upload_event.query():
                self._upload_event.synchronize()
            self._upload_pending = False

    def _ensure_staging(self, n: int) -> None:
        if self._slots_pin is None or self._slots_pin.shape[0] < n:
            cap = max(n, 4096)
            self._slots_pin = torch.empty(cap, dtype=torch.int64, pin_memory=self._pin)
            self._miss_slots_pin = torch.empty(cap, dtype=torch.int64, pin_memory=self._pin)
            self._miss_rows_pin = torch.empty((cap, self.row_bytes), dtype=torch.uint8, pin_memory=self._pin)
            self._dev_miss_slots = torch.empty(cap, dtype=torch.int64, device=self.device)
            self._dev_miss_rows = torch.empty((cap, self.row_bytes), dtype=torch.uint8, device=self.device)

    def _scatter_misses(self, n_misses: int) -> None:
        if n_misses <= 0:
            return
        dev_ms = self._dev_miss_slots[:n_misses]
        dev_mr = self._dev_miss_rows[:n_misses]
        dev_ms.copy_(self._miss_slots_pin[:n_misses], non_blocking=True)
        dev_mr.copy_(self._miss_rows_pin[:n_misses], non_blocking=True)
        self.data.index_copy_(0, dev_ms, dev_mr)

    def gather_slots(self, slots_dev: torch.Tensor) -> torch.Tensor:
        """CUDA-Graph-safe in-graph lookup from the GPU LRU cache: zero host sync, bit-exact."""
        self.graph_gathers += 1
        return self.data.index_select(0, slots_dev.reshape(-1)).view(*slots_dev.shape, self.row_bytes)

    def fill_slots(self, out_slots_dev: torch.Tensor, row_ids: torch.Tensor) -> None:
        """Resolve `row_ids` (host int64 [..., heads]), fill misses into GPU cache, upload slots into `out_slots_dev`."""
        flat = row_ids.to(dtype=torch.int64, device="cpu").reshape(-1).contiguous()
        n = flat.numel()
        if n == 0:
            return
        self._wait_staging()
        self._ensure_staging(n)
        n_m, _h, _m, _ev, _ov, pc_hits, nvme_reads, errors = self.dir.lookup_and_gather(
            self.table._fds_t, self.table._offsets_t, self.table._starts_t,
            flat, self._slots_pin[:n], self._miss_slots_pin[:n], self._miss_rows_pin[:n],
            self.table.THREADS, True,
        )
        if errors:
            raise OSError(f"PLE LRU gather: {errors} of {n_m} missed rows could not be read")
        self.table.hits += pc_hits
        self.table.misses += nvme_reads
        self._scatter_misses(n_m)
        out_slots_dev.copy_(self._slots_pin[:n].view_as(out_slots_dev), non_blocking=True)
        if self._upload_event is not None:
            self._upload_event.record()
            self._upload_pending = True

    def stream_verify_slots(self, out_slots_dev: torch.Tensor, reqs, columns, k: int,
                            ple_layer, eos: int, histories: list[list[int]]) -> None:
        """Stream verify columns 0..k into the GPU LRU cache overlapping NVMe misses with draft steps."""
        b, heads = len(reqs), ple_layer.heads
        n = b * (k + 1) * heads
        self._wait_staging()
        self._ensure_staging(n)
        col_n = b * heads
        if self._col_slots_cpu is None or self._col_slots_cpu.shape[0] < col_n:
            self._col_slots_cpu = torch.empty(max(col_n, 256), dtype=torch.int64)
        col_slots = self._col_slots_cpu[:col_n]
        slots_3d = self._slots_pin[:n].view(b, k + 1, heads)
        seqs = np.empty((b, k + 3), dtype=np.int64)
        seqs[:, :3] = histories
        m_off = 0
        for j in range(k + 1):
            if j:
                seqs[:, j + 2] = columns.column(j - 1)
            col_rids = torch.from_numpy(
                ple_layer.column_ids(seqs[:, j + 2], seqs[:, j + 1], seqs[:, j], eos)
            ).reshape(-1).contiguous()
            n_m, _h, _m, _ev, _ov, pc_hits, nvme_reads, errors = self.dir.lookup_and_gather(
                self.table._fds_t, self.table._offsets_t, self.table._starts_t,
                col_rids, col_slots, self._miss_slots_pin[m_off:n], self._miss_rows_pin[m_off:n],
                self.table.THREADS, j == 0,
            )
            if errors:
                raise OSError(f"PLE LRU stream gather: {errors} of {n_m} missed rows could not be read")
            self.table.hits += pc_hits
            self.table.misses += nvme_reads
            slots_3d[:, j, :] = col_slots.view(b, heads)
            m_off += n_m
        self._scatter_misses(m_off)
        out_slots_dev.copy_(self._slots_pin[:n].view(b * (k + 1), heads), non_blocking=True)
        if self._upload_event is not None:
            self._upload_event.record()
            self._upload_pending = True

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """Eager/prefill gather (int64 [N, heads] on host) -> device uint8 [N, heads, row_bytes], warming GPU LRU."""
        flat = ids.to(dtype=torch.int64, device="cpu").reshape(-1).contiguous()
        n = flat.numel()
        out = torch.empty((n, self.row_bytes), dtype=torch.uint8, device=self.device)
        if n == 0:
            return out.view(*ids.shape, self.row_bytes)
        step = self.PREFILL_CHUNK_ROWS
        for start in range(0, n, step):
            end = min(start + step, n)
            cn = end - start
            self._wait_staging()
            self._ensure_staging(cn)
            n_m, _h, _m, _ev, _ov, pc_hits, nvme_reads, errors = self.dir.lookup_and_gather(
                self.table._fds_t, self.table._offsets_t, self.table._starts_t,
                flat[start:end], self._slots_pin[:cn], self._miss_slots_pin[:cn], self._miss_rows_pin[:cn],
                self.table.THREADS, True,
            )
            if errors:
                raise OSError(f"PLE LRU prefill gather: {errors} of {n_m} missed rows could not be read")
            self.table.hits += pc_hits
            self.table.misses += nvme_reads
            self._scatter_misses(n_m)
            dev_slots = self._slots_pin[:cn].to(self.device, non_blocking=True)
            out[start:end].copy_(self.data.index_select(0, dev_slots))
            if self._upload_event is not None:
                self._upload_event.record()
                self._upload_pending = True
        return out.view(*ids.shape, self.row_bytes)

    def stats(self) -> dict:
        hits, misses, evictions, overflows, calls = self.dir.counters()
        total = hits + misses
        return {
            "enabled": True,
            "budget_mb": self.budget_mb,
            "sets": self.num_sets,
            "ways": self.WAYS,
            "slots": self.cache_slots,
            "overflow_slots": self.max_overflow,
            "bytes": self.bytes,
            "hits": int(hits),
            "misses": int(misses),
            "hit_rate": round(hits / total, 6) if total else 0.0,
            "evictions": int(evictions),
            "overflows": int(overflows),
            "calls": int(calls),
            "graph_gathers": int(self.graph_gathers),
        }


class PleLayer:
    def __init__(self, w, snap: Path, prefix: str, device: torch.device, target, linear_cls, precision: str):
        self.device = device
        self.hc, self.hidden, self.eps = target.hc_count, target.hidden_size, target.rms_norm_eps
        self.ngram, self.heads_per_ngram, self.kernel = target.ple_ngram, target.ple_heads_per_ngram, target.ple_conv_kernel
        self.heads = (self.ngram - 1) * self.heads_per_ngram
        self.eos = target.eos_token_id if hasattr(target, "eos_token_id") else None
        self.key_proj = linear_cls.load(w, [f"{prefix}.key_proj.weight"], device, precision)  # [hc*H, ple_dim]
        self.value_proj = linear_cls.load(w, [f"{prefix}.value_proj.weight"], device, precision)  # [H, ple_dim]
        self.norm_key = w.get(f"{prefix}.norm_key.weight").to(device)
        self.norm_query = w.get(f"{prefix}.norm_query.weight").to(device)
        self.norm_conv = w.get(f"{prefix}.norm_conv.weight").to(device)
        self.conv_weight = w.get(f"{prefix}.conv1d.weight").to(device).reshape(-1, self.kernel)  # [hc*H, kernel]
        e = f"{prefix}.ple_embedding"
        self.multipliers = w.get(f"{e}.layer_multipliers").to(torch.int64)  # host
        self.vocab_sizes = w.get(f"{e}.ngram_heads_vocab_sizes").to(torch.int64)
        self.offsets = w.get(f"{e}.ngram_heads_offsets").to(torch.int64)
        self.scale = w.get(f"{e}.ngram_embedding.weight_scale").float().reshape(()).to(device)
        # heads * row_bytes == ple_embed_dim: the forward reshapes the gathered rows to [T, ple_dim], so a
        # checkpoint whose width differs from the module's 3.8fn default states its own row width here.
        self.row_bytes = target.ple_embed_dim // self.heads
        if self.row_bytes * self.heads != target.ple_embed_dim:
            raise ValueError(f"PLE heads {self.heads} do not divide ple_embed_dim {target.ple_embed_dim}")
        self.table = PleTable(snap, w._map, f"{e}.ngram_embedding", shards=128, row_bytes=self.row_bytes)
        self.resident = None
        self.cache: PleGpuLruCache | None = None
        from hibana.distributed import get_tp_info
        from hibana.engine.config import current
        tp = get_tp_info()
        _cfg = current()
        _ple_mode = str(_cfg.ple_resident).strip().lower()
        if _ple_mode in ("1", "true", "yes", "on") or (tp.size > 1 and _ple_mode not in ("0", "false", "no", "off")):
            self.resident = ResidentRows(self.table, self.offsets, self.vocab_sizes, tp.rank, tp.size, device)
        elif _cfg.ple_cache_mb > 0:
            self.cache = PleGpuLruCache(self.table, _cfg.ple_cache_mb, device)
        self._dev_mult = self.multipliers.to(device) if self.resident is not None else None
        self._dev_sizes = self.vocab_sizes.to(device) if self.resident is not None else None
        self._dev_offsets = self.offsets.to(device) if self.resident is not None else None
        self.state_len = (self.kernel - 1) * self.ngram  # conv window rows kept per sequence
        self._scratch: torch.Tensor | None = None  # stand-alone (no pool) window
        self._pinned: torch.Tensor | None = None  # prefill rows' staging (`device_rows`), and the event of its last upload
        self._uploaded = None

    @property
    def bytes(self) -> int:
        return self.key_proj.bytes + self.value_proj.bytes + (self.norm_key.numel() * 3 + self.conv_weight.numel()) * 2

    # ---- table rows ----
    def ngram_ids(self, ids: torch.Tensor, history: torch.Tensor | None, eos: int) -> torch.Tensor:
        """ids int64 [T] (host), history int64 [2] (the two tokens before ids[0]; None = EOS) -> int64 [T, heads].

        Follows Qwen4ExpNGramEmbedding._hash_contexts: the token n back is itself when no EOS lies
        between it and the current token, else EOS; back-1 is always t-1, back-2 is t-2 unless t-1
        or t-2 is EOS.
        """
        h = torch.full((2,), eos, dtype=torch.int64) if history is None else history.to(torch.int64)
        ext = torch.cat([h, ids.to(torch.int64)])
        return self._hash(ids.to(torch.int64), ext[1:-1], ext[:-2], eos)

    def token_ids(self, ids: torch.Tensor, histories: torch.Tensor, eos: int) -> torch.Tensor:
        """One token per row, each after its own two tokens: ids int64 [N], histories int64 [N, 2] (host) ->
        int64 [N, heads]; the rows `ngram_ids` gives each token inside its sequence (a verification column)."""
        return self._hash(ids.to(torch.int64), histories[:, 1].to(torch.int64), histories[:, 0].to(torch.int64), eos)

    def _hash(self, cur: torch.Tensor, back1: torch.Tensor, back2: torch.Tensor, eos: int) -> torch.Tensor:
        if self.ngram != 3:
            raise NotImplementedError("the PLE hash is spelled out for 3-grams")
        back2 = torch.where((back1 == eos) | (back2 == eos), torch.full_like(back2, eos), back2)
        shifted = [cur, back1, back2]
        blocks = []
        for n in range(2, self.ngram + 1):
            mix = shifted[0] * self.multipliers[0]
            for pos in range(1, n):
                mix = torch.bitwise_xor(mix, shifted[pos] * self.multipliers[pos])
            lo, hi = (n - 2) * self.heads_per_ngram, (n - 1) * self.heads_per_ngram
            blocks.append(torch.remainder(mix[:, None], self.vocab_sizes[lo:hi][None]) + self.offsets[lo:hi][None])
        return torch.cat(blocks, dim=-1)

    def _hash_dev(self, cur: torch.Tensor, back1: torch.Tensor, back2: torch.Tensor, eos: int) -> torch.Tensor:
        """CUDA-Graph-safe device 3-gram hash; bit-exact with `_hash` (including negative int64 remainder)."""
        if self.ngram != 3:
            raise NotImplementedError("the PLE hash is spelled out for 3-grams")
        back2 = torch.where((back1 == eos) | (back2 == eos), eos, back2)
        shifted = (cur, back1, back2)
        blocks = []
        for n in range(2, self.ngram + 1):
            mix = shifted[0] * self._dev_mult[0]
            for pos in range(1, n):
                mix = torch.bitwise_xor(mix, shifted[pos] * self._dev_mult[pos])
            lo, hi = (n - 2) * self.heads_per_ngram, (n - 1) * self.heads_per_ngram
            blocks.append(torch.remainder(mix[:, None], self._dev_sizes[lo:hi][None]) + self._dev_offsets[lo:hi][None])
        return torch.cat(blocks, dim=-1)

    def gather_graph_rows(self, input_ids: torch.Tensor, hist_dev: torch.Tensor, mode: str, verify_steps: int, eos: int) -> torch.Tensor:
        """Hash and gather PLE rows directly on GPU inside CUDA Graph (zero CPU sync, zero NVMe IO)."""
        from hibana.kernels.fp8_gemv_cuda import COUNTERS as _V6_COUNTERS
        _V6_COUNTERS["ple_gpu_graph_gathers"] += 1
        ids = input_ids.to(torch.int64)
        if mode == "decode":
            t = ids.shape[0]
            h = hist_dev[:t]
            row_ids = self._hash_dev(ids, h[:, 1], h[:, 0], eos)
        else:  # verify: [B * verify_steps] request-major
            b = ids.shape[0] // verify_steps
            toks = ids.view(b, verify_steps)
            ext = torch.cat([hist_dev[:b], toks], dim=1)
            row_ids = self._hash_dev(toks.reshape(-1), ext[:, 1:-1].reshape(-1), ext[:, :-2].reshape(-1), eos)
        return self.resident.gather(row_ids)

    def column_ids(self, cur: np.ndarray, back1: np.ndarray, back2: np.ndarray, eos: int) -> np.ndarray:
        """`token_ids` in numpy for one verification column (int64 [N] each -> [N, heads]): the same wrapping int64
        arithmetic and floor remainder, without a dozen small torch calls on the host while the GPU waits for the
        column's rows (the last drafted token's rows precede the verify graph)."""
        if self.ngram != 3:
            raise NotImplementedError("the PLE hash is spelled out for 3-grams")
        mult, sizes, offsets = self.multipliers.numpy(), self.vocab_sizes.numpy(), self.offsets.numpy()
        back2 = np.where((back1 == eos) | (back2 == eos), np.int64(eos), back2)
        shifted = [cur, back1, back2]
        out = np.empty((cur.shape[0], self.heads), dtype=np.int64)
        mix = shifted[0] * mult[0]
        for n in range(2, self.ngram + 1):
            mix = mix ^ (shifted[n - 1] * mult[n - 1])
            lo, hi = (n - 2) * self.heads_per_ngram, (n - 1) * self.heads_per_ngram
            out[:, lo:hi] = np.remainder(mix[:, None], sizes[None, lo:hi]) + offsets[None, lo:hi]
        return out

    def rows_for(self, ids: torch.Tensor, seqs: list[tuple[int, int]], histories: torch.Tensor | None, eos: int) -> torch.Tensor:
        """Gather the table rows for `ids` (host int64 [T]) laid out as `seqs` (start, length) -> device uint8 [T, heads, row_bytes]."""
        parts = []
        for i, (start, length) in enumerate(seqs):
            hist = None if histories is None else histories[i]
            parts.append(self.ngram_ids(ids[start:start + length], hist, eos))
        return self.device_rows(torch.cat(parts))

    def device_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Table rows ids (int64 [N, heads] on the host) -> device uint8 [N, heads, row_bytes]: from the ranks'
        resident shares when they hold the table, else the host gather and an upload."""
        if getattr(self, "resident", None) is not None:
            return self.resident.gather(ids)
        if getattr(self, "cache", None) is not None:
            return self.cache.gather(ids)
        if self.device.type != "cuda" or ids.numel() < 4096:  # decode and verification rows: a few KB
            return torch.from_numpy(self.table.gather(ids.numpy())).to(self.device, non_blocking=False)
        # prefill: gathered into pinned memory, one fast upload (from pageable memory it took ~8 ms per 4K chunk)
        n = ids.numel()
        if self._pinned is None or self._pinned.shape[0] < n:
            self._pinned, self._uploaded = torch.empty((n, self.row_bytes), dtype=torch.uint8, pin_memory=True), torch.cuda.Event()
        else:
            self._uploaded.synchronize()  # the previous upload has read the buffer
        self.table.gather(ids.numpy(), out=self._pinned[:n].numpy())
        rows = self._pinned[:n].to(self.device, non_blocking=True).view(*ids.shape, self.row_bytes)
        self._uploaded.record()
        return rows

    # ---- state ----
    STATE_NAME = "ple_conv"

    def register(self, pool) -> torch.Tensor:
        return pool.register_aux(self.STATE_NAME, (self.hc * self.hidden, self.state_len), torch.bfloat16)

    def _states(self, ctx) -> torch.Tensor:
        """[total_slots, hc*H, state_len] bf16: the pool's auxiliary tensor (cleared, copied and stored with the GDN states)."""
        if ctx is not None and ctx.state_pool is not None:
            return self.register(ctx.state_pool)
        if self._scratch is None:
            self._scratch = torch.zeros((1, self.hc * self.hidden, self.state_len), dtype=torch.bfloat16, device=self.device)
        return self._scratch

    # ---- forward ----
    def forward(self, hyper: torch.Tensor, input_ids: torch.Tensor, ctx, eos: int) -> torch.Tensor:
        t = hyper.shape[0]
        if ctx is None or ctx.mode == "prefill":
            if ctx is not None and ctx.batched:
                seqs = [(s, n) for s, n in zip([0, *np.cumsum(ctx.seq_lens)[:-1].tolist()], ctx.seq_lens)]
                prefixes, slots = list(ctx.seq_prefix_lens), ctx.seq_slots.tolist()
            else:
                seqs = [(0, t)]
                prefixes = [ctx.prefix_len if ctx is not None else 0]
                slots = [ctx.slot if ctx is not None and ctx.state_pool is not None else 0]
        elif ctx.mode == "decode":
            seqs = [(i, 1) for i in range(t)]
            prefixes, slots = [1] * t, None  # every decode row continues its slot's state (indexed on the device)
        else:  # verify: B blocks of verify_steps tokens, each continuing its slot's state without committing
            s_len = ctx.verify_steps
            seqs = [(i * s_len, s_len) for i in range(t // s_len)]
            prefixes, slots = [1] * len(seqs), None
        side = None if ctx is None else ctx.extras  # FlashNextSideInputs (model/flashnext/extras.py)
        histories = None if side is None else side.ple_history
        from hibana.kernels.flashnext_fused import grouped_gemma_rms  # Triton; imported here so host tools can use PleTable
        if self.resident is not None and side is not None and side.ple_hist_dev is not None and ctx is not None and ctx.mode in ('decode', 'verify'):
            rows = self.gather_graph_rows(input_ids, side.ple_hist_dev, ctx.mode, getattr(ctx, 'verify_steps', 1), eos)
        elif getattr(self, "cache", None) is not None and side is not None and side.ple_cache_slots is not None and ctx is not None and ctx.mode in ('decode', 'verify'):
            rows = self.cache.gather_slots(side.ple_cache_slots)
        elif side is not None and side.ple_rows is not None:
            rows = side.ple_rows
        else:
            rows = self.rows_for(input_ids.cpu(), seqs, histories, eos)
        emb = (rows.view(torch.float8_e4m3fn).to(torch.bfloat16) * self.scale).to(torch.bfloat16).reshape(t, -1)  # [T, ple_dim]
        key = self.key_proj(emb)  # [T, hc*H]
        value = self.value_proj(emb)  # [T, H]
        key_n = grouped_gemma_rms(key, self.norm_key, self.eps, self.hidden).unflatten(-1, (self.hc, self.hidden))
        query_n = grouped_gemma_rms(hyper, self.norm_query, self.eps, self.hidden).unflatten(-1, (self.hc, self.hidden))
        gate = (key_n.float() * query_n.float()).sum(-1, keepdim=True) / (self.hidden ** 0.5)
        gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
        gated = (gate * value.float().unsqueeze(-2)).flatten(-2)  # [T, hc*H] fp32
        gated_n = grouped_gemma_rms(gated.to(torch.bfloat16), self.norm_conv, self.eps, self.hidden)  # bf16
        conv = self._conv(gated_n, seqs, prefixes, slots, ctx)
        return (gated + F.silu(conv.float())).to(hyper.dtype)

    def _conv(self, x: torch.Tensor, seqs, prefixes, slots, ctx) -> torch.Tensor:
        """Depth-wise causal convolution over time with dilation `ngram`, continuing each sequence's window."""
        states = self._states(ctx)
        k, d, s_len = self.kernel, self.ngram, self.state_len
        out = torch.empty_like(x)
        if ctx is not None and ctx.mode == "verify":
            steps = ctx.verify_steps
            b = x.shape[0] // steps
            prev = states[ctx.seq_slots.to(torch.int64)]  # [B, C, s_len], read only
            full = torch.cat([prev, x.view(b, steps, -1).transpose(1, 2)], dim=-1)  # [B, C, s_len + steps]
            conv = F.conv1d(full, self.conv_weight.unsqueeze(1), dilation=d, groups=x.shape[1])  # [B, C, steps]
            windows = ctx.verify_aux_windows.get(self.STATE_NAME)
            if windows is not None:  # state after step j = the s_len rows ending at token j
                windows[:b, :steps].copy_(full.unfold(2, s_len, 1)[:, :, 1:].permute(0, 2, 1, 3))
            return conv.transpose(1, 2).reshape(x.shape[0], -1).to(x.dtype)
        if ctx is not None and ctx.mode == "decode":
            slot_t = ctx.slots.to(torch.int64)
            window = torch.cat([states[slot_t], x.unsqueeze(-1)], dim=-1)  # [B, C, s_len + 1]
            acc = torch.zeros((x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
            for j in range(k):
                acc += self.conv_weight[:, j].float() * window[:, :, j * d].float()
            states[slot_t] = window[:, :, 1:]
            return acc.to(x.dtype)
        checkpoints = []
        if ctx is not None and ctx.checkpoint_positions:
            checkpoints = list(zip(ctx.checkpoint_positions, ctx.checkpoint_slots, ctx.checkpoint_seqs or [0] * len(ctx.checkpoint_slots)))
        for i, (start, length) in enumerate(seqs):
            slot = slots[i]
            prev = states[slot] if prefixes[i] > 0 else torch.zeros_like(states[0])
            full = torch.cat([prev.transpose(0, 1), x[start:start + length]], dim=0)  # [s_len + length, C]
            conv = F.conv1d(full.transpose(0, 1).unsqueeze(0), self.conv_weight.unsqueeze(1), dilation=d, groups=x.shape[1])
            out[start:start + length] = conv.squeeze(0).transpose(0, 1)
            for pos, ck_slot, seq in checkpoints:
                if seq == i:
                    local = pos - prefixes[i]
                    states[ck_slot] = full[local:local + s_len].transpose(0, 1)
            if ctx is not None and ctx.state_pool is not None:
                states[slot] = full[-s_len:].transpose(0, 1)
        return out
