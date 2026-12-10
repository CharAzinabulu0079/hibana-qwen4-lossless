"""Zero-VRAM Context-Copy n-gram drafting with O(1) full-context incremental hash index.

Supports up to 256K context (HIBANA_CONTEXT_COPY_MAX_WINDOW, default 131072, prod 262144) via
LRU-bounded (<= 16 entries) per-request incremental 64-bit hash indices:
- E2 upgrades:
  1. 8/6/5/4-gram hierarchy (`idx8`, `idx6`, `idx5`, `idx4`) to disambiguate frequent 4-6 token
     code boilerplate in 30K-256K files.
  2. Cursor locality (`last_hit_end`) checking sequential continuation offsets first (~1 us)
     so editing the middle of a large file stays locked onto the target block.
  3. Prefill-phase async background prebuild (`prebuild_async`) so Decode Step 1 pays 0 ms
     index construction latency on >= 2048-token prompts.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import threading

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

DEFAULT_MAX_WINDOW = 131072
_MAX_CACHE_ENTRIES = 16
_INDEX_LAG = 8
_PREBUILD_MIN_TOKENS = 2048

_MASK64 = 0xFFFFFFFFFFFFFFFF
_M1 = 0x9E3779B97F4A7C15
_M2 = 0xBF58476D1CE4E5B9
_M3 = 0x94D049BB133111EB

COUNTERS = {
    "copy_rounds": 0,
    "copy_tokens_proposed": 0,
    "copy_rounds_sampled": 0,
    "copy_tokens_sampled": 0,
    "copy_depth_boosts": 0,
    "copy_cascade_boosts": 0,
    "copy_cascade_tokens": 0,
    "copy_hybrid_rows": 0,
    "copy_cursor_hits": 0,
    "copy_async_prebuilds": 0,
}


def _cfg():
    from hibana.engine.config import current

    return current()


def enabled() -> bool:
    return _cfg().context_copy


def sampled_enabled() -> bool:
    return _cfg().context_copy_sampled


def full_depth_enabled() -> bool:
    return _cfg().context_copy_full_depth


def hybrid_enabled() -> bool:
    return _cfg().context_copy_hybrid


def prebuild_enabled() -> bool:
    return _cfg().context_copy_prebuild


def max_window_limit() -> int:
    return max(64, _cfg().context_copy_max_window)


def max_depth_limit() -> int:
    return min(16, max(0, _cfg().context_copy_max_depth))


def counters() -> dict:
    out = dict(COUNTERS)
    out["max_window"] = max_window_limit()
    out["max_depth"] = max_depth_limit()
    return out


def reset_counters() -> None:
    for k in COUNTERS:
        COUNTERS[k] = 0


def _hash4(t0: int, t1: int, t2: int, t3: int) -> int:
    return (
        ((t0 * _M1) & _MASK64)
        ^ ((t1 * _M2) & _MASK64)
        ^ ((t2 * _M3) & _MASK64)
        ^ (t3 & _MASK64)
    )


def _hash5(t0: int, t1: int, t2: int, t3: int, t4: int) -> int:
    h4 = _hash4(t0, t1, t2, t3)
    return ((h4 * _M1) & _MASK64) ^ (t4 & _MASK64)


def _hash6(t0: int, t1: int, t2: int, t3: int, t4: int, t5: int) -> int:
    h5 = _hash5(t0, t1, t2, t3, t4)
    return ((h5 * _M2) & _MASK64) ^ (t5 & _MASK64)


def _hash8(t0: int, t1: int, t2: int, t3: int, t4: int, t5: int, t6: int, t7: int) -> int:
    h6 = _hash6(t0, t1, t2, t3, t4, t5)
    h7 = ((h6 * _M3) & _MASK64) ^ (t6 & _MASK64)
    return ((h7 * _M1) & _MASK64) ^ (t7 & _MASK64)


def _prompt_sig(prompt_ids: list[int]) -> tuple:
    n = len(prompt_ids)
    if n == 0:
        return ()
    if n <= 3:
        return tuple(prompt_ids)
    return (prompt_ids[0], prompt_ids[n >> 1], prompt_ids[-1])


class _PromptNgramIndex:
    """Per-request incremental 4/5/6/8-gram latest-end-position index with cursor locality."""

    __slots__ = (
        "prompt_ref",
        "prompt_len",
        "prompt_sig",
        "max_window",
        "prompt_used",
        "output_len",
        "out_buf",
        "buf",
        "indexed_end",
        "idx4",
        "idx5",
        "idx6",
        "idx8",
        "last_hit_end",
    )

    def __init__(self, prompt_ids: list[int], max_window: int):
        self.prompt_ref = prompt_ids
        self.prompt_len = len(prompt_ids)
        self.prompt_sig = _prompt_sig(prompt_ids)
        self.max_window = max_window
        self.prompt_used = min(self.prompt_len, max_window)
        self.output_len = 0
        self.out_buf: list[int] = []  # the output ids `buf` already mirrors (see `_sync_output`)
        self.buf: list[int] = list(prompt_ids[-self.prompt_used:]) if self.prompt_used else []
        self.indexed_end = 0
        self.idx4: dict[int, int] = {}
        self.idx5: dict[int, int] = {}
        self.idx6: dict[int, int] = {}
        self.idx8: dict[int, int] = {}
        self.last_hit_end: int | None = None
        if self.prompt_used >= 4:
            self._bulk_index(self.buf, self.prompt_used)
            self.indexed_end = self.prompt_used

    def _bulk_index(self, buf: list[int], limit: int) -> None:
        if _np is not None and limit >= 64:
            arr = _np.asarray(buf[:limit], dtype=_np.int64).view(_np.uint64)
            with _np.errstate(over="ignore"):
                m1 = _np.uint64(_M1)
                m2 = _np.uint64(_M2)
                m3 = _np.uint64(_M3)
                h4 = (arr[:-3] * m1) ^ (arr[1:-2] * m2) ^ (arr[2:-1] * m3) ^ arr[3:]
                self.idx4 = dict(zip(h4.tolist(), range(4, limit + 1)))
                if limit >= 5:
                    h5 = (h4[:-1] * m1) ^ arr[4:]
                    self.idx5 = dict(zip(h5.tolist(), range(5, limit + 1)))
                if limit >= 6:
                    h6 = (h5[:-1] * m2) ^ arr[5:]
                    self.idx6 = dict(zip(h6.tolist(), range(6, limit + 1)))
                if limit >= 8:
                    h7 = (h6[:-1] * m3) ^ arr[6:]
                    h8 = (h7[:-1] * m1) ^ arr[7:]
                    self.idx8 = dict(zip(h8.tolist(), range(8, limit + 1)))
            return
        self._index_range(4, limit)

    def _index_range(self, start_end: int, stop_end: int) -> None:
        buf = self.buf
        idx4 = self.idx4
        idx5 = self.idx5
        idx6 = self.idx6
        idx8 = self.idx8
        for e in range(max(4, start_end), stop_end + 1):
            t0, t1, t2, t3 = buf[e - 4], buf[e - 3], buf[e - 2], buf[e - 1]
            idx4[_hash4(t0, t1, t2, t3)] = e
            if e >= 5:
                idx5[_hash5(buf[e - 5], t0, t1, t2, t3)] = e
            if e >= 6:
                idx6[_hash6(buf[e - 6], buf[e - 5], t0, t1, t2, t3)] = e
            if e >= 8:
                idx8[_hash8(buf[e - 8], buf[e - 7], buf[e - 6], buf[e - 5], t0, t1, t2, t3)] = e

    def _sync_output(self, output_ids: list[int]) -> None:
        cur = len(output_ids)
        if cur > self.output_len:
            tail = output_ids[self.output_len:]
            self.buf.extend(tail)
            self.out_buf.extend(tail)
            self.output_len = cur
        elif cur < self.output_len or (cur > 0 and self.out_buf != output_ids):
            # `out_buf` mirrors the output tail `buf` ends with, so the divergence check compares two
            # flat lists instead of allocating a `len(output_ids)`-token slice on every call -- the
            # O(n) allocation was the cost (Batch 26 P2-3), not the comparison, which has to stay:
            # `output_ids` can change at an unchanged length when two queries share one cached index
            # (tests/unit/test_batch21_context_copy_fullctx.py covers exactly that).
            self.buf = (list(self.prompt_ref[-self.prompt_used:]) if self.prompt_used else []) + list(output_ids)
            self.out_buf = list(output_ids)
            self.output_len = cur
            self.idx4.clear()
            self.idx5.clear()
            self.idx6.clear()
            self.idx8.clear()
            self.indexed_end = 0
            self.last_hit_end = None
            target = max(0, len(self.buf) - 1 - _INDEX_LAG)
            if target >= 4:
                self._bulk_index(self.buf, target)
                self.indexed_end = target
            return

        target_end = len(self.buf) - 1 - _INDEX_LAG
        if target_end > self.indexed_end and target_end >= 4:
            self._index_range(self.indexed_end + 1, target_end)
            self.indexed_end = target_end

    def query(
        self,
        output_ids: list[int],
        depth: int,
        *,
        min_ngram: int = 4,
        max_ngram: int = 6,
        use_cursor: bool = False,
    ) -> list[int] | None:
        self._sync_output(output_ids)
        buf = self.buf
        total = len(buf)
        win_start = max(0, total - self.max_window)
        win_len = total - win_start
        if win_len < 4 + depth:
            return None

        max_end = total - 1 - depth
        if max_end < win_start + 4:
            return None

        # 0. Cursor locality (E2): check sequential continuation near the previous hit first (~1 us)
        if use_cursor and self.last_hit_end is not None:
            cur_e = self.last_hit_end
            # Check exact continuation first, then small forward/backward offsets (handles 1-word edits)
            lo_c = max(win_start + 4, cur_e - 4)
            hi_c = min(max_end, cur_e + 32)
            if lo_c <= hi_c:
                # Try 6-gram then 4-gram at exact cur_e, then forward cur_e+1..hi_c, then backward
                cand_order = []
                if lo_c <= cur_e <= hi_c:
                    cand_order.append(cur_e)
                cand_order.extend(range(max(lo_c, cur_e + 1), hi_c + 1))
                cand_order.extend(range(min(hi_c, cur_e - 1), lo_c - 1, -1))
                _cursor_ns = (8, 6) if min_ngram >= 8 else (6, 4) if min_ngram <= 4 else (6,)
                for n_c in _cursor_ns:
                    if n_c < min_ngram or win_len - depth < n_c:
                        continue
                    needle_c = buf[total - n_c : total]
                    last_c = needle_c[-1]
                    for e_c in cand_order:
                        if e_c >= win_start + n_c and buf[e_c - 1] == last_c and buf[e_c - n_c : e_c] == needle_c:
                            cand = buf[e_c : e_c + depth]
                            if all(t >= 0 for t in cand):
                                self.last_hit_end = e_c + depth
                                COUNTERS["copy_cursor_hits"] += 1
                                return cand

        hi_n = min(max_ngram, win_len - depth)
        indexed_end = self.indexed_end
        # Descending n-gram schedule filtered by min_ngram (strict 8-gram for deep d=12..16 cascades!)
        if hi_n >= 8:
            ngrams = tuple(n for n in (8, 6, 5, 4) if n >= min_ngram)
        else:
            ngrams = tuple(n for n in range(min(6, hi_n), 3, -1) if n >= min_ngram)

        for n in ngrams:
            if n > win_len - depth:
                continue
            needle = buf[total - n : total]
            last_tok = needle[-1]
            # 1. Check the tiny unindexed tail (at most _INDEX_LAG - depth positions; 0 when depth == 8)
            tail_lo = max(indexed_end + 1, win_start + n)
            if max_end >= tail_lo:
                for e in range(max_end, tail_lo - 1, -1):
                    if buf[e - 1] == last_tok and buf[e - n : e] == needle:
                        cand = buf[e : e + depth]
                        if all(t >= 0 for t in cand):
                            self.last_hit_end = e + depth
                            return cand

            # 2. O(1) hash lookup in the indexed bulk
            if n == 8:
                e = self.idx8.get(_hash8(needle[0], needle[1], needle[2], needle[3], needle[4], needle[5], needle[6], needle[7]))
            elif n == 6:
                e = self.idx6.get(_hash6(needle[0], needle[1], needle[2], needle[3], needle[4], needle[5]))
            elif n == 5:
                e = self.idx5.get(_hash5(needle[0], needle[1], needle[2], needle[3], needle[4]))
            else:
                e = self.idx4.get(_hash4(needle[0], needle[1], needle[2], needle[3]))

            if e is not None:
                if win_start + n <= e <= max_end:
                    if buf[e - n : e] == needle:
                        cand = buf[e : e + depth]
                        if all(t >= 0 for t in cand):
                            self.last_hit_end = e + depth
                            return cand
                elif e > max_end:
                    for cand_e in range(max_end, win_start + n - 1, -1):
                        if buf[cand_e - 1] == last_tok and buf[cand_e - n : cand_e] == needle:
                            cand = buf[cand_e : cand_e + depth]
                            if all(t >= 0 for t in cand):
                                self.last_hit_end = cand_e + depth
                                return cand
        return None


_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: OrderedDict[tuple[int, int, int], _PromptNgramIndex] = OrderedDict()
_INFLIGHT_PREBUILD: set[tuple[int, int, int]] = set()
_PREBUILD_POOL: ThreadPoolExecutor | None = None


def _get_prebuild_pool() -> ThreadPoolExecutor:
    global _PREBUILD_POOL
    if _PREBUILD_POOL is None:
        _PREBUILD_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cc-prebuild")
    return _PREBUILD_POOL


def index_cache_size() -> int:
    with _CACHE_LOCK:
        return len(_INDEX_CACHE)


def clear_index_cache() -> None:
    with _CACHE_LOCK:
        _INDEX_CACHE.clear()
        _INFLIGHT_PREBUILD.clear()


def evict_prompt(prompt_ids: list[int] | None) -> None:
    if prompt_ids is None:
        return
    pid = id(prompt_ids)
    with _CACHE_LOCK:
        stale = [k for k in _INDEX_CACHE if k[0] == pid]
        for k in stale:
            _INDEX_CACHE.pop(k, None)
        stale_inf = [k for k in _INFLIGHT_PREBUILD if k[0] == pid]
        for k in stale_inf:
            _INFLIGHT_PREBUILD.discard(k)


def prebuild_async(prompt_ids: list[int] | None, *, max_window: int | None = None) -> bool:
    """Schedule background index construction during GPU prefill for long prompts (>= 2048 tokens)."""
    if prompt_ids is None or len(prompt_ids) < _PREBUILD_MIN_TOKENS:
        return False
    if not enabled() or not prebuild_enabled():
        return False
    win = max_window_limit() if max_window is None else max_window
    key = (id(prompt_ids), len(prompt_ids), win)
    sig = _prompt_sig(prompt_ids)
    with _CACHE_LOCK:
        existing = _INDEX_CACHE.get(key)
        if existing is not None and existing.prompt_ref is prompt_ids and existing.prompt_sig == sig:
            return False
        if key in _INFLIGHT_PREBUILD:
            return False
        _INFLIGHT_PREBUILD.add(key)

    def _job() -> None:
        try:
            entry = _PromptNgramIndex(prompt_ids, win)
            with _CACHE_LOCK:
                if key not in _INFLIGHT_PREBUILD:
                    return  # evicted while building
                _INFLIGHT_PREBUILD.discard(key)
                if key not in _INDEX_CACHE:
                    _INDEX_CACHE[key] = entry
                    while len(_INDEX_CACHE) > _MAX_CACHE_ENTRIES:
                        _INDEX_CACHE.popitem(last=False)
                    COUNTERS["copy_async_prebuilds"] += 1
        except Exception:
            with _CACHE_LOCK:
                _INFLIGHT_PREBUILD.discard(key)

    try:
        _get_prebuild_pool().submit(_job)
        return True
    except Exception:
        with _CACHE_LOCK:
            _INFLIGHT_PREBUILD.discard(key)
        return False


def _get_or_create_index(prompt_ids: list[int], max_window: int) -> _PromptNgramIndex:
    key = (id(prompt_ids), len(prompt_ids), max_window)
    sig = _prompt_sig(prompt_ids)
    with _CACHE_LOCK:
        entry = _INDEX_CACHE.get(key)
        if entry is not None:
            if entry.prompt_ref is prompt_ids and entry.prompt_sig == sig:
                _INDEX_CACHE.move_to_end(key)
                return entry
            _INDEX_CACHE.pop(key, None)
    entry = _PromptNgramIndex(prompt_ids, max_window)
    with _CACHE_LOCK:
        # Check if background prebuild finished first
        existing = _INDEX_CACHE.get(key)
        if existing is not None and existing.prompt_ref is prompt_ids and existing.prompt_sig == sig:
            _INDEX_CACHE.move_to_end(key)
            return existing
        _INDEX_CACHE[key] = entry
        while len(_INDEX_CACHE) > _MAX_CACHE_ENTRIES:
            _INDEX_CACHE.popitem(last=False)
    return entry


def _match_linear(
    prompt_ids: list[int],
    output_ids: list[int],
    depth: int,
    min_ngram: int,
    max_ngram: int,
    max_window: int,
) -> list[int] | None:
    if len(output_ids) >= max_window:
        haystack = output_ids[-max_window:]
    else:
        need_prompt = max_window - len(output_ids)
        haystack = (prompt_ids[-need_prompt:] if need_prompt > 0 and prompt_ids else []) + output_ids
    total = len(haystack)
    if total < min_ngram + depth:
        return None
    hi_n = min(max_ngram, total - depth)
    for n in range(hi_n, min_ngram - 1, -1):
        needle = haystack[-n:]
        last_tok = needle[-1]
        limit = total - n - depth
        for i in range(limit - 1, -1, -1):
            if haystack[i + n - 1] == last_tok and haystack[i : i + n] == needle:
                cand = haystack[i + n : i + n + depth]
                if all(t >= 0 for t in cand):
                    return cand
    return None


def match_context_copy(
    prompt_ids: list[int],
    output_ids: list[int],
    depth: int,
    *,
    min_ngram: int = 4,
    max_ngram: int = 6,
    max_window: int | None = None,
    use_cursor: bool = False,
) -> list[int] | None:
    """Return `depth` tokens copied from the most recent verbatim suffix match, or None."""
    if depth < 1 or not output_ids:
        return None
    win = max_window_limit() if max_window is None else max_window
    if win < min_ngram + depth:
        return None
    try:
        if min_ngram in (4, 5, 6, 8) and max_ngram in (6, 8) and min_ngram <= max_ngram:
            entry = _get_or_create_index(prompt_ids, win)
            return entry.query(output_ids, depth, min_ngram=min_ngram, max_ngram=max_ngram, use_cursor=use_cursor)
        return _match_linear(prompt_ids, output_ids, depth, min_ngram, max_ngram, win)
    except (OverflowError, ValueError):
        return None
