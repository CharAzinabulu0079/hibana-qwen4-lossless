# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU bit-exactness tests for WS1 SlackTier GPU row-level PLE LRU cache."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from hibana.engine import config as ecfg
from hibana.model.flashnext.ple import PleGpuLruCache, PleTable


def _make_fake_ple_table(tmp_path: Path, n_shards: int = 4, rows_per_shard: int = 128, row_bytes: int = 128) -> PleTable:
    rng = np.random.default_rng(42)
    weight_map = {}
    name = "test.ple_embedding.ngram_embedding"
    for s in range(n_shards):
        tensor = f"{name}.shard_{s}.weight"
        fname = f"shard_{s}.safetensors"
        weight_map[tensor] = fname
        payload = rng.integers(0, 256, size=(rows_per_shard, row_bytes), dtype=np.uint8).tobytes()
        header = json.dumps({
            tensor: {
                "dtype": "F8_E4M3",
                "shape": [rows_per_shard, row_bytes],
                "data_offsets": [0, len(payload)],
            }
        }).encode("utf-8")
        with open(tmp_path / fname, "wb") as fh:
            fh.write(struct.pack("<Q", len(header)))
            fh.write(header)
            fh.write(payload)
    return PleTable(tmp_path, weight_map, name, shards=n_shards, row_bytes=row_bytes)


def test_ple_cache_config_and_settings():
    cfg = ecfg.EngineConfig.from_env({"HIBANA_PLE_CACHE_MB": "1024", "HIBANA_PLE_RESIDENT": "0"})
    assert cfg.ple_cache_mb == 1024
    assert cfg.ple_resident == "0"
    cfg_default = ecfg.EngineConfig.from_env({})
    assert cfg_default.ple_cache_mb == 0


def test_ple_lru_cpu_bit_exact_and_eviction(tmp_path: Path):
    table = _make_fake_ple_table(tmp_path, n_shards=4, rows_per_shard=128, row_bytes=128)
    # Tiny cache: force heavy evictions & overflows
    cache = PleGpuLruCache(table, budget_mb=1, device=torch.device("cpu"), max_overflow=64, log=None)
    # Replace directory with 2-set (16-slot) directory to stress evictions & intra-batch overflow
    from hibana.model.flashnext.ple import _native
    cache.num_sets = 2
    cache.cache_slots = 16
    cache.max_overflow = 64
    cache.total_slots = 80
    cache.data = torch.zeros((80, 128), dtype=torch.uint8)
    cache.dir = _native().PleLruDir(2, 64)

    # Batch 1: 40 unique rows across 2 sets (16 cache slots) -> guaranteed overflow + exactness
    ids1 = torch.arange(40, dtype=torch.int64).view(5, 8)
    got1 = cache.gather(ids1)
    ref1 = torch.from_numpy(table.gather_mapped(ids1.numpy()))
    assert torch.equal(got1, ref1), "Overflow batch mismatch"
    st1 = cache.stats()
    assert st1["misses"] == 40
    assert st1["overflows"] > 0

    # Batch 2: repeated access to 12 rows -> warm then 100% hit
    ids2 = torch.arange(12, dtype=torch.int64).view(3, 4)
    got2a = cache.gather(ids2)
    ref2 = torch.from_numpy(table.gather_mapped(ids2.numpy()))
    assert torch.equal(got2a, ref2)
    hits_before = cache.stats()["hits"]
    got2b = cache.gather(ids2)
    assert torch.equal(got2b, ref2)
    assert cache.stats()["hits"] == hits_before + 12

    # Batch 3: 50 random rounds exercising evictions across all 512 rows
    rng = np.random.default_rng(123)
    for _ in range(50):
        ids = torch.from_numpy(rng.integers(0, 512, size=(4, 16), dtype=np.int64))
        got = cache.gather(ids)
        ref = torch.from_numpy(table.gather_mapped(ids.numpy()))
        assert torch.equal(got, ref)
    assert cache.stats()["evictions"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ple_lru_gpu_cuda_graph_bit_exact(tmp_path: Path):
    table = _make_fake_ple_table(tmp_path, n_shards=4, rows_per_shard=256, row_bytes=128)
    device = torch.device("cuda")
    cache = PleGpuLruCache(table, budget_mb=2, device=device, max_overflow=128, log=None)

    rows, heads = 9, 16
    static_slots = torch.zeros((rows, heads), dtype=torch.int64, device=device)
    # Warmup & capture CUDA Graph containing ONLY cache.gather_slots
    _ = cache.gather_slots(static_slots)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = cache.gather_slots(static_slots)

    rng = np.random.default_rng(999)
    for step in range(20):
        # Zipf-like hot/cold mix
        hot = rng.integers(0, 128, size=(rows, heads), dtype=np.int64)
        cold = rng.integers(128, 1024, size=(rows, heads), dtype=np.int64)
        mask = rng.random((rows, heads)) < 0.85
        rids = np.where(mask, hot, cold)
        cache.fill_slots(static_slots, torch.from_numpy(rids))
        g.replay()
        torch.cuda.synchronize()
        ref = torch.from_numpy(table.gather_mapped(rids)).to(device)
        assert torch.equal(static_out, ref), f"Bit mismatch at step {step}"
    st = cache.stats()
    assert st["hit_rate"] > 0.5
    assert st["graph_gathers"] >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ple_lru_real_qwen4_shards_bit_exact():
    snap = Path("models/qwen4-hf/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7")
    if not snap.exists():
        pytest.skip("Qwen4 snapshot not present")
    idx = json.loads((snap / "model.safetensors.index.json").read_text())
    table = PleTable(snap, idx["weight_map"], "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", shards=128, row_bytes=128)
    device = torch.device("cuda")
    cache = PleGpuLruCache(table, budget_mb=16, device=device, log=None)
    rng = np.random.default_rng(2026)
    rids = rng.integers(0, table.rows, size=(9, 16), dtype=np.int64)
    # Test fill_slots + gather_slots + repeat (100% cache hit)
    static_slots = torch.zeros((9, 16), dtype=torch.int64, device=device)
    cache.fill_slots(static_slots, torch.from_numpy(rids))
    got_miss = cache.gather_slots(static_slots)
    cache.fill_slots(static_slots, torch.from_numpy(rids))
    got_hit = cache.gather_slots(static_slots)
    torch.cuda.synchronize()
    ref = torch.from_numpy(table.gather_mapped(rids)).to(device)
    assert torch.equal(got_miss, ref)
    assert torch.equal(got_hit, ref)
    # Also verify FP8 -> BF16 dequant max_abs_diff == 0.0
    diff = (got_hit.view(torch.float8_e4m3fn).to(torch.bfloat16) - ref.view(torch.float8_e4m3fn).to(torch.bfloat16)).abs().max().item()
    assert diff == 0.0
