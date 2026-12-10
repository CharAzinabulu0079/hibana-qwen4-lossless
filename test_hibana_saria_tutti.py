#!/usr/bin/env python3
"""DGX native PyTorch unit tests for Hibana P0-2 (SARIA Selective Admission + Tutti Read-Priority).

Run on DGX Spark before restarting hibana-cand.service:
    cd <repo-root>
    .venv/bin/python test_hibana_saria_tutti.py
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from hibana.cache.radix import RadixCache
from hibana.cache.snapshot import Snapshot
from hibana.cache.ssd import SsdTier
from hibana.cache.ssd_store import SsdStore
from hibana.engine.config import EngineConfig
from hibana.launch import settings as launch_settings


class MiniKvPool:
    def __init__(self, num_pages: int = 4096):
        self.num_pages = num_pages
        self.layer_ids = [0]
        self.k = {0: torch.zeros((num_pages, 1, 2, 16), dtype=torch.uint8)}
        self.v = {0: torch.zeros((num_pages, 1, 2, 16), dtype=torch.uint8)}
        self.page_aux: dict[str, torch.Tensor] = {}
        self._free = list(range(num_pages - 1, 0, -1))
        self.row_bytes = 2 * 1 * 2 * 16

    @property
    def free_count(self) -> int:
        return len(self._free)

    def alloc(self, n: int):
        ids = [self._free.pop() for _ in range(n)]
        return torch.tensor(ids, dtype=torch.int32), ids

    def free_ids(self, ids: list[int]) -> None:
        self._free.extend(ids)

    def free(self, pages: torch.Tensor) -> None:
        self._free.extend(pages.tolist())


class MiniStatePool:
    def __init__(self, num_slots: int = 32):
        self.num_slots = num_slots
        self.conv_all = torch.zeros((1, num_slots, 4, 3), dtype=torch.bfloat16)
        self.ssm_all = torch.zeros((1, num_slots, 2, 4, 4), dtype=torch.float32)
        self.aux: dict[str, torch.Tensor] = {}
        self._free = list(range(num_slots - 1, 0, -1))
        self.bytes_per_slot = 1024

    @property
    def free_count(self) -> int:
        return len(self._free)

    def alloc(self) -> int:
        return self._free.pop()

    def free(self, slot: int) -> None:
        self._free.append(slot)


def insert_seq(cache: RadixCache, kv: MiniKvPool, sp: MiniStatePool, ids: list[int], spare: bool = False):
    pages, pids = kv.alloc(len(ids))
    slot = sp.alloc()
    snap = Snapshot(slot=slot, position=len(ids), spare=spare)
    new_start = cache.insert(ids, pages, [snap], page_ids=pids)
    if new_start > 0:
        kv.free_ids(pids[:new_start])
    return snap


class TestHibanaSariaTutti(unittest.TestCase):
    def _make_tier(self, tmpdir: str, **kw):
        kv = MiniKvPool()
        sp = MiniStatePool()
        store = SsdStore(tmpdir, {"target": "test-saria"}, block=256, writers=1)
        dev = torch.device("cpu")
        cache = RadixCache(kv, sp, dev)
        tier = SsdTier(
            store, kv, sp, dev, budget_bytes=128 * 1024 * 1024,
            min_tokens=512, min_hit=256, step_bytes=16 * 1024 * 1024,
            staging_bytes=32 * 1024 * 1024, chunk_bytes=4 * 1024 * 1024,
            **kw,
        )
        cache.ssd = tier
        return cache, tier, kv, sp, store

    def test_01_config_and_settings(self):
        cfg = EngineConfig.from_env({})
        self.assertEqual(cfg.ssd_admission, "eager")
        self.assertEqual(cfg.ssd_admit_evict, 1)
        self.assertEqual(cfg.ssd_admit_reuse, 2)
        self.assertTrue(cfg.ssd_read_priority)

        cfg2 = EngineConfig.from_env({
            "HIBANA_SSD": "1",
            "HIBANA_SSD_ADMISSION": "saria",
            "HIBANA_SSD_ADMIT_EVICT": "1",
            "HIBANA_SSD_ADMIT_REUSE": "2",
            "HIBANA_SSD_READ_PRIORITY": "1",
        })
        self.assertEqual(cfg2.ssd_admission, "saria")

        with self.assertRaises(ValueError):
            EngineConfig.from_env({"HIBANA_SSD_ADMISSION": "unknown"})

        s = launch_settings.resolve(
            "flashnext", "throughput",
            overrides={"HIBANA_SSD_ADMISSION": "saria", "HIBANA_SSD_ADMIT_EVICT": "1", "HIBANA_SSD_ADMIT_REUSE": "2"},
            env={},
        )
        self.assertEqual(s.values["HIBANA_SSD_ADMISSION"], "saria")
        self.assertEqual(s.values["HIBANA_KV_FORMAT"], "nvfp4")
        self.assertEqual(s.values["HIBANA_SSM_STATE"], "int8")

    def test_02_saria_cold_skip_and_return_admit(self):
        with tempfile.TemporaryDirectory() as td:
            cache, tier, kv, sp, store = self._make_tier(td, admission_mode="saria", admit_evict=1, admit_reuse=2)
            ids = list(range(100, 700))

            # First occurrence: cold -> skip backup & skip evict
            insert_seq(cache, kv, sp, ids)
            cache.backup(ids, resume_points=(len(ids),))
            tier.drain(cache)
            self.assertEqual(tier.admit_skipped_backups, 1)
            self.assertEqual(tier.backed_blocks, 0)
            self.assertEqual(tier.tails, 0)

            cache.evict(need_pages=kv.num_pages)
            tier.drain(cache)
            self.assertEqual(tier.admit_skipped_evicts, 1)
            self.assertEqual(cache.demotions, 0)
            self.assertEqual(cache.ghost_get(cache.prefix_key_ids(ids)), (1, 0))
            cache.check()

            # Second occurrence after eviction (E=1 >= 1): admitted & persisted
            insert_seq(cache, kv, sp, ids)
            cache.backup(ids, resume_points=(len(ids),))
            tier.drain(cache)
            self.assertEqual(tier.admit_passed_backups, 1)
            self.assertGreater(tier.backed_blocks, 0)
            self.assertEqual(tier.tails, 1)
            cache.evict(need_pages=kv.num_pages)
            self.assertEqual(cache.demotions, 1)
            cache.check()
            store.flush()

    def test_03_saria_hot_reuse_admit(self):
        with tempfile.TemporaryDirectory() as td:
            cache, tier, kv, sp, store = self._make_tier(td, admission_mode="saria", admit_evict=1, admit_reuse=2)
            ids = list(range(2000, 2600))
            insert_seq(cache, kv, sp, ids)
            cache.backup(ids, resume_points=(len(ids),))
            self.assertEqual(tier.admit_skipped_backups, 1)

            cache.match(ids, touch=True)
            cache.backup(ids, resume_points=(len(ids),))
            self.assertEqual(tier.admit_skipped_backups, 2)

            cache.match(ids, touch=True)
            cache.backup(ids, resume_points=(len(ids),))
            tier.drain(cache)
            self.assertEqual(tier.admit_passed_backups, 1)
            self.assertGreater(tier.backed_blocks, 0)
            self.assertEqual(tier.tails, 1)
            cache.check()
            store.flush()

    def test_04_tutti_read_priority_pauses_writes(self):
        with tempfile.TemporaryDirectory() as td:
            cache, tier, kv, sp, store = self._make_tier(td, admission_mode="eager", read_priority=True)
            ids = list(range(3000, 3600))
            insert_seq(cache, kv, sp, ids)
            cache.backup(ids, resume_points=(len(ids),))
            self.assertGreater(len(tier.queue), 0)

            tier._job = object()
            tier._gather_queued(wait=False, prefilling=False)
            self.assertEqual(tier.write_paused_steps, 1)
            self.assertEqual(tier.backed_blocks, 0)

            tier._job = None
            tier.drain(cache)
            self.assertGreater(tier.backed_blocks, 0)
            self.assertEqual(tier.tails, 1)
            st = cache.stats()
            self.assertEqual(st["ssd"]["write_paused_steps"], 1)
            cache.check()
            store.flush()


if __name__ == "__main__":
    unittest.main(verbosity=2)

