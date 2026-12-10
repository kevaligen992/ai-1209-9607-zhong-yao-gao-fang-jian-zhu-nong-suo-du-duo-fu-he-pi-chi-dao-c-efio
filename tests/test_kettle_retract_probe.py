"""Unit tests for five-way numerical parity, fault replay, and linear bench probe."""

from __future__ import annotations

import unittest

from decoction_kettle_merge.kettle_batch_ingest import KettleAssayRecord
from decoction_kettle_merge.kettle_retract_probe import KettleRetractProbe


class TestKettleRetractProbe(unittest.TestCase):
    """Tests for KettleRetractProbe."""

    def setUp(self) -> None:
        self.probe = KettleRetractProbe()

    def test_five_way_parity_with_wash_and_sentinels(self) -> None:
        records = self.probe.generate_synthetic_kettles(
            24,
            seed=42,
            include_wash=True,
            include_sentinels=True,
        )
        parity = self.probe.verify_five_way_parity(records)
        self.assertTrue(parity.all_match)
        self.assertEqual(parity.max_weight_diff, 0.0)
        self.assertEqual(parity.max_bias_diff, 0.0)

    def test_wash_slot_padding_produces_zero_weight_delta(self) -> None:
        clean = self.probe.generate_synthetic_kettles(10, seed=5, include_wash=False, include_sentinels=False)
        padded = list(clean) + [
            KettleAssayRecord(
                run_id=f"pad-{i}",
                kettle_id="",
                shard_id="wash",
                assay_ts=100.0,
                brix_pct=90.0,
                relative_density=1.5,
                steam_flow_kg_h=400.0,
                vacuum_kpa=90.0,
                target_paste_brix=90.0,
                is_wash_slot=True,
                sample_weight=1.0,
            )
            for i in range(15)
        ]
        p_clean = self.probe.verify_five_way_parity(clean)
        p_padded = self.probe.verify_five_way_parity(padded)
        self.assertEqual(p_clean.full_weights, p_padded.full_weights)

    def test_future_cook_sample_excluded_from_parity_weights(self) -> None:
        base = self.probe.generate_synthetic_kettles(10, seed=8, include_wash=False, include_sentinels=False)
        future = KettleAssayRecord(
            run_id="run-future",
            kettle_id="K-09",
            shard_id="line-C",
            assay_ts=99999.0,
            brix_pct=85.0,
            relative_density=1.4,
            steam_flow_kg_h=450.0,
            vacuum_kpa=80.0,
            target_paste_brix=88.0,
        )
        p1 = self.probe.verify_five_way_parity(base, cutoff_ts=2000.0)
        p2 = self.probe.verify_five_way_parity(base + [future], cutoff_ts=2000.0)
        self.assertEqual(p1.full_weights, p2.full_weights)

    def test_large_offset_steam_parity_zero_drift(self) -> None:
        records = self.probe.generate_synthetic_kettles(14, seed=19, steam_offset=1e11)
        parity = self.probe.verify_five_way_parity(records)
        self.assertTrue(parity.all_match)
        self.assertLessEqual(parity.max_weight_diff, 1e-12)

    def test_fault_replay_passes_all_invariants(self) -> None:
        summary = self.probe.run_fault_replay()
        self.assertTrue(summary.parity_ok)
        self.assertTrue(summary.wash_mask_zero_ok)
        self.assertTrue(summary.future_fence_ok)
        self.assertTrue(summary.extreme_scale_ok)
        self.assertTrue(summary.retraction_ok)
        self.assertTrue(summary.rollback_isolation_ok)
        self.assertTrue(summary.all_passed)

    def test_linear_bench_probe_returns_bounded_metrics(self) -> None:
        res = self.probe.run_linear_bench(items=120)
        self.assertEqual(res.items, 120)
        self.assertGreater(res.throughput_items_per_s, 0.0)
        self.assertGreater(res.peak_memory_kb, 0.0)
        self.assertTrue(res.linear_ok)
