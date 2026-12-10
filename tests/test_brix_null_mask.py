"""Unit tests for refractometer sentinel filtering, wash masking, and scale protection."""

from __future__ import annotations

import math
import unittest

from decoction_kettle_merge.brix_null_mask import BrixNullMasker
from decoction_kettle_merge.kettle_batch_ingest import KettleAssayRecord


def _sample(
    run_id: str,
    brix: float | None = 40.0,
    density: float | None = 1.15,
    steam: float | None = 200.0,
    vacuum: float | None = 40.0,
    target: float | None = 60.0,
    is_wash: bool = False,
    kettle_id: str = "K-01",
    assay_ts: float = 100.0,
    weight: float = 1.0,
) -> KettleAssayRecord:
    return KettleAssayRecord(
        run_id=run_id,
        kettle_id=kettle_id,
        shard_id="line-A",
        assay_ts=assay_ts,
        brix_pct=brix,
        relative_density=density,
        steam_flow_kg_h=steam,
        vacuum_kpa=vacuum,
        target_paste_brix=target,
        is_wash_slot=is_wash,
        sample_weight=weight,
    )


class TestBrixNullMask(unittest.TestCase):
    """Tests for BrixNullMasker."""

    def setUp(self) -> None:
        self.masker = BrixNullMasker()

    def test_missing_refractometer_sentinels_zeroed(self) -> None:
        records = [
            _sample("r1", brix=40.0, target=60.0),
            _sample("r2", brix=-999.0, target=65.0),
            _sample("r3", brix=None, target=65.0),
            _sample("r4", density=float("nan"), target=65.0),
            _sample("r5", brix=120.0, target=65.0),
        ]
        masked = self.masker.mask_records(records)
        self.assertTrue(masked[0].active)
        for item in masked[1:]:
            self.assertFalse(item.active)
            self.assertEqual(item.features, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(item.weight, 0.0)
            self.assertEqual(item.target, 0.0)

    def test_wash_and_empty_slots_strict_zero_contribution(self) -> None:
        clean = [_sample("r1", brix=30.0, target=55.0), _sample("r2", brix=50.0, target=65.0)]
        with_wash = clean + [
            _sample("w1", brix=90.0, target=90.0, is_wash=True),
            _sample("w2", brix=90.0, target=90.0, kettle_id=""),
            _sample("w3", brix=90.0, target=90.0, weight=0.0),
        ]
        m_clean = self.masker.compute_moments(self.masker.mask_records(clean))
        m_wash = self.masker.compute_moments(self.masker.mask_records(with_wash))
        self.assertEqual(m_clean, m_wash)

        scaled_wash = self.masker.scale_samples(self.masker.mask_records(with_wash), m_wash)
        for item in scaled_wash[2:]:
            self.assertFalse(item.active)
            self.assertEqual(item.x_norm, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(item.y_centered, 0.0)

    def test_large_offset_steam_flow_variance_stability(self) -> None:
        base = 1e12
        records = [
            _sample("r1", steam=base + 1.0, brix=35.0, target=58.0),
            _sample("r2", steam=base + 3.0, brix=45.0, target=62.0),
        ]
        masked = self.masker.mask_records(records)
        moments = self.masker.compute_moments(masked)
        self.assertAlmostEqual(moments.stds[2], 1.0, places=9)
        scaled = self.masker.scale_samples(masked, moments)
        self.assertAlmostEqual(scaled[0].x_norm[2], -1.0, places=9)
        self.assertAlmostEqual(scaled[1].x_norm[2], 1.0, places=9)

    def test_extreme_scale_overflow_and_underflow_protection(self) -> None:
        records = [
            _sample("r1", steam=1e180, brix=30.0, target=55.0),
            _sample("r2", steam=3e180, brix=50.0, target=65.0),
        ]
        masked = self.masker.mask_records(records)
        moments = self.masker.compute_moments(masked)
        self.assertTrue(math.isfinite(moments.stds[2]))
        self.assertGreater(moments.stds[2], 0.0)
        scaled = self.masker.scale_samples(masked, moments)
        self.assertAlmostEqual(scaled[0].x_norm[2], -1.0, places=9)
        self.assertAlmostEqual(scaled[1].x_norm[2], 1.0, places=9)

    def test_constant_batch_zero_variance_guard(self) -> None:
        records = [
            _sample("r1", brix=55.0, density=1.2, steam=200.0, vacuum=40.0, target=64.0),
            _sample("r2", brix=55.0, density=1.2, steam=200.0, vacuum=40.0, target=64.0),
        ]
        masked = self.masker.mask_records(records)
        moments = self.masker.compute_moments(masked)
        self.assertEqual(moments.stds, (0.0, 0.0, 0.0, 0.0))
        scaled = self.masker.scale_samples(masked, moments)
        for item in scaled:
            self.assertEqual(item.x_norm, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(item.y_centered, 0.0)

    def test_future_cutoff_fence_inside_masker(self) -> None:
        records = [
            _sample("r1", assay_ts=50.0),
            _sample("r2", assay_ts=150.0, brix=90.0),
        ]
        masked = self.masker.mask_records(records, cutoff_ts=100.0)
        self.assertTrue(masked[0].active)
        self.assertFalse(masked[1].active)
        self.assertEqual(masked[1].mask_reason, "future_cutoff_fenced")
