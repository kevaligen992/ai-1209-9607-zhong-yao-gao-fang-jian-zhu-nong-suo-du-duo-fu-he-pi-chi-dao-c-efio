"""Unit tests for steam-surge residual gating, outlier weighting, and stale isolation."""

from __future__ import annotations

import math
import unittest

from decoction_kettle_merge.apothecary_wal_db import ApothecaryWalLedger, RecipeSnapshot
from decoction_kettle_merge.boil_weight_accum import BoilWeightAccumulator
from decoction_kettle_merge.brix_null_mask import NormalizedKettleSample
from decoction_kettle_merge.decoct_drift_fence import DecoctDriftFence, DriftFenceConfig
from decoction_kettle_merge.herbal_shard_fold import HerbalShardFolder, ModelParameters


class TestDecoctDriftFence(unittest.TestCase):
    """Tests for DecoctDriftFence."""

    def setUp(self) -> None:
        self.fence = DecoctDriftFence(DriftFenceConfig())

    def test_steam_surge_outlier_kettle_down_weighted(self) -> None:
        params = ModelParameters("v1", (0.5, 0.0, 0.0, 0.0), 0.0, 1)
        samples = [
            NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 0.5, 1.0),
            NormalizedKettleSample("r2", "K-02", "line-A", 2.0, True, (1.0, 0.0, 0.0, 0.0), 0.55, 1.0),
            NormalizedKettleSample("r3", "K-03", "line-A", 3.0, True, (1.0, 0.0, 0.0, 0.0), 0.48, 1.0),
            NormalizedKettleSample("r4", "K-04", "line-A", 4.0, True, (1.0, 0.0, 0.0, 0.0), 25.0, 1.0),
        ]
        rels = self.fence.compute_kettle_reliabilities(samples, params)
        by_k = {r.kettle_id: r for r in rels}
        self.assertTrue(by_k["K-04"].is_outlier)
        self.assertFalse(by_k["K-01"].is_outlier)
        self.assertLess(by_k["K-04"].reliability_weight, by_k["K-01"].reliability_weight)
        self.assertAlmostEqual(sum(r.reliability_weight for r in rels), 1.0, places=9)

    def test_extreme_residual_log_shift_avoids_overflow(self) -> None:
        params = ModelParameters("v1", (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        samples = [
            NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 1e150, 1.0),
            NormalizedKettleSample("r2", "K-02", "line-A", 2.0, True, (1.0, 0.0, 0.0, 0.0), 2e150, 1.0),
        ]
        rels = self.fence.compute_kettle_reliabilities(samples, params)
        self.assertEqual(len(rels), 2)
        self.assertTrue(all(math.isfinite(r.reliability_weight) for r in rels))
        self.assertAlmostEqual(sum(r.reliability_weight for r in rels), 1.0, places=9)

    def test_stale_recipe_version_commit_blocked(self) -> None:
        snap = RecipeSnapshot("v2", (1.0, 1.0, 1.0, 1.0), (0.1, 0.0, 0.0, 0.0), 0.0, 0, 2, 2, 0.0)
        stale_p = ModelParameters("v1", (0.1, 0.0, 0.0, 0.0), 0.0, 1)
        verdict = self.fence.evaluate_gate((), stale_p, stale_p, snap, expected_epoch=2)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.block_reason, "stale_recipe_version")

    def test_stale_checkpoint_epoch_commit_blocked(self) -> None:
        snap = RecipeSnapshot("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.0, 0.0, 0.0), 0.0, 0, 3, 4, 0.0)
        p = ModelParameters("v1", (0.1, 0.0, 0.0, 0.0), 0.0, 1)
        verdict = self.fence.evaluate_gate((), p, p, snap, expected_epoch=3)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.block_reason, "stale_checkpoint_epoch")

    def test_weight_drift_and_low_active_ratio_blocked(self) -> None:
        snap = RecipeSnapshot("v1", (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0, 1, 1, 0.0)
        base_p = ModelParameters("v1", (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        big_p = ModelParameters("v1", (5.0, 0.0, 0.0, 0.0), 0.0, 1)
        active = [NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 1.0, 1.0)]
        verdict_drift = self.fence.evaluate_gate(active, big_p, base_p, snap, expected_epoch=1)
        self.assertFalse(verdict_drift.approved)
        self.assertEqual(verdict_drift.block_reason, "weight_drift_exceeded")

        mostly_wash = [
            NormalizedKettleSample(f"w{i}", "", "wash", float(i), False, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0)
            for i in range(25)
        ] + active
        verdict_low = self.fence.evaluate_gate(mostly_wash, base_p, base_p, snap, expected_epoch=1)
        self.assertFalse(verdict_low.approved)
        self.assertEqual(verdict_low.block_reason, "insufficient_active_kettles")

    def test_reconcile_accumulator_isolates_rolled_back_state(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            s_v1 = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.0, 0.0, 0.0), 0.0, True)
            ledger.seed_recipe("v2", (1.2, 1.0, 1.0, 1.0), (0.2, 0.0, 0.0, 0.0), 0.0, False)
            accum = BoilWeightAccumulator()
            folder = HerbalShardFolder()
            acc_v1 = accum.init_from_snapshot(s_v1)
            sample = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 1.0, 1.0)
            acc_v1 = accum.accumulate_fold(acc_v1, folder.fold_samples([sample], acc_v1.params))
            self.assertIsNotNone(acc_v1.pending_fold)

            ledger.rollback_recipe_version("v2", expected_lock_rev=s_v1.lock_rev)
            isolated, changed = self.fence.reconcile_accumulator(ledger, acc_v1, accum)
            self.assertTrue(changed)
            self.assertEqual(isolated.recipe_version, "v2")
            self.assertIsNone(isolated.pending_fold)
        finally:
            ledger.close()
