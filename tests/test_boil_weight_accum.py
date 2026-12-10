"""Unit tests for concentration weight accumulation, norm clipping, and decay schedule."""

from __future__ import annotations

import math
import unittest

from decoction_kettle_merge.apothecary_wal_db import RecipeSnapshot
from decoction_kettle_merge.boil_weight_accum import (
    BoilWeightAccumulator,
    ScheduleConfig,
    StaleAccumulatorError,
)
from decoction_kettle_merge.brix_null_mask import NormalizedKettleSample
from decoction_kettle_merge.herbal_shard_fold import HerbalShardFolder


def _snap(version: str = "v1", epoch: int = 1, step_idx: int = 0) -> RecipeSnapshot:
    return RecipeSnapshot(
        recipe_version=version,
        brix_scales=(1.0, 1.0, 1.0, 1.0),
        weights=(0.1, 0.2, -0.1, 0.05),
        bias=0.0,
        step_index=step_idx,
        lock_rev=1,
        state_epoch=epoch,
        updated_at=0.0,
    )


class TestBoilWeightAccum(unittest.TestCase):
    """Tests for BoilWeightAccumulator."""

    def setUp(self) -> None:
        self.folder = HerbalShardFolder()
        self.accum = BoilWeightAccumulator(self.folder)
        self.cfg = ScheduleConfig(base_lr=0.1, decay_gamma=0.9, max_grad_norm=2.0, l2_reg=0.0)

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        snap = _snap()
        samples = [
            NormalizedKettleSample(f"r{i}", "K-01", "line-A", float(i), True, (0.5 * i, -0.2, 0.3, 0.1), 1.2 * i, 1.0)
            for i in range(1, 7)
        ]
        acc_full = self.accum.init_from_snapshot(snap)
        acc_full = self.accum.accumulate_fold(acc_full, self.folder.fold_samples(samples, acc_full.params))
        _, rec_full = self.accum.step(acc_full, self.cfg, expected_snapshot=snap)

        acc_micro = self.accum.init_from_snapshot(snap)
        for idx in range(0, len(samples), 2):
            fold = self.folder.fold_samples(samples[idx : idx + 2], acc_micro.params)
            acc_micro = self.accum.accumulate_fold(acc_micro, fold)
        _, rec_micro = self.accum.step(acc_micro, self.cfg, expected_snapshot=snap)

        self.assertEqual(rec_full.updated_params, rec_micro.updated_params)

    def test_l2_gradient_norm_clipping_and_extreme_scale_safety(self) -> None:
        snap = _snap()
        acc = self.accum.init_from_snapshot(snap)
        huge = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1e150, 0.0, 0.0, 0.0), 1e150, 1.0)
        fold = self.folder.fold_samples([huge], acc.params)
        acc = self.accum.accumulate_fold(acc, fold)
        norm_val = BoilWeightAccumulator.safe_l2_norm([3e200, 4e200])
        self.assertTrue(math.isfinite(norm_val))
        self.assertAlmostEqual(norm_val / 5e200, 1.0, places=9)

        large = NormalizedKettleSample("r2", "K-01", "line-A", 2.0, True, (10.0, 10.0, 0.0, 0.0), -20.0, 1.0)
        acc2 = self.accum.init_from_snapshot(snap)
        acc2 = self.accum.accumulate_fold(acc2, self.folder.fold_samples([large], acc2.params))
        _, receipt = self.accum.step(acc2, self.cfg)
        self.assertTrue(receipt.was_clipped)
        self.assertAlmostEqual(receipt.clipped_grad_norm, self.cfg.max_grad_norm, places=9)

    def test_decay_schedule_reduces_effective_lr_across_steps(self) -> None:
        s0 = _snap(step_idx=0)
        s2 = _snap(step_idx=2)
        sample = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (0.5, 0.1, 0.0, 0.0), 1.0, 1.0)

        a0 = self.accum.accumulate_fold(
            self.accum.init_from_snapshot(s0),
            self.folder.fold_samples([sample], self.accum.init_from_snapshot(s0).params),
        )
        a2 = self.accum.accumulate_fold(
            self.accum.init_from_snapshot(s2),
            self.folder.fold_samples([sample], self.accum.init_from_snapshot(s2).params),
        )
        _, r0 = self.accum.step(a0, self.cfg)
        _, r2 = self.accum.step(a2, self.cfg)
        self.assertAlmostEqual(r0.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(r2.effective_lr, 0.1 * (0.9 ** 2), places=12)

    def test_empty_pending_fold_performs_noop_step(self) -> None:
        snap = _snap()
        acc = self.accum.init_from_snapshot(snap)
        next_acc, receipt = self.accum.step(acc, self.cfg)
        self.assertEqual(receipt.active_samples, 0)
        self.assertEqual(next_acc.params, acc.params)

    def test_version_or_epoch_mismatch_raises_stale_error(self) -> None:
        snap_v1 = _snap(version="v1", epoch=1)
        snap_v2 = _snap(version="v2", epoch=1)
        snap_v1_e2 = _snap(version="v1", epoch=2)

        acc = self.accum.init_from_snapshot(snap_v1)
        sample = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 1.0, 1.0)
        fold_v2 = self.folder.fold_samples([sample], self.accum.init_from_snapshot(snap_v2).params)
        with self.assertRaises(StaleAccumulatorError):
            self.accum.accumulate_fold(acc, fold_v2)

        with self.assertRaises(StaleAccumulatorError):
            self.accum.step(acc, self.cfg, expected_snapshot=snap_v1_e2)

    def test_reset_to_snapshot_discards_pending_gradients(self) -> None:
        snap = _snap(version="v1", epoch=1)
        acc = self.accum.init_from_snapshot(snap)
        sample = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (1.0, 0.0, 0.0, 0.0), 1.0, 1.0)
        acc = self.accum.accumulate_fold(acc, self.folder.fold_samples([sample], acc.params))
        self.assertIsNotNone(acc.pending_fold)

        new_snap = _snap(version="v2", epoch=3)
        reset_acc = self.accum.reset_to_snapshot(new_snap)
        self.assertIsNone(reset_acc.pending_fold)
        self.assertEqual(reset_acc.recipe_version, "v2")
        self.assertEqual(reset_acc.checkpoint_epoch, 3)
