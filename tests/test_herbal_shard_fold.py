"""Unit tests for deterministic kettle-shard feature and gradient folding."""

from __future__ import annotations

import random
import unittest

from decoction_kettle_merge.brix_null_mask import NormalizedKettleSample
from decoction_kettle_merge.herbal_shard_fold import (
    HerbalShardFolder,
    ModelParameters,
    VersionMismatchError,
)


def _norm_samples(count: int) -> list[NormalizedKettleSample]:
    rng = random.Random(17)
    out: list[NormalizedKettleSample] = []
    for i in range(count):
        out.append(
            NormalizedKettleSample(
                run_id=f"run-{i:03d}",
                kettle_id=f"K-{(i % 4) + 1:02d}",
                shard_id=f"line-{chr(65 + (i % 3))}",
                assay_ts=100.0 + i,
                active=True,
                x_norm=(
                    rng.uniform(-2.0, 2.0),
                    rng.uniform(-1.5, 1.5),
                    rng.uniform(-1.0, 1.0),
                    rng.uniform(-0.8, 0.8),
                ),
                y_centered=rng.uniform(-3.0, 3.0),
                weight=1.0 + (i % 3) * 0.5,
            )
        )
    return out


class TestHerbalShardFold(unittest.TestCase):
    """Tests for HerbalShardFolder."""

    def setUp(self) -> None:
        self.folder = HerbalShardFolder()
        self.params = ModelParameters("v1", (0.1, -0.2, 0.05, 0.03), 0.02, 0)

    def test_single_vs_micro_vs_full_batch_exact_parity(self) -> None:
        samples = _norm_samples(12)
        m_full = self.folder.finalize_metrics(self.folder.fold_samples(samples, self.params))
        micro_states = [
            self.folder.fold_samples(samples[i : i + 3], self.params)
            for i in range(0, len(samples), 3)
        ]
        m_micro = self.folder.finalize_metrics(self.folder.merge_states(micro_states))
        single_states = [self.folder.fold_samples([s], self.params) for s in samples]
        m_single = self.folder.finalize_metrics(self.folder.merge_states(single_states))

        self.assertEqual(m_full.avg_grad_w, m_micro.avg_grad_w)
        self.assertEqual(m_full.avg_grad_w, m_single.avg_grad_w)
        self.assertEqual(m_full.avg_grad_b, m_micro.avg_grad_b)
        self.assertEqual(m_full.avg_grad_b, m_single.avg_grad_b)
        self.assertEqual(m_full.digest, m_single.digest)

    def test_arbitrary_shuffle_and_shard_merge_invariance(self) -> None:
        samples = _norm_samples(15)
        shuffled = list(samples)
        random.Random(55).shuffle(shuffled)

        shards: dict[str, list[NormalizedKettleSample]] = {}
        for s in shuffled:
            shards.setdefault(s.shard_id, []).append(s)

        shard_states = [self.folder.fold_samples(v, self.params) for v in shards.values()]
        m_shard = self.folder.finalize_metrics(self.folder.merge_states(shard_states))
        m_orig = self.folder.finalize_metrics(self.folder.fold_samples(samples, self.params))
        self.assertEqual(m_orig, m_shard)

    def test_empty_and_all_masked_fold_returns_zero_metrics(self) -> None:
        inactive = [
            NormalizedKettleSample("r0", "K-01", "line-A", 1.0, False, (9.0, 9.0, 9.0, 9.0), 5.0, 0.0)
        ]
        st = self.folder.fold_samples(inactive, self.params)
        metrics = self.folder.finalize_metrics(st)
        self.assertEqual(metrics.active_count, 0)
        self.assertEqual(metrics.avg_grad_w, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(metrics.avg_grad_b, 0.0)

    def test_parallel_moment_merge_with_large_offset(self) -> None:
        base = 1e11
        s1 = NormalizedKettleSample("a1", "K-01", "line-A", 1.0, True, (base + 1.0, 0.0, 0.0, 0.0), 0.0, 1.0)
        s2 = NormalizedKettleSample("a2", "K-02", "line-B", 2.0, True, (base + 3.0, 0.0, 0.0, 0.0), 0.0, 1.0)
        st1 = self.folder.fold_samples([s1], self.params)
        st2 = self.folder.fold_samples([s2], self.params)
        merged = self.folder.finalize_metrics(self.folder.merge_states([st2, st1]))
        self.assertAlmostEqual(merged.feature_stds[0], 1.0, places=9)

    def test_cross_version_fold_merge_raises_error(self) -> None:
        samples = _norm_samples(4)
        st_v1 = self.folder.fold_samples(samples[:2], ModelParameters("v1", (0.0, 0.0, 0.0, 0.0), 0.0, 0))
        st_v2 = self.folder.fold_samples(samples[2:], ModelParameters("v2", (0.0, 0.0, 0.0, 0.0), 0.0, 0))
        with self.assertRaises(VersionMismatchError):
            self.folder.merge_states([st_v1, st_v2])

    def test_deterministic_digest_stable_across_reordering(self) -> None:
        samples = _norm_samples(8)
        m_fwd = self.folder.finalize_metrics(self.folder.fold_samples(samples, self.params))
        m_rev = self.folder.finalize_metrics(self.folder.fold_samples(list(reversed(samples)), self.params))
        self.assertEqual(m_fwd.digest, m_rev.digest)

    def test_weighted_sample_gradient_exactness(self) -> None:
        p = ModelParameters("v1", (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        s = NormalizedKettleSample("r1", "K-01", "line-A", 1.0, True, (2.0, 0.0, 0.0, 0.0), 3.0, 4.0)
        metrics = self.folder.finalize_metrics(self.folder.fold_samples([s], p))
        self.assertAlmostEqual(metrics.avg_grad_w[0], -6.0, places=12)
        self.assertAlmostEqual(metrics.avg_grad_b, -3.0, places=12)
        self.assertAlmostEqual(metrics.mean_loss, 4.5, places=12)
