"""Steam-surge residual gating, log-shifted outlier weighting, and stale state isolation."""

from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from decoction_kettle_merge.apothecary_wal_db.contracts import RecipeSnapshot
from decoction_kettle_merge.apothecary_wal_db.service import ApothecaryWalLedger
from decoction_kettle_merge.boil_weight_accum.contracts import WeightAccumulatorState
from decoction_kettle_merge.boil_weight_accum.service import BoilWeightAccumulator
from decoction_kettle_merge.brix_null_mask.contracts import NormalizedKettleSample
from decoction_kettle_merge.herbal_shard_fold.contracts import ModelParameters

from .contracts import (
    DriftFenceConfig,
    DriftVerdict,
    KettleReliability,
)


class DecoctDriftFence:
    """Evaluates kettle residuals, suppresses steam-surge outliers, and isolates stale epochs."""

    def __init__(self, config: DriftFenceConfig | None = None) -> None:
        self.config = config or DriftFenceConfig()

    @staticmethod
    def _max_shifted_softmax(scores: Sequence[float]) -> list[float]:
        """Normalize exponential scores using maximum-logit shifting for numeric stability."""
        if not scores:
            return []
        finite_scores = [s if math.isfinite(s) else -1e9 for s in scores]
        anchor = max(finite_scores)
        shifted = [s - anchor for s in finite_scores]
        exps = [math.exp(max(val, -700.0)) for val in shifted]
        denom = sum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(scores)
            return [uniform for _ in scores]
        return [e / denom for e in exps]

    def compute_kettle_reliabilities(
        self,
        samples: Sequence[NormalizedKettleSample],
        params: ModelParameters,
        config: DriftFenceConfig | None = None,
    ) -> tuple[KettleReliability, ...]:
        """Compute per-kettle residual dispersion and soft outlier weights."""
        cfg = config or self.config
        grouped: dict[str, list[float]] = {}
        for sample in samples:
            if not sample.active or sample.weight <= 0.0:
                continue
            pred = sum(params.weights[j] * sample.x_norm[j] for j in range(4)) + params.bias
            abs_err = abs(pred - sample.y_centered)
            if math.isfinite(abs_err):
                grouped.setdefault(sample.kettle_id, []).append(abs_err)

        if not grouped:
            return ()

        kettles = sorted(grouped)
        mean_res = {k: sum(grouped[k]) / len(grouped[k]) for k in kettles}
        vals = [mean_res[k] for k in kettles]
        med = float(median(vals))
        abs_devs = [abs(v - med) for v in vals]
        mad = float(median(abs_devs))
        scale = max(mad * 1.4826, 1e-9)

        temp = max(cfg.outlier_temp, 1e-6)
        raw_scores: list[float] = []
        z_scores: dict[str, float] = {}
        for k in kettles:
            z = (mean_res[k] - med) / scale
            z_scores[k] = z
            capped_z = min(max(z, 0.0), 1000.0)
            raw_scores.append(-capped_z / temp)

        rel_weights = self._max_shifted_softmax(raw_scores)
        results: list[KettleReliability] = []
        for idx, k in enumerate(kettles):
            z = z_scores[k]
            results.append(
                KettleReliability(
                    kettle_id=k,
                    sample_count=len(grouped[k]),
                    mean_abs_residual=mean_res[k],
                    z_score=z,
                    reliability_weight=rel_weights[idx],
                    is_outlier=z > cfg.max_residual_z,
                )
            )
        return tuple(results)

    def evaluate_gate(
        self,
        samples: Sequence[NormalizedKettleSample],
        proposed_params: ModelParameters,
        baseline_params: ModelParameters,
        active_snapshot: RecipeSnapshot,
        expected_epoch: int,
        config: DriftFenceConfig | None = None,
    ) -> DriftVerdict:
        """Verify version/epoch currency, parameter drift limits, and active sample ratio."""
        cfg = config or self.config
        total = len(samples)
        active_count = sum(1 for s in samples if s.active and s.weight > 0.0)
        active_ratio = (active_count / total) if total > 0 else 0.0

        delta_vec = [proposed_params.weights[j] - baseline_params.weights[j] for j in range(4)]
        delta_vec.append(proposed_params.bias - baseline_params.bias)
        drift_norm = BoilWeightAccumulator.safe_l2_norm(delta_vec)

        reliabilities = self.compute_kettle_reliabilities(samples, proposed_params, cfg)
        outliers = tuple(r.kettle_id for r in reliabilities if r.is_outlier)

        if proposed_params.recipe_version != active_snapshot.recipe_version:
            return DriftVerdict(
                approved=False,
                block_reason="stale_recipe_version",
                recipe_version=proposed_params.recipe_version,
                checkpoint_epoch=expected_epoch,
                active_ratio=active_ratio,
                weight_drift_norm=drift_norm,
                outlier_kettles=outliers,
                reliabilities=reliabilities,
            )

        if expected_epoch != active_snapshot.state_epoch:
            return DriftVerdict(
                approved=False,
                block_reason="stale_checkpoint_epoch",
                recipe_version=proposed_params.recipe_version,
                checkpoint_epoch=expected_epoch,
                active_ratio=active_ratio,
                weight_drift_norm=drift_norm,
                outlier_kettles=outliers,
                reliabilities=reliabilities,
            )

        if total > 0 and active_ratio < cfg.min_active_ratio:
            return DriftVerdict(
                approved=False,
                block_reason="insufficient_active_kettles",
                recipe_version=proposed_params.recipe_version,
                checkpoint_epoch=expected_epoch,
                active_ratio=active_ratio,
                weight_drift_norm=drift_norm,
                outlier_kettles=outliers,
                reliabilities=reliabilities,
            )

        if drift_norm > cfg.max_weight_drift:
            return DriftVerdict(
                approved=False,
                block_reason="weight_drift_exceeded",
                recipe_version=proposed_params.recipe_version,
                checkpoint_epoch=expected_epoch,
                active_ratio=active_ratio,
                weight_drift_norm=drift_norm,
                outlier_kettles=outliers,
                reliabilities=reliabilities,
            )

        return DriftVerdict(
            approved=True,
            block_reason="",
            recipe_version=proposed_params.recipe_version,
            checkpoint_epoch=expected_epoch,
            active_ratio=active_ratio,
            weight_drift_norm=drift_norm,
            outlier_kettles=outliers,
            reliabilities=reliabilities,
        )

    @staticmethod
    def reconcile_accumulator(
        ledger: ApothecaryWalLedger,
        acc_state: WeightAccumulatorState,
        accumulator: BoilWeightAccumulator | None = None,
    ) -> tuple[WeightAccumulatorState, bool]:
        """Isolate and reset accumulator whenever ledger version or epoch has advanced."""
        snap = ledger.get_active_snapshot()
        if (
            acc_state.recipe_version != snap.recipe_version
            or acc_state.checkpoint_epoch != snap.state_epoch
        ):
            mgr = accumulator or BoilWeightAccumulator()
            return mgr.reset_to_snapshot(snap), True
        return acc_state, False
