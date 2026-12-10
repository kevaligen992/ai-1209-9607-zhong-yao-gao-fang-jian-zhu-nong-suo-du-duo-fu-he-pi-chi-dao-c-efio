"""Weight accumulation, gradient norm clipping, and decayed step scheduler."""

from __future__ import annotations

import math
from typing import Sequence

from decoction_kettle_merge.apothecary_wal_db.contracts import RecipeSnapshot
from decoction_kettle_merge.herbal_shard_fold.contracts import (
    ModelParameters,
    ShardFoldState,
)
from decoction_kettle_merge.herbal_shard_fold.service import HerbalShardFolder

from .contracts import (
    ScheduleConfig,
    StaleAccumulatorError,
    WeightAccumulatorState,
    WeightStepReceipt,
)


class BoilWeightAccumulator:
    """Manages version-bound gradient accumulation and clipped learning-rate updates."""

    def __init__(self, folder: HerbalShardFolder | None = None) -> None:
        self._folder = folder or HerbalShardFolder()

    @staticmethod
    def init_from_snapshot(snapshot: RecipeSnapshot) -> WeightAccumulatorState:
        """Create a clean accumulator bound to an authoritative recipe snapshot."""
        params = ModelParameters(
            recipe_version=snapshot.recipe_version,
            weights=snapshot.weights,
            bias=snapshot.bias,
            step_index=snapshot.step_index,
        )
        return WeightAccumulatorState(
            recipe_version=snapshot.recipe_version,
            checkpoint_epoch=snapshot.state_epoch,
            params=params,
            pending_fold=None,
            last_grad_norm=0.0,
            effective_lr=0.0,
        )

    @staticmethod
    def safe_l2_norm(values: Sequence[float]) -> float:
        """Compute L2 norm with max-abs rescaling to prevent overflow or underflow."""
        finite_vals = [abs(float(v)) for v in values if math.isfinite(v)]
        if not finite_vals:
            return 0.0
        scale = max(finite_vals)
        if scale == 0.0:
            return 0.0
        sum_sq = sum((v / scale) ** 2 for v in finite_vals)
        return scale * math.sqrt(sum_sq)

    def accumulate_fold(
        self,
        state: WeightAccumulatorState,
        fold: ShardFoldState,
    ) -> WeightAccumulatorState:
        """Merge a micro-batch or shard fold into pending_fold after version check."""
        if fold.recipe_version != state.recipe_version:
            raise StaleAccumulatorError(
                f"fold version {fold.recipe_version!r} mismatches accumulator {state.recipe_version!r}"
            )
        if state.pending_fold is None:
            merged = fold
        else:
            merged = self._folder.merge_states((state.pending_fold, fold))
        return WeightAccumulatorState(
            recipe_version=state.recipe_version,
            checkpoint_epoch=state.checkpoint_epoch,
            params=state.params,
            pending_fold=merged,
            last_grad_norm=state.last_grad_norm,
            effective_lr=state.effective_lr,
        )

    def step(
        self,
        state: WeightAccumulatorState,
        config: ScheduleConfig,
        expected_snapshot: RecipeSnapshot | None = None,
    ) -> tuple[WeightAccumulatorState, WeightStepReceipt]:
        """Apply one synchronized, clipped, decayed gradient step over pending_fold."""
        if expected_snapshot is not None:
            if (
                expected_snapshot.recipe_version != state.recipe_version
                or expected_snapshot.state_epoch != state.checkpoint_epoch
            ):
                raise StaleAccumulatorError(
                    f"stale accumulator ({state.recipe_version}, epoch={state.checkpoint_epoch}) "
                    f"for snapshot ({expected_snapshot.recipe_version}, epoch={expected_snapshot.state_epoch})"
                )

        if state.pending_fold is None or state.pending_fold.active_count == 0:
            receipt = WeightStepReceipt(
                recipe_version=state.recipe_version,
                checkpoint_epoch=state.checkpoint_epoch,
                prev_step=state.params.step_index,
                next_step=state.params.step_index,
                effective_lr=0.0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                active_samples=0,
                updated_params=state.params,
            )
            cleared = WeightAccumulatorState(
                recipe_version=state.recipe_version,
                checkpoint_epoch=state.checkpoint_epoch,
                params=state.params,
                pending_fold=None,
                last_grad_norm=0.0,
                effective_lr=0.0,
            )
            return cleared, receipt

        metrics = self._folder.finalize_metrics(state.pending_fold)
        reg_grad_w = [
            metrics.avg_grad_w[j] + config.l2_reg * state.params.weights[j]
            for j in range(4)
        ]
        raw_grad_b = metrics.avg_grad_b
        raw_norm = self.safe_l2_norm(reg_grad_w + [raw_grad_b])

        was_clipped = False
        scale = 1.0
        if config.max_grad_norm > 0.0 and raw_norm > config.max_grad_norm:
            scale = config.max_grad_norm / raw_norm
            was_clipped = True

        clipped_w = [g * scale for g in reg_grad_w]
        clipped_b = raw_grad_b * scale
        clipped_norm = self.safe_l2_norm(clipped_w + [clipped_b])

        step_idx = state.params.step_index
        decay_pow = min(max(step_idx, 0), 1000)
        eff_lr = config.base_lr * (config.decay_gamma ** decay_pow)

        new_w = tuple(state.params.weights[j] - eff_lr * clipped_w[j] for j in range(4))
        new_b = state.params.bias - eff_lr * clipped_b
        next_step = step_idx + 1

        updated = ModelParameters(
            recipe_version=state.recipe_version,
            weights=(new_w[0], new_w[1], new_w[2], new_w[3]),
            bias=new_b,
            step_index=next_step,
        )
        next_state = WeightAccumulatorState(
            recipe_version=state.recipe_version,
            checkpoint_epoch=state.checkpoint_epoch,
            params=updated,
            pending_fold=None,
            last_grad_norm=clipped_norm,
            effective_lr=eff_lr,
        )
        receipt = WeightStepReceipt(
            recipe_version=state.recipe_version,
            checkpoint_epoch=state.checkpoint_epoch,
            prev_step=step_idx,
            next_step=next_step,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            active_samples=metrics.active_count,
            updated_params=updated,
        )
        return next_state, receipt

    def reset_to_snapshot(self, snapshot: RecipeSnapshot) -> WeightAccumulatorState:
        """Discard any pending gradients and rebind cleanly to snapshot."""
        return self.init_from_snapshot(snapshot)
