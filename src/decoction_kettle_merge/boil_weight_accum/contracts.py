"""Contracts for concentration predictor weight accumulation and decay scheduling."""

from __future__ import annotations

from dataclasses import dataclass

from decoction_kettle_merge.herbal_shard_fold.contracts import (
    ModelParameters,
    ShardFoldState,
)


class StaleAccumulatorError(RuntimeError):
    """Raised when accumulated gradients or steps do not match active recipe epoch."""


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    """Gradient clipping and exponential decay schedule parameters."""

    base_lr: float = 0.08
    decay_gamma: float = 0.95
    max_grad_norm: float = 5.0
    l2_reg: float = 1e-4


@dataclass(frozen=True, slots=True)
class WeightAccumulatorState:
    """Pending micro-batch gradient accumulation bound to a recipe version and epoch."""

    recipe_version: str
    checkpoint_epoch: int
    params: ModelParameters
    pending_fold: ShardFoldState | None = None
    last_grad_norm: float = 0.0
    effective_lr: float = 0.0


@dataclass(frozen=True, slots=True)
class WeightStepReceipt:
    """Diagnostics produced after applying one synchronized weight update step."""

    recipe_version: str
    checkpoint_epoch: int
    prev_step: int
    next_step: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    active_samples: int
    updated_params: ModelParameters

    def to_dict(self) -> dict[str, object]:
        """Serialize step receipt to JSON-compatible dictionary."""
        return {
            "recipe_version": self.recipe_version,
            "checkpoint_epoch": self.checkpoint_epoch,
            "prev_step": self.prev_step,
            "next_step": self.next_step,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "active_samples": self.active_samples,
            "updated_params": self.updated_params.to_dict(),
        }
