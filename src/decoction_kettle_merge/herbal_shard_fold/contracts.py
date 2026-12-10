"""Contracts for deterministic kettle-shard feature and gradient folding."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


class VersionMismatchError(ValueError):
    """Raised when folding or merging states from incompatible recipe versions."""


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Linear concentration predictor weights bound to a recipe version."""

    recipe_version: str
    weights: tuple[float, float, float, float]
    bias: float
    step_index: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize parameters for snapshots and diagnostics."""
        return {
            "recipe_version": self.recipe_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "step_index": self.step_index,
        }


@dataclass(frozen=True, slots=True)
class ShardFoldState:
    """Order-invariant exact rational accumulator for micro-batches and kettle shards."""

    recipe_version: str
    active_count: int
    total_weight: Fraction
    anchor_key: tuple[str, str, float] | None
    anchor_x: tuple[Fraction, Fraction, Fraction, Fraction] | None
    sum_dx: tuple[Fraction, Fraction, Fraction, Fraction]
    sum_dx2: tuple[Fraction, Fraction, Fraction, Fraction]
    grad_w: tuple[Fraction, Fraction, Fraction, Fraction]
    grad_b: Fraction
    loss_sum: Fraction
    run_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FoldedBatchMetrics:
    """Finalized float metrics and deterministic digest from a folded state."""

    recipe_version: str
    active_count: int
    total_weight: float
    avg_grad_w: tuple[float, float, float, float]
    avg_grad_b: float
    mean_loss: float
    feature_means: tuple[float, float, float, float]
    feature_stds: tuple[float, float, float, float]
    digest: str

    def to_dict(self) -> dict[str, object]:
        """Serialize metrics to JSON-compatible dictionary."""
        return {
            "recipe_version": self.recipe_version,
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "avg_grad_w": list(self.avg_grad_w),
            "avg_grad_b": self.avg_grad_b,
            "mean_loss": self.mean_loss,
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
            "digest": self.digest,
        }
