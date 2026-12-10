"""Contracts for steam-surge residual gating, outlier down-weighting, and stale state fencing."""

from __future__ import annotations

from dataclasses import dataclass


class StaleVersionFenceError(RuntimeError):
    """Raised when a commit attempt carries a superseded recipe version or state epoch."""


@dataclass(frozen=True, slots=True)
class DriftFenceConfig:
    """Thresholds for outlier kettle suppression and parameter drift gating."""

    max_residual_z: float = 3.5
    outlier_temp: float = 1.5
    min_active_ratio: float = 0.05
    max_weight_drift: float = 2.0


@dataclass(frozen=True, slots=True)
class KettleReliability:
    """Per-kettle residual assessment and normalized soft reliability weight."""

    kettle_id: str
    sample_count: int
    mean_abs_residual: float
    z_score: float
    reliability_weight: float
    is_outlier: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize kettle reliability entry."""
        return {
            "kettle_id": self.kettle_id,
            "sample_count": self.sample_count,
            "mean_abs_residual": self.mean_abs_residual,
            "z_score": self.z_score,
            "reliability_weight": self.reliability_weight,
            "is_outlier": self.is_outlier,
        }


@dataclass(frozen=True, slots=True)
class DriftVerdict:
    """Gate decision determining whether updated parameters may commit to WAL ledger."""

    approved: bool
    block_reason: str
    recipe_version: str
    checkpoint_epoch: int
    active_ratio: float
    weight_drift_norm: float
    outlier_kettles: tuple[str, ...]
    reliabilities: tuple[KettleReliability, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize verdict summary for diagnostics and HTTP responses."""
        return {
            "approved": self.approved,
            "block_reason": self.block_reason,
            "recipe_version": self.recipe_version,
            "checkpoint_epoch": self.checkpoint_epoch,
            "active_ratio": self.active_ratio,
            "weight_drift_norm": self.weight_drift_norm,
            "outlier_kettles": list(self.outlier_kettles),
            "reliabilities": [r.to_dict() for r in self.reliabilities],
        }
