"""Contracts for refractometer null masking, sentinel filtering, and moment scaling."""

from __future__ import annotations

from dataclasses import dataclass


MISSING_SENTINELS = frozenset((-999.0, -9999.0))


@dataclass(frozen=True, slots=True)
class SensorBounds:
    """Physical operating ranges for decoction kettle instrumentation."""

    brix_range: tuple[float, float] = (0.0, 95.0)
    density_range: tuple[float, float] = (0.80, 1.80)
    steam_min: float = 0.0
    vacuum_range: tuple[float, float] = (0.0, 150.0)
    target_range: tuple[float, float] = (0.0, 98.0)
    zero_var_eps: float = 1e-12


@dataclass(frozen=True, slots=True)
class MaskedKettleSample:
    """Validated kettle record with inactive slots strictly zeroed."""

    run_id: str
    kettle_id: str
    shard_id: str
    assay_ts: float
    active: bool
    mask_reason: str
    features: tuple[float, float, float, float]
    target: float
    weight: float


@dataclass(frozen=True, slots=True)
class BatchFeatureMoments:
    """Centered batch moments across active kettle channels."""

    active_count: int
    total_weight: float
    means: tuple[float, float, float, float]
    stds: tuple[float, float, float, float]
    target_mean: float
    target_std: float


@dataclass(frozen=True, slots=True)
class NormalizedKettleSample:
    """Scaled kettle feature vector ready for deterministic shard folding."""

    run_id: str
    kettle_id: str
    shard_id: str
    assay_ts: float
    active: bool
    x_norm: tuple[float, float, float, float]
    y_centered: float
    weight: float
