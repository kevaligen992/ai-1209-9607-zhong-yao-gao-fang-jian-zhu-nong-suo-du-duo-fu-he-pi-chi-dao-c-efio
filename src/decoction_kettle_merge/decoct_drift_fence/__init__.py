"""Public exports for steam-surge residual gating and stale state isolation."""

from .contracts import (
    DriftFenceConfig,
    DriftVerdict,
    KettleReliability,
    StaleVersionFenceError,
)
from .service import DecoctDriftFence

__all__ = [
    "DecoctDriftFence",
    "DriftFenceConfig",
    "DriftVerdict",
    "KettleReliability",
    "StaleVersionFenceError",
]
