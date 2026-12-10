"""Contracts for multi-split parity verification, retraction probing, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityComparison:
    """Comparison across single-item, micro-batch, full-batch, shuffled, and sharded runs."""

    max_weight_diff: float
    max_bias_diff: float
    single_weights: tuple[float, float, float, float]
    micro_weights: tuple[float, float, float, float]
    full_weights: tuple[float, float, float, float]
    shuffled_weights: tuple[float, float, float, float]
    sharded_weights: tuple[float, float, float, float]
    all_match: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize parity comparison summary."""
        return {
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "single_weights": list(self.single_weights),
            "micro_weights": list(self.micro_weights),
            "full_weights": list(self.full_weights),
            "shuffled_weights": list(self.shuffled_weights),
            "sharded_weights": list(self.sharded_weights),
            "all_match": self.all_match,
        }


@dataclass(frozen=True, slots=True)
class BenchProbeResult:
    """Throughput, latency, peak memory, and linear scaling telemetry."""

    items: int
    elapsed_ms: float
    throughput_items_per_s: float
    p95_batch_ms: float
    peak_memory_kb: float
    half_scale_ms: float
    scaling_ratio: float
    linear_ok: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark metrics to JSON-compatible dictionary."""
        return {
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_s": round(self.throughput_items_per_s, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "half_scale_ms": round(self.half_scale_ms, 3),
            "scaling_ratio": round(self.scaling_ratio, 3),
            "linear_ok": self.linear_ok,
        }


@dataclass(frozen=True, slots=True)
class FaultReplaySummary:
    """Aggregate report from deterministic invariance and fault-replay probes."""

    parity_ok: bool
    wash_mask_zero_ok: bool
    future_fence_ok: bool
    extreme_scale_ok: bool
    retraction_ok: bool
    rollback_isolation_ok: bool
    all_passed: bool
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        """Serialize fault-replay verification report."""
        return {
            "parity_ok": self.parity_ok,
            "wash_mask_zero_ok": self.wash_mask_zero_ok,
            "future_fence_ok": self.future_fence_ok,
            "extreme_scale_ok": self.extreme_scale_ok,
            "retraction_ok": self.retraction_ok,
            "rollback_isolation_ok": self.rollback_isolation_ok,
            "all_passed": self.all_passed,
            "details": self.details,
        }
