"""Linear time / bounded-memory benchmark for cross-shift kettle attribution."""

from __future__ import annotations

import random
import time
import tracemalloc
from dataclasses import dataclass

from .contracts import ConflictPolicy, KettleIntakeEvent, ShiftWindow
from .service import ShiftHandoffService


@dataclass(frozen=True, slots=True)
class ShiftHandoffBenchResult:
    """Timing and memory telemetry for the cross-shift attribution pass."""

    items: int
    elapsed_ms: float
    half_scale_ms: float
    scaling_ratio: float
    peak_memory_kb: float
    throughput_items_per_s: float
    within_three_x_budget: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark result to a JSON-compatible dictionary."""
        return {
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "half_scale_ms": round(self.half_scale_ms, 3),
            "scaling_ratio": round(self.scaling_ratio, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "throughput_items_per_s": round(self.throughput_items_per_s, 2),
            "within_three_x_budget": self.within_three_x_budget,
        }


def generate_shift_events(count: int, seed: int = 2026) -> tuple[tuple[ShiftWindow, ...], list[KettleIntakeEvent]]:
    """Generate reproducible intake events spread across four consecutive 8-hour shifts."""
    rng = random.Random(seed)
    shift_len = 8.0 * 3600.0
    shifts = tuple(
        ShiftWindow(shift_id=f"shift-{idx + 1}", start_ts=idx * shift_len, end_ts=(idx + 1) * shift_len)
        for idx in range(4)
    )
    events: list[KettleIntakeEvent] = []
    for idx in range(count):
        shift_idx = idx % 4
        # Most events sit inside their shift; ~8% straddle a handover boundary with a skewed clock.
        if idx % 12 == 5 and shift_idx < 3:
            device_ts = shifts[shift_idx].end_ts - 30.0 + rng.uniform(0.0, 90.0)
        else:
            device_ts = shifts[shift_idx].start_ts + rng.uniform(60.0, shift_len - 120.0)
        arrival_ts = device_ts + rng.uniform(-120.0, 120.0)
        events.append(
            KettleIntakeEvent(
                run_id=f"run-{idx:05d}",
                kettle_id=f"K-{(idx % 8) + 1:02d}",
                shard_id=("line-A", "line-B", "line-C")[idx % 3],
                device_ts=device_ts,
                arrival_seq=idx,
                arrival_ts=arrival_ts,
                brix_pct=32.0 + (idx % 14) * 1.1,
                target_paste_brix=60.0 + (idx % 6) * 0.8,
            )
        )
    return shifts, events


def run_shift_handoff_bench(items: int = 800) -> ShiftHandoffBenchResult:
    """Measure O(N) latency scaling and tracemalloc peak for the attribution pipeline."""
    n_full = max(int(items), 40)
    n_half = max(n_full // 2, 20)

    half_shifts, half_events = generate_shift_events(n_half, seed=11)
    half_service = ShiftHandoffService(half_shifts, conflict_policy=ConflictPolicy.HOLD_PENDING)
    t_h0 = time.perf_counter()
    half_service.attribute_events(half_events)
    half_ms = (time.perf_counter() - t_h0) * 1000.0

    shifts, events = generate_shift_events(n_full, seed=22)
    service = ShiftHandoffService(shifts, conflict_policy=ConflictPolicy.HOLD_PENDING)
    t0 = time.perf_counter()
    report = service.attribute_events(events)
    for account in report.accounts:
        service.settle_shift(account.shift_id)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    tracemalloc.start()
    mem_service = ShiftHandoffService(shifts, conflict_policy=ConflictPolicy.HOLD_PENDING)
    mem_service.attribute_events(events)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    scaling_ratio = (elapsed_ms / half_ms) if half_ms > 0.0 else 1.0
    throughput = (n_full / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
    # Doubling the workload must not triple the latency; the whole pass stays linear in N.
    within_budget = scaling_ratio < 3.0
    return ShiftHandoffBenchResult(
        items=n_full,
        elapsed_ms=elapsed_ms,
        half_scale_ms=half_ms,
        scaling_ratio=scaling_ratio,
        peak_memory_kb=peak_bytes / 1024.0,
        throughput_items_per_s=throughput,
        within_three_x_budget=within_budget,
    )
