"""Cross-shift kettle attribution, handover settlement, and correction contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class AttributionStatus(str, Enum):
    """Lifecycle state of a single kettle-run cross-shift attribution."""

    CONFIRMED = "confirmed"
    PENDING_REVIEW = "pending_review"
    CORRECTED = "corrected"


class ConflictPolicy(str, Enum):
    """Ruling policy when device clock order and physical arrival order conflict without evidence."""

    HOLD_PENDING = "hold_pending"
    ARRIVAL_ORDER = "arrival_order"


class ShiftHandoffError(ValueError):
    """Raised when shift windows, intake events, or correction requests are invalid."""


@dataclass(frozen=True, slots=True)
class ShiftWindow:
    """A single work shift identified by shift_id and bounded by [start_ts, end_ts)."""

    shift_id: str
    start_ts: float
    end_ts: float

    def __post_init__(self) -> None:
        if not self.shift_id.strip():
            raise ShiftHandoffError("shift_id must be non-empty")
        if not (math.isfinite(self.start_ts) and math.isfinite(self.end_ts)):
            raise ShiftHandoffError("shift boundaries must be finite")
        if self.end_ts <= self.start_ts:
            raise ShiftHandoffError(
                f"shift {self.shift_id!r} end_ts {self.end_ts!r} must exceed start_ts {self.start_ts!r}"
            )

    def contains(self, ts: float) -> bool:
        """Return True when timestamp falls in the half-open shift interval [start, end)."""
        return self.start_ts <= ts < self.end_ts

    def to_dict(self) -> dict[str, object]:
        """Serialize shift window to a JSON-compatible dictionary."""
        return {"shift_id": self.shift_id, "start_ts": self.start_ts, "end_ts": self.end_ts}

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> ShiftWindow:
        """Construct a ShiftWindow from a raw mapping."""
        return cls(
            shift_id=str(raw["shift_id"]),
            start_ts=float(raw["start_ts"]),
            end_ts=float(raw["end_ts"]),
        )


@dataclass(frozen=True, slots=True)
class KettleIntakeEvent:
    """A kettle run arriving at the intake (收釜) gate with device and arrival timestamps."""

    run_id: str
    kettle_id: str
    shard_id: str
    device_ts: float
    arrival_seq: int
    arrival_ts: float
    brix_pct: float | None = None
    target_paste_brix: float | None = None

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ShiftHandoffError("run_id must be non-empty")
        if not math.isfinite(self.device_ts):
            raise ShiftHandoffError(f"device_ts must be finite for {self.run_id!r}")
        if not math.isfinite(self.arrival_ts):
            raise ShiftHandoffError(f"arrival_ts must be finite for {self.run_id!r}")
        if isinstance(self.arrival_seq, bool) or not isinstance(self.arrival_seq, int) or self.arrival_seq < 0:
            raise ShiftHandoffError(f"arrival_seq must be a non-negative int for {self.run_id!r}")

    def to_dict(self) -> dict[str, object]:
        """Serialize intake event to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "kettle_id": self.kettle_id,
            "shard_id": self.shard_id,
            "device_ts": self.device_ts,
            "arrival_seq": self.arrival_seq,
            "arrival_ts": self.arrival_ts,
            "brix_pct": self.brix_pct,
            "target_paste_brix": self.target_paste_brix,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> KettleIntakeEvent:
        """Construct an intake event from a raw mapping."""
        return cls(
            run_id=str(raw["run_id"]),
            kettle_id=str(raw.get("kettle_id", "")),
            shard_id=str(raw.get("shard_id", "line-A")),
            device_ts=float(raw["device_ts"]),
            arrival_seq=int(raw["arrival_seq"]),
            arrival_ts=float(raw["arrival_ts"]),
            brix_pct=_opt_float(raw.get("brix_pct")),
            target_paste_brix=_opt_float(raw.get("target_paste_brix")),
        )


def _opt_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass(frozen=True, slots=True)
class AttributionRecord:
    """Cross-shift attribution verdict for one kettle run; every run is booked on exactly one side."""

    run_id: str
    kettle_id: str
    shard_id: str
    device_ts: float
    arrival_seq: int
    arrival_ts: float
    brix_pct: float | None
    target_paste_brix: float | None
    shift_id: str
    status: AttributionStatus
    clock_conflict: bool
    evidence_ref: str | None
    revision: int
    note: str = ""

    @property
    def settled(self) -> bool:
        """Only confirmed or corrected (evidence-backed) attributions may back a settlement."""
        return self.status in (AttributionStatus.CONFIRMED, AttributionStatus.CORRECTED)

    def to_dict(self) -> dict[str, object]:
        """Serialize attribution record to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "kettle_id": self.kettle_id,
            "shard_id": self.shard_id,
            "device_ts": self.device_ts,
            "arrival_seq": self.arrival_seq,
            "arrival_ts": self.arrival_ts,
            "brix_pct": self.brix_pct,
            "target_paste_brix": self.target_paste_brix,
            "shift_id": self.shift_id,
            "status": self.status.value,
            "clock_conflict": self.clock_conflict,
            "evidence_ref": self.evidence_ref,
            "revision": self.revision,
            "note": self.note,
            "settled": self.settled,
        }


@dataclass(frozen=True, slots=True)
class ShiftAccount:
    """Per-shift handover ledger; brix aggregates use only physically valid, settled runs."""

    shift_id: str
    start_ts: float
    end_ts: float
    settled_run_ids: tuple[str, ...]
    pending_run_ids: tuple[str, ...]
    run_count: int
    brix_sum: float
    brix_count: int
    brix_mean: float
    settled: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize shift account to a JSON-compatible dictionary."""
        return {
            "shift_id": self.shift_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "settled_run_ids": list(self.settled_run_ids),
            "pending_run_ids": list(self.pending_run_ids),
            "run_count": self.run_count,
            "brix_sum": self.brix_sum,
            "brix_count": self.brix_count,
            "brix_mean": self.brix_mean,
            "settled": self.settled,
        }


@dataclass(frozen=True, slots=True)
class AttributionReport:
    """Full result of an intake-gate cross-shift attribution pass."""

    attributions: tuple[AttributionRecord, ...]
    accounts: tuple[ShiftAccount, ...]
    out_of_range_run_ids: tuple[str, ...]
    conflict_run_ids: tuple[str, ...]
    pending_run_ids: tuple[str, ...]
    policy: ConflictPolicy

    def by_run_id(self) -> dict[str, AttributionRecord]:
        """Index attribution records by kettle run identifier."""
        return {item.run_id: item for item in self.attributions}

    def to_dict(self) -> dict[str, object]:
        """Serialize the full attribution report."""
        return {
            "policy": self.policy.value,
            "attributions": [item.to_dict() for item in self.attributions],
            "accounts": [item.to_dict() for item in self.accounts],
            "out_of_range_run_ids": list(self.out_of_range_run_ids),
            "conflict_run_ids": list(self.conflict_run_ids),
            "pending_run_ids": list(self.pending_run_ids),
        }


@dataclass(frozen=True, slots=True)
class CorrectionRequest:
    """Evidence-backed request to re-attribute one kettle run to a target shift."""

    run_id: str
    target_shift_id: str
    evidence_ref: str
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ShiftHandoffError("correction run_id must be non-empty")
        if not self.target_shift_id.strip():
            raise ShiftHandoffError("correction target_shift_id must be non-empty")
        if not self.evidence_ref.strip():
            raise ShiftHandoffError(
                f"correction for {self.run_id!r} requires evidence_ref; unproven results cannot settle a shift"
            )


@dataclass(frozen=True, slots=True)
class CorrectionReceipt:
    """Idempotent receipt for an attribution correction applied exactly once."""

    correction_id: str
    run_id: str
    from_shift_id: str
    to_shift_id: str
    evidence_ref: str
    reason: str
    revision: int
    deduplicated: bool
    affected_shift_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize correction receipt."""
        return {
            "correction_id": self.correction_id,
            "run_id": self.run_id,
            "from_shift_id": self.from_shift_id,
            "to_shift_id": self.to_shift_id,
            "evidence_ref": self.evidence_ref,
            "reason": self.reason,
            "revision": self.revision,
            "deduplicated": self.deduplicated,
            "affected_shift_ids": list(self.affected_shift_ids),
        }


@dataclass(frozen=True, slots=True)
class SettlementResult:
    """Result of closing a shift: allowed only when no pending-review attribution remains."""

    shift_id: str
    allowed: bool
    account: ShiftAccount
    blocking_pending_run_ids: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize settlement result."""
        payload = {
            "shift_id": self.shift_id,
            "allowed": self.allowed,
            "account": self.account.to_dict(),
            "reason": self.reason,
        }
        if self.blocking_pending_run_ids:
            payload["blocking_pending_run_ids"] = list(self.blocking_pending_run_ids)
        return payload
