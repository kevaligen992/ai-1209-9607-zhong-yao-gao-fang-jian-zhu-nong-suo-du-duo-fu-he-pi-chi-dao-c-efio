"""Cross-shift kettle attribution domain service: clock-skew adjudication and handover accounts."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import (
    AttributionRecord,
    AttributionReport,
    AttributionStatus,
    ConflictPolicy,
    CorrectionRequest,
    KettleIntakeEvent,
    SettlementResult,
    ShiftAccount,
    ShiftHandoffError,
    ShiftWindow,
)

BRIX_PHYSICAL_MIN = 0.0
BRIX_PHYSICAL_MAX = 95.0


class ShiftHandoffService:
    """Rules device-clock vs arrival-order attribution across shift handover boundaries.

    Invariants enforced here:

    * Every in-range kettle run is booked on exactly one shift (never both, never dropped).
    * Out-of-range device timestamps are surfaced, never silently counted as a补齐 fill.
    * A clock/arrival order conflict with no evidence is either held pending review or
      provisionally attributed by arrival order; a provisional result can never settle a shift.
    * Corrections are evidence-backed and only recompute the two affected shift accounts.
    """

    def __init__(
        self,
        shifts: Sequence[ShiftWindow],
        conflict_policy: ConflictPolicy = ConflictPolicy.HOLD_PENDING,
    ) -> None:
        self.conflict_policy = self._validate_policy(conflict_policy)
        self.shifts: tuple[ShiftWindow, ...] = self._normalize_shifts(shifts)
        self._records: dict[str, AttributionRecord] = {}
        self._out_of_range: tuple[str, ...] = ()

    @staticmethod
    def _validate_policy(policy: ConflictPolicy) -> ConflictPolicy:
        if not isinstance(policy, ConflictPolicy):
            raise ShiftHandoffError(f"unknown conflict policy: {policy!r}")
        return policy

    @staticmethod
    def _normalize_shifts(shifts: Sequence[ShiftWindow]) -> tuple[ShiftWindow, ...]:
        if not shifts:
            raise ShiftHandoffError("at least one shift window is required")
        ordered = sorted(shifts, key=lambda item: (item.start_ts, item.end_ts, item.shift_id))
        for prev, nxt in zip(ordered, ordered[1:]):
            if nxt.start_ts < prev.end_ts:
                raise ShiftHandoffError(
                    f"shift windows overlap: {prev.shift_id!r} and {nxt.shift_id!r}"
                )
        return tuple(ordered)

    def reset(self) -> None:
        """Clear all in-memory attribution state."""
        self._records.clear()
        self._out_of_range = ()

    def locate_shift(self, ts: float) -> ShiftWindow | None:
        """Return the shift window containing ts, or None when the timestamp is out of range."""
        for window in self.shifts:
            if window.contains(ts):
                return window
        return None

    @staticmethod
    def _is_physical_brix(value: float | None) -> bool:
        return value is not None and math.isfinite(value) and BRIX_PHYSICAL_MIN <= value <= BRIX_PHYSICAL_MAX

    def attribute_events(self, events: Iterable[KettleIntakeEvent]) -> AttributionReport:
        """Run the full intake-gate attribution pass and refresh all shift accounts."""
        event_list = list(events)
        self._validate_events(event_list)
        conflict_ids = self._detect_clock_conflicts(event_list)
        out_of_range: list[str] = []

        for event in event_list:
            window = self.locate_shift(event.device_ts)
            if window is None:
                # Out-of-range records are retained for visibility but never booked on a shift,
                # and must never be used to plug a missing headcount (补齐).
                out_of_range.append(event.run_id)
                continue
            in_conflict = event.run_id in conflict_ids
            if not in_conflict:
                record = self._build_record(
                    event,
                    shift_id=window.shift_id,
                    status=AttributionStatus.CONFIRMED,
                    clock_conflict=False,
                    evidence_ref=None,
                    revision=0,
                    note="device timestamp inside shift window",
                )
            elif self.conflict_policy is ConflictPolicy.HOLD_PENDING:
                record = self._build_record(
                    event,
                    shift_id=window.shift_id,
                    status=AttributionStatus.PENDING_REVIEW,
                    clock_conflict=True,
                    evidence_ref=None,
                    revision=0,
                    note="clock/arrival order conflict without evidence; held pending review",
                )
            else:
                arrival_window = self.locate_shift(event.arrival_ts) or window
                record = self._build_record(
                    event,
                    shift_id=arrival_window.shift_id,
                    status=AttributionStatus.PENDING_REVIEW,
                    clock_conflict=True,
                    evidence_ref=None,
                    revision=0,
                    note=(
                        "provisional arrival-order attribution; unverified and excluded from settlement"
                    ),
                )
            self._records[event.run_id] = record

        self._out_of_range = tuple(sorted(out_of_range))
        return self.build_report(
            conflict_run_ids=frozenset(conflict_ids),
            out_of_range_run_ids=self._out_of_range,
        )

    def _validate_events(self, events: list[KettleIntakeEvent]) -> None:
        seen: set[str] = set()
        for event in events:
            if not isinstance(event, KettleIntakeEvent):
                raise ShiftHandoffError("all items must be KettleIntakeEvent instances")
            if event.run_id in seen:
                raise ShiftHandoffError(f"duplicate intake run_id: {event.run_id!r}")
            seen.add(event.run_id)

    def _detect_clock_conflicts(self, events: list[KettleIntakeEvent]) -> frozenset[str]:
        """Flag same-kettle neighbours whose arrival order and device-clock order disagree.

        A conflict only matters at a handover boundary: the physical arrival timestamps must
        straddle two shift windows, otherwise ordering cannot move a run between shifts.
        """
        by_kettle: dict[str, list[KettleIntakeEvent]] = {}
        for event in events:
            by_kettle.setdefault(event.kettle_id, []).append(event)

        conflicts: set[str] = set()
        for kettle_events in by_kettle.values():
            arrival_order = sorted(kettle_events, key=lambda item: (item.arrival_seq, item.arrival_ts, item.run_id))
            for earlier, later in zip(arrival_order, arrival_order[1:]):
                device_order_reversed = earlier.device_ts > later.device_ts
                if not device_order_reversed:
                    continue
                win_earlier = self.locate_shift(earlier.arrival_ts)
                win_later = self.locate_shift(later.arrival_ts)
                crosses_boundary = (
                    win_earlier is not None
                    and win_later is not None
                    and win_earlier.shift_id != win_later.shift_id
                )
                if crosses_boundary:
                    conflicts.add(earlier.run_id)
                    conflicts.add(later.run_id)
        return frozenset(conflicts)

    @staticmethod
    def _build_record(
        event: KettleIntakeEvent,
        shift_id: str,
        status: AttributionStatus,
        clock_conflict: bool,
        evidence_ref: str | None,
        revision: int,
        note: str,
    ) -> AttributionRecord:
        return AttributionRecord(
            run_id=event.run_id,
            kettle_id=event.kettle_id,
            shard_id=event.shard_id,
            device_ts=event.device_ts,
            arrival_seq=event.arrival_seq,
            arrival_ts=event.arrival_ts,
            brix_pct=event.brix_pct,
            target_paste_brix=event.target_paste_brix,
            shift_id=shift_id,
            status=status,
            clock_conflict=clock_conflict,
            evidence_ref=evidence_ref,
            revision=revision,
            note=note,
        )

    def apply_correction(self, request: CorrectionRequest) -> AttributionRecord:
        """Apply an evidence-backed re-attribution; only the affected run's record changes."""
        existing = self._records.get(request.run_id)
        if existing is None:
            raise ShiftHandoffError(f"cannot correct unknown run_id: {request.run_id!r}")
        target_window = next((item for item in self.shifts if item.shift_id == request.target_shift_id), None)
        if target_window is None:
            raise ShiftHandoffError(f"correction target shift not found: {request.target_shift_id!r}")
        if existing.shift_id == request.target_shift_id and existing.status is AttributionStatus.CORRECTED:
            return existing
        record = AttributionRecord(
            run_id=existing.run_id,
            kettle_id=existing.kettle_id,
            shard_id=existing.shard_id,
            device_ts=existing.device_ts,
            arrival_seq=existing.arrival_seq,
            arrival_ts=existing.arrival_ts,
            brix_pct=existing.brix_pct,
            target_paste_brix=existing.target_paste_brix,
            shift_id=request.target_shift_id,
            status=AttributionStatus.CORRECTED,
            clock_conflict=existing.clock_conflict,
            evidence_ref=request.evidence_ref,
            revision=existing.revision + 1,
            note=request.reason or "evidence-backed cross-shift correction",
        )
        self._records[request.run_id] = record
        return record

    def build_report(
        self,
        conflict_run_ids: frozenset[str] | None = None,
        out_of_range_run_ids: Sequence[str] | None = None,
    ) -> AttributionReport:
        """Assemble attribution records, per-shift accounts, and diagnostic id lists."""
        records = sorted(self._records.values(), key=lambda item: (item.arrival_seq, item.run_id))
        out_of_range_ids = (
            tuple(sorted(out_of_range_run_ids))
            if out_of_range_run_ids is not None
            else self._out_of_range
        )

        accounts = tuple(self._build_account(window, records) for window in self.shifts)
        conflict_ids = conflict_run_ids if conflict_run_ids is not None else frozenset(
            item.run_id for item in records if item.clock_conflict
        )
        pending_ids = tuple(sorted(item.run_id for item in records if item.status is AttributionStatus.PENDING_REVIEW))
        return AttributionReport(
            attributions=tuple(records),
            accounts=accounts,
            out_of_range_run_ids=out_of_range_ids,
            conflict_run_ids=tuple(sorted(conflict_ids)),
            pending_run_ids=pending_ids,
            policy=self.conflict_policy,
        )

    def _build_account(self, window: ShiftWindow, records: Sequence[AttributionRecord]) -> ShiftAccount:
        mine = [item for item in records if item.shift_id == window.shift_id]
        settled = [item for item in mine if item.settled]
        pending = [item for item in mine if item.status is AttributionStatus.PENDING_REVIEW]
        settled_ids = tuple(item.run_id for item in sorted(settled, key=lambda item: item.run_id))
        pending_ids = tuple(item.run_id for item in sorted(pending, key=lambda item: item.run_id))
        brix_values = [item.brix_pct for item in settled if self._is_physical_brix(item.brix_pct)]
        brix_sum = math.fsum(brix_values)
        brix_count = len(brix_values)
        brix_mean = (brix_sum / brix_count) if brix_count else 0.0
        return ShiftAccount(
            shift_id=window.shift_id,
            start_ts=window.start_ts,
            end_ts=window.end_ts,
            settled_run_ids=settled_ids,
            pending_run_ids=pending_ids,
            run_count=len(settled),
            brix_sum=brix_sum,
            brix_count=brix_count,
            brix_mean=brix_mean,
            settled=not pending,
        )

    def settle_shift(self, shift_id: str) -> SettlementResult:
        """Close a shift only when every attributed run is confirmed or corrected."""
        window = next((item for item in self.shifts if item.shift_id == shift_id), None)
        if window is None:
            raise ShiftHandoffError(f"unknown shift_id: {shift_id!r}")
        records = sorted(self._records.values(), key=lambda item: item.run_id)
        account = self._build_account(window, records)
        if account.pending_run_ids:
            return SettlementResult(
                shift_id=shift_id,
                allowed=False,
                account=account,
                blocking_pending_run_ids=account.pending_run_ids,
                reason="unverified provisional/pending attributions cannot back a shift settlement",
            )
        return SettlementResult(
            shift_id=shift_id,
            allowed=True,
            account=account,
            reason="all attributions confirmed or evidence-corrected",
        )

    def get_record(self, run_id: str) -> AttributionRecord | None:
        """Return the current attribution record for a run, if known."""
        return self._records.get(run_id)

    def load_record(self, record: AttributionRecord) -> None:
        """Rehydrate an attribution record from the persistent journal (replay support).

        Journal rows already carry the final corrected status/revision, so replaying them in
        arrival order restores the exact post-correction attribution state after a restart.
        """
        if not isinstance(record, AttributionRecord):
            raise ShiftHandoffError("load_record expects an AttributionRecord instance")
        self._records[record.run_id] = record
