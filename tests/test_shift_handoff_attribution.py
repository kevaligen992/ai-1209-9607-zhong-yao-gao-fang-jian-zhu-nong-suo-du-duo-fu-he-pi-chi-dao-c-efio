"""Unit tests for cross-shift kettle attribution, adjudication, corrections, and settlement."""

from __future__ import annotations

import unittest

from decoction_kettle_merge.shift_handoff_attribution import (
    AttributionStatus,
    ConflictPolicy,
    CorrectionRequest,
    KettleIntakeEvent,
    ShiftHandoffError,
    ShiftHandoffLedger,
    ShiftHandoffService,
    ShiftWindow,
    run_shift_handoff_bench,
)


def _ev(
    run_id: str,
    device_ts: float,
    arrival_seq: int,
    arrival_ts: float | None = None,
    kettle_id: str = "K-01",
    brix: float | None = 40.0,
) -> KettleIntakeEvent:
    return KettleIntakeEvent(
        run_id=run_id,
        kettle_id=kettle_id,
        shard_id="line-A",
        device_ts=device_ts,
        arrival_seq=arrival_seq,
        arrival_ts=device_ts + 5.0 if arrival_ts is None else arrival_ts,
        brix_pct=brix,
        target_paste_brix=60.0,
    )


def _shifts() -> list[ShiftWindow]:
    return [
        ShiftWindow("shift-A", 0.0, 1000.0),
        ShiftWindow("shift-B", 1000.0, 2000.0),
        ShiftWindow("shift-C", 2000.0, 3000.0),
    ]


class TestShiftWindowAndEventValidation(unittest.TestCase):
    """Contract validation tests."""

    def test_shift_window_half_open_interval(self) -> None:
        win = ShiftWindow("A", 0.0, 100.0)
        self.assertTrue(win.contains(0.0))
        self.assertTrue(win.contains(99.9))
        self.assertFalse(win.contains(100.0))

    def test_invalid_shift_window_rejected(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            ShiftWindow("", 0.0, 100.0)
        with self.assertRaises(ShiftHandoffError):
            ShiftWindow("A", 100.0, 100.0)
        with self.assertRaises(ShiftHandoffError):
            ShiftWindow("A", float("nan"), 100.0)

    def test_overlapping_shifts_rejected(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            ShiftHandoffService([ShiftWindow("A", 0.0, 100.0), ShiftWindow("B", 90.0, 200.0)])

    def test_event_validation(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            _ev("  ", 10.0, 0)
        with self.assertRaises(ShiftHandoffError):
            KettleIntakeEvent("r1", "K-01", "line-A", float("inf"), 0, 1.0)
        with self.assertRaises(ShiftHandoffError):
            KettleIntakeEvent("r1", "K-01", "line-A", 1.0, -1, 1.0)
        with self.assertRaises(ShiftHandoffError):
            KettleIntakeEvent("r1", "K-01", "line-A", 1.0, True, 1.0)  # type: ignore[arg-type]

    def test_roundtrip_dict_serialization(self) -> None:
        event = _ev("r1", 10.0, 0)
        self.assertEqual(KettleIntakeEvent.from_dict(event.to_dict()), event)
        win = ShiftWindow("A", 0.0, 100.0)
        self.assertEqual(ShiftWindow.from_dict(win.to_dict()), win)


class TestAttributionAndAdjudication(unittest.TestCase):
    """Core attribution and clock-skew adjudication tests."""

    def test_each_run_booked_exactly_one_side_and_counts_match(self) -> None:
        service = ShiftHandoffService(_shifts())
        events = [
            _ev("r1", 990.0, 0),
            _ev("r2", 1010.0, 1, kettle_id="K-02"),
            _ev("r3", 2500.0, 2, kettle_id="K-03"),
        ]
        report = service.attribute_events(events)
        by_id = report.by_run_id()
        self.assertEqual(by_id["r1"].shift_id, "shift-A")
        self.assertEqual(by_id["r2"].shift_id, "shift-B")
        self.assertEqual(by_id["r3"].shift_id, "shift-C")
        # Every run appears on exactly one shift.
        all_booked = [rid for acc in report.accounts for rid in acc.settled_run_ids]
        self.assertEqual(sorted(all_booked), ["r1", "r2", "r3"])
        self.assertEqual(sum(acc.run_count for acc in report.accounts), 3)
        self.assertTrue(all(rec.status is AttributionStatus.CONFIRMED for rec in report.attributions))

    def test_out_of_range_record_never_booked_or_used_as_fill(self) -> None:
        service = ShiftHandoffService(_shifts())
        report = service.attribute_events([_ev("in-1", 500.0, 0), _ev("oor", 3500.0, 1)])
        self.assertEqual(report.out_of_range_run_ids, ("oor",))
        booked = [rid for acc in report.accounts for rid in acc.settled_run_ids]
        self.assertEqual(booked, ["in-1"])
        self.assertIsNone(service.get_record("oor"))
        # The out-of-range run must not be recoverable as a headcount fill.
        self.assertEqual(sum(acc.run_count for acc in report.accounts), 1)

    def test_clock_conflict_hold_pending_blocks_settlement(self) -> None:
        service = ShiftHandoffService(_shifts(), conflict_policy=ConflictPolicy.HOLD_PENDING)
        events = [
            # Arrival order: r1 then r2. Skewed clock stamps r2 earlier; they straddle the boundary.
            _ev("r1", 990.0, 0, arrival_ts=995.0),
            _ev("r2", 980.0, 1, arrival_ts=1005.0),
        ]
        report = service.attribute_events(events)
        self.assertEqual(set(report.conflict_run_ids), {"r1", "r2"})
        for rec in report.attributions:
            self.assertIs(rec.status, AttributionStatus.PENDING_REVIEW)
            self.assertFalse(rec.settled)
        blocked = service.settle_shift("shift-A")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.blocking_pending_run_ids, ("r1", "r2"))

    def test_arrival_order_policy_is_provisional_and_unsettleable(self) -> None:
        service = ShiftHandoffService(_shifts(), conflict_policy=ConflictPolicy.ARRIVAL_ORDER)
        events = [
            _ev("r1", 990.0, 0, arrival_ts=995.0),
            _ev("r2", 980.0, 1, arrival_ts=1005.0),
        ]
        report = service.attribute_events(events)
        r2 = report.by_run_id()["r2"]
        # Provisional arrival-order assignment moves r2 to shift-B, but stays pending review.
        self.assertEqual(r2.shift_id, "shift-B")
        self.assertIs(r2.status, AttributionStatus.PENDING_REVIEW)
        self.assertFalse(service.settle_shift("shift-B").allowed)

    def test_same_shift_reordering_is_not_a_conflict(self) -> None:
        service = ShiftHandoffService(_shifts())
        events = [
            _ev("r1", 200.0, 0, arrival_ts=205.0),
            _ev("r2", 150.0, 1, arrival_ts=210.0),
        ]
        report = service.attribute_events(events)
        self.assertEqual(report.conflict_run_ids, ())
        self.assertTrue(all(rec.status is AttributionStatus.CONFIRMED for rec in report.attributions))

    def test_distinct_kettle_ordering_never_conflicts(self) -> None:
        service = ShiftHandoffService(_shifts())
        events = [
            _ev("r1", 990.0, 0, arrival_ts=995.0, kettle_id="K-01"),
            _ev("r2", 980.0, 1, arrival_ts=1005.0, kettle_id="K-02"),
        ]
        report = service.attribute_events(events)
        self.assertEqual(report.conflict_run_ids, ())

    def test_duplicate_run_ids_rejected(self) -> None:
        service = ShiftHandoffService(_shifts())
        with self.assertRaises(ShiftHandoffError):
            service.attribute_events([_ev("dup", 100.0, 0), _ev("dup", 200.0, 1)])

    def test_non_physical_brix_excluded_from_calibration_aggregate(self) -> None:
        service = ShiftHandoffService(_shifts())
        events = [
            _ev("r1", 100.0, 0, brix=40.0),
            _ev("r2", 110.0, 1, brix=None),
            _ev("r3", 120.0, 2, brix=-999.0),
            _ev("r4", 130.0, 3, brix=50.0),
        ]
        report = service.attribute_events(events)
        account = next(acc for acc in report.accounts if acc.shift_id == "shift-A")
        self.assertEqual(account.brix_count, 2)
        self.assertAlmostEqual(account.brix_mean, 45.0)
        self.assertEqual(account.run_count, 4)


class TestCorrectionScopeAndSettlement(unittest.TestCase):
    """Evidence-backed corrections must only affect the involved shifts."""

    def setUp(self) -> None:
        self.service = ShiftHandoffService(_shifts(), conflict_policy=ConflictPolicy.HOLD_PENDING)
        self.events = [
            _ev("r1", 990.0, 0, arrival_ts=995.0),
            _ev("r2", 980.0, 1, arrival_ts=1005.0),
            _ev("r3", 1500.0, 2, kettle_id="K-02"),
            _ev("r4", 2500.0, 3, kettle_id="K-03"),
        ]
        self.report = self.service.attribute_events(self.events)

    def test_correction_requires_evidence(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            CorrectionRequest(run_id="r2", target_shift_id="shift-B", evidence_ref="  ")

    def test_correction_moves_run_and_unblocks_only_affected_shifts(self) -> None:
        before_a = self.service.settle_shift("shift-A")
        before_b = self.service.settle_shift("shift-B")
        self.assertFalse(before_a.allowed)
        self.assertTrue(before_b.allowed)  # r3 is confirmed; shift-B itself has no pending

        # Evidence confirms r1 stayed in shift-A and r2 physically arrived in shift-B.
        corrected_1 = self.service.apply_correction(
            CorrectionRequest("r1", "shift-A", evidence_ref="log-41", reason="paper log")
        )
        corrected = self.service.apply_correction(
            CorrectionRequest("r2", "shift-B", evidence_ref="log-42", reason="paper log")
        )
        self.assertIs(corrected.status, AttributionStatus.CORRECTED)
        self.assertEqual(corrected.shift_id, "shift-B")
        self.assertEqual(corrected.revision, 1)
        self.assertEqual(corrected_1.shift_id, "shift-A")

        report = self.service.build_report()
        accounts = {acc.shift_id: acc for acc in report.accounts}
        self.assertNotIn("r2", accounts["shift-A"].settled_run_ids)
        self.assertIn("r2", accounts["shift-B"].settled_run_ids)
        # Unrelated shift-C keeps its original run and calibration untouched.
        self.assertEqual(accounts["shift-C"].settled_run_ids, ("r4",))
        self.assertTrue(self.service.settle_shift("shift-A").allowed)
        self.assertTrue(self.service.settle_shift("shift-B").allowed)

    def test_correction_unknown_run_or_shift_rejected(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            self.service.apply_correction(
                CorrectionRequest("ghost", "shift-B", evidence_ref="log-1")
            )
        with self.assertRaises(ShiftHandoffError):
            self.service.apply_correction(
                CorrectionRequest("r2", "shift-Z", evidence_ref="log-1")
            )

    def test_settle_unknown_shift_rejected(self) -> None:
        with self.assertRaises(ShiftHandoffError):
            self.service.settle_shift("shift-Z")


class TestShiftHandoffLedgerIdempotency(unittest.TestCase):
    """SQLite persistence: exactly-once corrections surviving replay."""

    def setUp(self) -> None:
        self.ledger = ShiftHandoffLedger(":memory:")
        self.service = ShiftHandoffService(_shifts(), conflict_policy=ConflictPolicy.HOLD_PENDING)
        self.report = self.service.attribute_events(
            [
                _ev("r1", 990.0, 0, arrival_ts=995.0),
                _ev("r2", 980.0, 1, arrival_ts=1005.0),
                _ev("r3", 1500.0, 2, kettle_id="K-02"),
            ]
        )
        self.ledger.upsert_attributions(self.report.attributions)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_journal_persistence_and_replay(self) -> None:
        journal = self.ledger.list_journal()
        self.assertEqual({row.run_id for row in journal}, {"r1", "r2", "r3"})
        replay = ShiftHandoffService(_shifts())
        for record in journal:
            replay.load_record(record)
        self.assertEqual(replay.get_record("r1"), self.service.get_record("r1"))

    def test_correction_applies_exactly_once_on_retry(self) -> None:
        req = CorrectionRequest("r2", "shift-B", evidence_ref="log-77", reason="manual log")
        current = self.service.get_record("r2")
        corrected = self.service.apply_correction(req)
        receipt1 = self.ledger.apply_correction(req, current, corrected, correction_id="cid-1")
        receipt2 = self.ledger.apply_correction(req, current, corrected, correction_id="cid-1")
        self.assertFalse(receipt1.deduplicated)
        self.assertTrue(receipt2.deduplicated)
        # The retried receipt is otherwise identical to the original first-accepted receipt.
        self.assertEqual(
            {k: v for k, v in receipt1.to_dict().items() if k != "deduplicated"},
            {k: v for k, v in receipt2.to_dict().items() if k != "deduplicated"},
        )
        # Journal row revision increments exactly once.
        self.assertEqual(self.ledger.get_record("r2").revision, 1)
        self.assertEqual(self.ledger.get_record("r2").shift_id, "shift-B")
        self.assertEqual(len(self.ledger.list_corrections()), 1)
        self.assertEqual(self.ledger.count_audit_events(), 1)

    def test_distinct_correction_ids_are_separate_attempts(self) -> None:
        req = CorrectionRequest("r2", "shift-B", evidence_ref="log-77")
        current = self.service.get_record("r2")
        corrected = self.service.apply_correction(req)
        r1 = self.ledger.apply_correction(req, current, corrected, correction_id="cid-a")
        # A second evidence packet is a genuinely new correction, not a retry.
        corrected_again = self.service.apply_correction(
            CorrectionRequest("r2", "shift-A", evidence_ref="log-78")
        )
        r2 = self.ledger.apply_correction(
            CorrectionRequest("r2", "shift-A", evidence_ref="log-78"),
            corrected,
            corrected_again,
            correction_id="cid-b",
        )
        self.assertFalse(r1.deduplicated)
        self.assertFalse(r2.deduplicated)
        self.assertEqual(r2.revision, 2)
        self.assertEqual(self.ledger.get_record("r2").shift_id, "shift-A")

    def test_state_replays_across_ledger_instances(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = str(Path(tmpdir) / "shift_handoff.db")
            persisted = ShiftHandoffLedger(file_path)
            persisted.upsert_attributions(self.report.attributions)
            req = CorrectionRequest("r2", "shift-B", evidence_ref="log-77")
            current = self.service.get_record("r2")
            corrected = self.service.apply_correction(req)
            persisted.apply_correction(req, current, corrected, correction_id="cid-persist")
            persisted.close()

            # Reopen with a brand-new connection: journal must restore corrected state.
            restored = ShiftHandoffLedger(file_path)
            replay_service = ShiftHandoffService(_shifts())
            for record in restored.list_journal():
                replay_service.load_record(record)
            replayed = replay_service.get_record("r2")
            self.assertEqual(replayed.shift_id, "shift-B")
            self.assertIs(replayed.status, AttributionStatus.CORRECTED)
            self.assertEqual(replayed.revision, 1)
            self.assertTrue(replay_service.settle_shift("shift-B").allowed)
            self.assertTrue(restored.get_correction("cid-persist").deduplicated)
            restored.close()


class TestShiftHandoffBenchmark(unittest.TestCase):
    """800-pot performance stays within the three-x production budget."""

    def test_bench_linear_and_bounded_memory(self) -> None:
        result = run_shift_handoff_bench(items=800)
        payload = result.to_dict()
        self.assertEqual(payload["items"], 800)
        self.assertGreater(payload["throughput_items_per_s"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)
        self.assertTrue(payload["within_three_x_budget"])

    def test_bench_800_runs_complete_and_book_all_in_range(self) -> None:
        from decoction_kettle_merge.shift_handoff_attribution.bench import generate_shift_events

        shifts, events = generate_shift_events(800)
        service = ShiftHandoffService(shifts)
        report = service.attribute_events(events)
        booked = sum(acc.run_count + len(acc.pending_run_ids) for acc in report.accounts)
        self.assertEqual(booked + len(report.out_of_range_run_ids), 800)
        # No run is double-booked across shifts.
        all_ids = [rid for acc in report.accounts for rid in (*acc.settled_run_ids, *acc.pending_run_ids)]
        self.assertEqual(len(all_ids), len(set(all_ids)))


if __name__ == "__main__":
    unittest.main()
