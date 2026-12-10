"""SQLite WAL persistence for cross-shift attribution journals and idempotent corrections."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator, Sequence

from .contracts import (
    AttributionRecord,
    AttributionStatus,
    CorrectionReceipt,
    CorrectionRequest,
    ShiftHandoffError,
)


class ShiftHandoffLedger:
    """Stores attribution journals and evidence-backed corrections with exactly-once semantics.

    Retrying a correction (same ``correction_id``) returns the original receipt and never
    mutates the journal a second time. Replays across process restores reconstruct the same
    final state because every correction is applied in the order it was first accepted.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON"):
            self._conn.execute(f"PRAGMA {pragma}")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            "CREATE TABLE IF NOT EXISTS shift_attribution_journal ("
            "run_id TEXT PRIMARY KEY, kettle_id TEXT NOT NULL, shard_id TEXT NOT NULL,"
            "device_ts REAL NOT NULL, arrival_seq INTEGER NOT NULL, arrival_ts REAL NOT NULL,"
            "brix_pct REAL, target_paste_brix REAL,"
            "shift_id TEXT NOT NULL, status TEXT NOT NULL, clock_conflict INTEGER NOT NULL,"
            "evidence_ref TEXT, revision INTEGER NOT NULL, note TEXT NOT NULL,"
            "updated_at REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS shift_attribution_corrections ("
            "correction_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, from_shift_id TEXT NOT NULL,"
            "to_shift_id TEXT NOT NULL, evidence_ref TEXT NOT NULL, reason TEXT NOT NULL,"
            "revision INTEGER NOT NULL, affected_shift_ids_json TEXT NOT NULL,"
            "created_at REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS shift_handoff_audit ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,"
            "run_id TEXT NOT NULL, detail_json TEXT NOT NULL, created_at REAL NOT NULL);"
        )

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            yield cur
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        finally:
            cur.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode."""
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else ""

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AttributionRecord:
        return AttributionRecord(
            run_id=str(row["run_id"]),
            kettle_id=str(row["kettle_id"]),
            shard_id=str(row["shard_id"]),
            device_ts=float(row["device_ts"]),
            arrival_seq=int(row["arrival_seq"]),
            arrival_ts=float(row["arrival_ts"]),
            brix_pct=None if row["brix_pct"] is None else float(row["brix_pct"]),
            target_paste_brix=None if row["target_paste_brix"] is None else float(row["target_paste_brix"]),
            shift_id=str(row["shift_id"]),
            status=AttributionStatus(str(row["status"])),
            clock_conflict=bool(row["clock_conflict"]),
            evidence_ref=None if row["evidence_ref"] is None else str(row["evidence_ref"]),
            revision=int(row["revision"]),
            note=str(row["note"]),
        )

    def upsert_attributions(self, records: Sequence[AttributionRecord]) -> int:
        """Persist the current attribution journal inside one immediate transaction."""
        now = time.time()
        with self._immediate_tx() as cur:
            for rec in records:
                cur.execute(
                    "INSERT INTO shift_attribution_journal ("
                    "run_id, kettle_id, shard_id, device_ts, arrival_seq, arrival_ts,"
                    "brix_pct, target_paste_brix, shift_id, status, clock_conflict,"
                    "evidence_ref, revision, note, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(run_id) DO UPDATE SET "
                    "shift_id = excluded.shift_id, status = excluded.status, "
                    "clock_conflict = excluded.clock_conflict, evidence_ref = excluded.evidence_ref, "
                    "revision = excluded.revision, note = excluded.note, updated_at = excluded.updated_at",
                    (
                        rec.run_id,
                        rec.kettle_id,
                        rec.shard_id,
                        rec.device_ts,
                        rec.arrival_seq,
                        rec.arrival_ts,
                        rec.brix_pct,
                        rec.target_paste_brix,
                        rec.shift_id,
                        rec.status.value,
                        1 if rec.clock_conflict else 0,
                        rec.evidence_ref,
                        rec.revision,
                        rec.note,
                        now,
                    ),
                )
            return len(records)

    def list_journal(self) -> tuple[AttributionRecord, ...]:
        """Return all journaled attribution records ordered by arrival sequence."""
        rows = self._conn.execute(
            "SELECT * FROM shift_attribution_journal ORDER BY arrival_seq ASC, run_id ASC"
        ).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def get_record(self, run_id: str) -> AttributionRecord | None:
        """Fetch one journaled attribution record by run id."""
        row = self._conn.execute(
            "SELECT * FROM shift_attribution_journal WHERE run_id = ?", (run_id,)
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def apply_correction(
        self,
        request: CorrectionRequest,
        current: AttributionRecord,
        corrected: AttributionRecord,
        correction_id: str | None = None,
    ) -> CorrectionReceipt:
        """Persist an evidence-backed correction idempotently; retries never double-apply."""
        cid = (correction_id or f"corr::{request.run_id}::{request.evidence_ref}").strip()
        if not cid:
            raise ShiftHandoffError("correction_id must be non-empty")
        now = time.time()
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM shift_attribution_corrections WHERE correction_id = ?", (cid,)
            ).fetchone()
            if existing is not None:
                return CorrectionReceipt(
                    correction_id=cid,
                    run_id=str(existing["run_id"]),
                    from_shift_id=str(existing["from_shift_id"]),
                    to_shift_id=str(existing["to_shift_id"]),
                    evidence_ref=str(existing["evidence_ref"]),
                    reason=str(existing["reason"]),
                    revision=int(existing["revision"]),
                    deduplicated=True,
                    affected_shift_ids=tuple(json.loads(existing["affected_shift_ids_json"])),
                )

            row = cur.execute(
                "SELECT * FROM shift_attribution_journal WHERE run_id = ?", (request.run_id,)
            ).fetchone()
            if row is None:
                raise ShiftHandoffError(f"run_id not present in attribution journal: {request.run_id!r}")
            from_shift = str(row["shift_id"])
            affected = sorted({from_shift, request.target_shift_id})
            cur.execute(
                "UPDATE shift_attribution_journal SET shift_id = ?, status = ?, clock_conflict = ?, "
                "evidence_ref = ?, revision = ?, note = ?, updated_at = ? WHERE run_id = ?",
                (
                    corrected.shift_id,
                    corrected.status.value,
                    1 if corrected.clock_conflict else 0,
                    corrected.evidence_ref,
                    corrected.revision,
                    corrected.note,
                    now,
                    request.run_id,
                ),
            )
            cur.execute(
                "INSERT INTO shift_attribution_corrections ("
                "correction_id, run_id, from_shift_id, to_shift_id, evidence_ref, reason,"
                "revision, affected_shift_ids_json, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    request.run_id,
                    from_shift,
                    request.target_shift_id,
                    request.evidence_ref,
                    request.reason,
                    corrected.revision,
                    json.dumps(affected),
                    now,
                ),
            )
            cur.execute(
                "INSERT INTO shift_handoff_audit (event_type, run_id, detail_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    "shift_attribution_correction",
                    request.run_id,
                    json.dumps(
                        {
                            "from_shift_id": from_shift,
                            "to_shift_id": request.target_shift_id,
                            "evidence_ref": request.evidence_ref,
                            "affected_shift_ids": affected,
                        }
                    ),
                    now,
                ),
            )
            return CorrectionReceipt(
                correction_id=cid,
                run_id=request.run_id,
                from_shift_id=from_shift,
                to_shift_id=request.target_shift_id,
                evidence_ref=request.evidence_ref,
                reason=request.reason,
                revision=corrected.revision,
                deduplicated=False,
                affected_shift_ids=tuple(affected),
            )

    def get_correction(self, correction_id: str) -> CorrectionReceipt | None:
        """Fetch a previously accepted correction receipt by its idempotency key."""
        row = self._conn.execute(
            "SELECT * FROM shift_attribution_corrections WHERE correction_id = ?",
            (correction_id,),
        ).fetchone()
        if row is None:
            return None
        return CorrectionReceipt(
            correction_id=str(row["correction_id"]),
            run_id=str(row["run_id"]),
            from_shift_id=str(row["from_shift_id"]),
            to_shift_id=str(row["to_shift_id"]),
            evidence_ref=str(row["evidence_ref"]),
            reason=str(row["reason"]),
            revision=int(row["revision"]),
            deduplicated=True,
            affected_shift_ids=tuple(json.loads(row["affected_shift_ids_json"])),
        )

    def list_corrections(self) -> tuple[CorrectionReceipt, ...]:
        """Return all accepted correction receipts in first-accepted order."""
        rows = self._conn.execute(
            "SELECT * FROM shift_attribution_corrections ORDER BY created_at ASC, correction_id ASC"
        ).fetchall()
        return tuple(
            CorrectionReceipt(
                correction_id=str(row["correction_id"]),
                run_id=str(row["run_id"]),
                from_shift_id=str(row["from_shift_id"]),
                to_shift_id=str(row["to_shift_id"]),
                evidence_ref=str(row["evidence_ref"]),
                reason=str(row["reason"]),
                revision=int(row["revision"]),
                deduplicated=False,
                affected_shift_ids=tuple(json.loads(row["affected_shift_ids_json"])),
            )
            for row in rows
        )

    def count_audit_events(self) -> int:
        """Return the number of shift-handoff audit events recorded."""
        row = self._conn.execute("SELECT COUNT(*) FROM shift_handoff_audit").fetchone()
        return int(row[0]) if row else 0
