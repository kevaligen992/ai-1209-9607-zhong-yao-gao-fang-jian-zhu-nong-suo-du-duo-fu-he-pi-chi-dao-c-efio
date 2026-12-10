"""SQLite WAL persistence for recipe versions, optimistic locks, and late retractions."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator, Sequence

from .contracts import (
    CommitReceipt,
    CommittedRunRecord,
    OptimisticLockError,
    RecipeNotFoundError,
    RecipeSnapshot,
    RetractionResult,
)


class ApothecaryWalLedger:
    """Transactional SQLite WAL ledger managing recipe snapshots and committed kettle runs."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON"):
            self._conn.execute(f"PRAGMA {pragma}")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            "CREATE TABLE IF NOT EXISTS recipe_versions ("
            "recipe_version TEXT PRIMARY KEY, brix_scales_json TEXT NOT NULL,"
            "weights_json TEXT NOT NULL, bias REAL NOT NULL,"
            "base_weights_json TEXT NOT NULL, base_bias REAL NOT NULL,"
            "step_index INTEGER NOT NULL, lock_rev INTEGER NOT NULL,"
            "state_epoch INTEGER NOT NULL, is_active INTEGER NOT NULL, updated_at REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS batch_commits ("
            "idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL,"
            "recipe_version TEXT NOT NULL, state_epoch INTEGER NOT NULL,"
            "lock_rev INTEGER NOT NULL, committed_run_count INTEGER NOT NULL,"
            "receipt_json TEXT NOT NULL, created_at REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS committed_kettle_runs ("
            "run_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, kettle_id TEXT NOT NULL,"
            "shard_id TEXT NOT NULL, recipe_version TEXT NOT NULL,"
            "state_epoch INTEGER NOT NULL, payload_json TEXT NOT NULL,"
            "retracted INTEGER NOT NULL DEFAULT 0);"
            "CREATE TABLE IF NOT EXISTS audit_events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,"
            "recipe_version TEXT NOT NULL, state_epoch INTEGER NOT NULL,"
            "detail_json TEXT NOT NULL, created_at REAL NOT NULL);"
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
        """Return active SQLite journal mode (wal for file DB, memory for :memory:)."""
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else ""

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> RecipeSnapshot:
        scales = tuple(float(x) for x in json.loads(row["brix_scales_json"]))
        weights = tuple(float(x) for x in json.loads(row["weights_json"]))
        base_w = tuple(float(x) for x in json.loads(row["base_weights_json"]))
        return RecipeSnapshot(
            recipe_version=str(row["recipe_version"]),
            brix_scales=(scales[0], scales[1], scales[2], scales[3]),
            weights=(weights[0], weights[1], weights[2], weights[3]),
            bias=float(row["bias"]),
            step_index=int(row["step_index"]),
            lock_rev=int(row["lock_rev"]),
            state_epoch=int(row["state_epoch"]),
            updated_at=float(row["updated_at"]),
            base_weights=(base_w[0], base_w[1], base_w[2], base_w[3]),
            base_bias=float(row["base_bias"]),
        )

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> CommittedRunRecord:
        return CommittedRunRecord(
            run_id=str(row["run_id"]),
            batch_id=str(row["batch_id"]),
            kettle_id=str(row["kettle_id"]),
            shard_id=str(row["shard_id"]),
            recipe_version=str(row["recipe_version"]),
            state_epoch=int(row["state_epoch"]),
            payload_json=str(row["payload_json"]),
            retracted=bool(row["retracted"]),
        )

    @staticmethod
    def _log_audit(cur: sqlite3.Cursor, event_type: str, version: str, epoch: int, detail: dict, now: float) -> None:
        cur.execute(
            "INSERT INTO audit_events (event_type, recipe_version, state_epoch, detail_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_type, version, epoch, json.dumps(detail), now),
        )

    def seed_recipe(
        self,
        recipe_version: str,
        brix_scales: tuple[float, float, float, float],
        weights: tuple[float, float, float, float],
        bias: float = 0.0,
        make_active: bool = True,
    ) -> RecipeSnapshot:
        """Insert or reset a calibration recipe version inside an immediate transaction."""
        now = time.time()
        with self._immediate_tx() as cur:
            if make_active:
                cur.execute("UPDATE recipe_versions SET is_active = 0")
            cur.execute(
                "INSERT INTO recipe_versions ("
                "recipe_version, brix_scales_json, weights_json, bias, base_weights_json, base_bias,"
                "step_index, lock_rev, state_epoch, is_active, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, 0, 1, 1, ?, ?) "
                "ON CONFLICT(recipe_version) DO UPDATE SET "
                "brix_scales_json = excluded.brix_scales_json, weights_json = excluded.weights_json,"
                "bias = excluded.bias, base_weights_json = excluded.base_weights_json,"
                "base_bias = excluded.base_bias, is_active = excluded.is_active, updated_at = excluded.updated_at",
                (
                    recipe_version,
                    json.dumps(list(brix_scales)),
                    json.dumps(list(weights)),
                    float(bias),
                    json.dumps(list(weights)),
                    float(bias),
                    1 if make_active else 0,
                    now,
                ),
            )
            row = cur.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (recipe_version,)).fetchone()
            return self._row_to_snapshot(row)

    def get_active_snapshot(self) -> RecipeSnapshot:
        """Fetch currently active recipe snapshot."""
        row = self._conn.execute("SELECT * FROM recipe_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise RecipeNotFoundError("no active recipe version found")
        return self._row_to_snapshot(row)

    def get_recipe_snapshot(self, recipe_version: str) -> RecipeSnapshot:
        """Fetch recipe snapshot by explicit version identifier."""
        row = self._conn.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (recipe_version,)).fetchone()
        if row is None:
            raise RecipeNotFoundError(f"recipe version not found: {recipe_version}")
        return self._row_to_snapshot(row)

    def commit_batch(
        self,
        batch_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        recipe_version: str,
        new_weights: tuple[float, float, float, float],
        new_bias: float,
        new_step_index: int,
        run_entries: Sequence[dict[str, object]],
    ) -> CommitReceipt:
        """Commit updated model weights and kettle runs atomically with optimistic locking."""
        now = time.time()
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT receipt_json, committed_run_count FROM batch_commits WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                payload = json.loads(existing["receipt_json"])
                sr = payload["snapshot"]
                snap = RecipeSnapshot(
                    recipe_version=str(sr["recipe_version"]),
                    brix_scales=tuple(float(x) for x in sr["brix_scales"]),  # type: ignore[arg-type]
                    weights=tuple(float(x) for x in sr["weights"]),  # type: ignore[arg-type]
                    bias=float(sr["bias"]),
                    step_index=int(sr["step_index"]),
                    lock_rev=int(sr["lock_rev"]),
                    state_epoch=int(sr["state_epoch"]),
                    updated_at=float(sr["updated_at"]),
                    base_weights=tuple(float(x) for x in sr["base_weights"]),  # type: ignore[arg-type]
                    base_bias=float(sr["base_bias"]),
                )
                return CommitReceipt(
                    batch_id=str(payload["batch_id"]),
                    idempotency_key=idempotency_key,
                    deduplicated=True,
                    snapshot=snap,
                    committed_run_count=int(existing["committed_run_count"]),
                )

            active_row = cur.execute("SELECT * FROM recipe_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise RecipeNotFoundError("no active recipe version for commit")
            if str(active_row["recipe_version"]) != recipe_version:
                raise OptimisticLockError(f"active recipe is {active_row['recipe_version']!r}, cannot commit {recipe_version!r}")
            current_rev = int(active_row["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockError(f"stale lock_rev: expected {expected_lock_rev}, actual {current_rev}")

            next_rev = current_rev + 1
            epoch = int(active_row["state_epoch"])
            cur.execute(
                "UPDATE recipe_versions SET weights_json = ?, bias = ?, step_index = ?, lock_rev = ?, updated_at = ? "
                "WHERE recipe_version = ?",
                (json.dumps([float(w) for w in new_weights]), float(new_bias), int(new_step_index), next_rev, now, recipe_version),
            )
            for entry in run_entries:
                cur.execute(
                    "INSERT INTO committed_kettle_runs "
                    "(run_id, batch_id, kettle_id, shard_id, recipe_version, state_epoch, payload_json, retracted) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0) ON CONFLICT(run_id) DO UPDATE SET "
                    "payload_json = excluded.payload_json, state_epoch = excluded.state_epoch, retracted = 0",
                    (
                        str(entry["run_id"]),
                        batch_id,
                        str(entry.get("kettle_id", "")),
                        str(entry.get("shard_id", "line-A")),
                        recipe_version,
                        epoch,
                        json.dumps(entry, sort_keys=True),
                    ),
                )
            updated_row = cur.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (recipe_version,)).fetchone()
            snap = self._row_to_snapshot(updated_row)
            receipt = CommitReceipt(
                batch_id=batch_id,
                idempotency_key=idempotency_key,
                deduplicated=False,
                snapshot=snap,
                committed_run_count=len(run_entries),
            )
            cur.execute(
                "INSERT INTO batch_commits (idempotency_key, batch_id, recipe_version, state_epoch, lock_rev, "
                "committed_run_count, receipt_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (idempotency_key, batch_id, recipe_version, epoch, next_rev, len(run_entries), json.dumps(receipt.to_dict()), now),
            )
            self._log_audit(cur, "batch_commit", recipe_version, epoch, {"batch_id": batch_id, "runs": len(run_entries), "lock_rev": next_rev}, now)
            return receipt

    def retract_kettle_runs(
        self,
        run_ids: Sequence[str],
        expected_lock_rev: int,
        reason: str = "late_assay_retraction",
    ) -> RetractionResult:
        """Retract late kettle runs, bump state_epoch, and reset active model weights to baseline."""
        now = time.time()
        clean_ids = sorted({str(rid).strip() for rid in run_ids if str(rid).strip()})
        with self._immediate_tx() as cur:
            active_row = cur.execute("SELECT * FROM recipe_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise RecipeNotFoundError("no active recipe version")
            current_rev = int(active_row["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockError(f"stale lock_rev on retract: expected {expected_lock_rev}, actual {current_rev}")
            recipe_version = str(active_row["recipe_version"])
            old_epoch = int(active_row["state_epoch"])
            new_epoch = old_epoch + 1
            next_rev = current_rev + 1

            retracted: list[str] = []
            for rid in clean_ids:
                res = cur.execute(
                    "UPDATE committed_kettle_runs SET retracted = 1 WHERE run_id = ? AND recipe_version = ? AND retracted = 0",
                    (rid, recipe_version),
                )
                if res.rowcount > 0:
                    retracted.append(rid)

            cur.execute(
                "UPDATE recipe_versions SET weights_json = base_weights_json, bias = base_bias, "
                "step_index = 0, lock_rev = ?, state_epoch = ?, updated_at = ? WHERE recipe_version = ?",
                (next_rev, new_epoch, now, recipe_version),
            )
            rem_rows = cur.execute(
                "SELECT * FROM committed_kettle_runs WHERE recipe_version = ? AND retracted = 0 ORDER BY run_id ASC",
                (recipe_version,),
            ).fetchall()
            remaining = tuple(self._row_to_run(r) for r in rem_rows)
            self._log_audit(cur, "retract_runs", recipe_version, new_epoch, {"retracted": retracted, "reason": reason, "remaining": len(remaining)}, now)
            reset_row = cur.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (recipe_version,)).fetchone()
            return RetractionResult(
                retracted_run_ids=tuple(retracted),
                remaining_active_runs=remaining,
                recipe_version=recipe_version,
                old_epoch=old_epoch,
                new_epoch=new_epoch,
                lock_rev=next_rev,
                reset_snapshot=self._row_to_snapshot(reset_row),
            )

    def rollback_recipe_version(self, target_version: str, expected_lock_rev: int) -> RecipeSnapshot:
        """Switch active recipe back to target_version and advance state_epoch to isolate stale state."""
        now = time.time()
        with self._immediate_tx() as cur:
            active_row = cur.execute("SELECT * FROM recipe_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise RecipeNotFoundError("no active recipe version")
            if int(active_row["lock_rev"]) != expected_lock_rev:
                raise OptimisticLockError(f"stale lock_rev on rollback: expected {expected_lock_rev}, actual {active_row['lock_rev']}")
            target_row = cur.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (target_version,)).fetchone()
            if target_row is None:
                raise RecipeNotFoundError(f"target recipe version not found: {target_version}")

            cur.execute("UPDATE recipe_versions SET is_active = 0")
            next_rev = int(target_row["lock_rev"]) + 1
            next_epoch = max(int(target_row["state_epoch"]), int(active_row["state_epoch"])) + 1
            cur.execute(
                "UPDATE recipe_versions SET is_active = 1, lock_rev = ?, state_epoch = ?, updated_at = ? WHERE recipe_version = ?",
                (next_rev, next_epoch, now, target_version),
            )
            self._log_audit(cur, "recipe_rollback", target_version, next_epoch, {"from_version": str(active_row["recipe_version"]), "to_version": target_version}, now)
            updated = cur.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (target_version,)).fetchone()
            return self._row_to_snapshot(updated)

    def list_active_runs(self, recipe_version: str | None = None) -> tuple[CommittedRunRecord, ...]:
        """List non-retracted kettle runs for a recipe version."""
        target = recipe_version or self.get_active_snapshot().recipe_version
        rows = self._conn.execute(
            "SELECT * FROM committed_kettle_runs WHERE recipe_version = ? AND retracted = 0 ORDER BY run_id ASC",
            (target,),
        ).fetchall()
        return tuple(self._row_to_run(r) for r in rows)

    def count_audit_events(self) -> int:
        """Return total number of recorded audit events."""
        row = self._conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()
        return int(row[0]) if row else 0
