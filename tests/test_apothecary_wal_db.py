"""Unit tests for SQLite WAL recipe ledger, optimistic locking, and late retraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from decoction_kettle_merge.apothecary_wal_db import (
    ApothecaryWalLedger,
    OptimisticLockError,
    RecipeNotFoundError,
)
from decoction_kettle_merge.coordinator import DecoctionCoordinator
from decoction_kettle_merge.kettle_batch_ingest import KettleAssayRecord


class TestApothecaryWalDb(unittest.TestCase):
    """Tests for ApothecaryWalLedger and end-to-end retraction."""

    def test_file_wal_journal_mode_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "ledger.db")
            ledger = ApothecaryWalLedger(db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
            finally:
                ledger.close()

    def test_idempotent_commit_returns_deduplicated_receipt(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            snap = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), 0.0, True)
            entries = [{"run_id": "run-1", "kettle_id": "K-01", "shard_id": "line-A"}]
            r1 = ledger.commit_batch("b1", "idem-abc", snap.lock_rev, "v1", (0.5, 0.0, 0.0, 0.0), 0.1, 1, entries)
            r2 = ledger.commit_batch("b1", "idem-abc", snap.lock_rev, "v1", (9.9, 0.0, 0.0, 0.0), 9.9, 2, entries)
            self.assertFalse(r1.deduplicated)
            self.assertTrue(r2.deduplicated)
            self.assertEqual(r2.snapshot.weights, (0.5, 0.0, 0.0, 0.0))
            self.assertEqual(ledger.get_active_snapshot().lock_rev, snap.lock_rev + 1)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            snap = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), 0.0, True)
            ledger.commit_batch("b1", "idem-1", snap.lock_rev, "v1", (0.2, 0.0, 0.0, 0.0), 0.0, 1, [])
            with self.assertRaises(OptimisticLockError):
                ledger.commit_batch("b2", "idem-2", snap.lock_rev, "v1", (0.4, 0.0, 0.0, 0.0), 0.0, 2, [])
        finally:
            ledger.close()

    def test_late_kettle_retraction_marks_run_and_bumps_epoch(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            snap = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.0, 0.0, 0.0), 0.0, True)
            entries = [
                {"run_id": "run-1", "kettle_id": "K-01", "shard_id": "line-A"},
                {"run_id": "run-2", "kettle_id": "K-02", "shard_id": "line-B"},
            ]
            rec = ledger.commit_batch("b1", "idem-1", snap.lock_rev, "v1", (0.3, 0.0, 0.0, 0.0), 0.0, 1, entries)
            ret = ledger.retract_kettle_runs(["run-2"], expected_lock_rev=rec.snapshot.lock_rev)
            self.assertEqual(ret.retracted_run_ids, ("run-2",))
            self.assertEqual([r.run_id for r in ret.remaining_active_runs], ["run-1"])
            self.assertEqual(ret.new_epoch, snap.state_epoch + 1)
            self.assertEqual(ret.reset_snapshot.weights, (0.1, 0.0, 0.0, 0.0))
        finally:
            ledger.close()

    def test_retraction_and_recompute_removes_late_kettle_influence(self) -> None:
        clean_records = [
            KettleAssayRecord(f"r-{i}", f"K-0{i + 1}", "line-A", 100.0 + i, 35.0 + i * 3.0, 1.12 + i * 0.01, 180.0 + i * 10.0, 40.0, 58.0 + i * 1.5)
            for i in range(4)
        ]
        late_record = KettleAssayRecord("r-late", "K-05", "line-B", 110.0, 72.0, 1.38, 310.0, 65.0, 82.0)

        coord_clean = DecoctionCoordinator(db_path=":memory:")
        coord_retract = DecoctionCoordinator(db_path=":memory:")
        try:
            s_clean = coord_clean.ledger.get_active_snapshot()
            res_clean = coord_clean.process_and_commit("b-clean", clean_records, "k-clean", s_clean.lock_rev)

            s_ret = coord_retract.ledger.get_active_snapshot()
            c_res = coord_retract.process_and_commit("b-all", clean_records + [late_record], "k-all", s_ret.lock_rev)
            rev_after = int(c_res["commit"]["snapshot"]["lock_rev"])  # type: ignore[index]
            recompute = coord_retract.retract_and_recompute(["r-late"], expected_lock_rev=rev_after)

            w_clean = res_clean["commit"]["snapshot"]["weights"]  # type: ignore[index]
            w_recompute = recompute["recompute"]["commit"]["snapshot"]["weights"]  # type: ignore[index]
            self.assertEqual(w_clean, w_recompute)
        finally:
            coord_clean.close()
            coord_retract.close()

    def test_recipe_rollback_switches_active_and_isolates_epoch(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            s1 = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.0, 0.0, 0.0), 0.0, True)
            ledger.seed_recipe("v2", (1.2, 1.0, 1.0, 1.0), (0.2, 0.0, 0.0, 0.0), 0.0, False)
            rb = ledger.rollback_recipe_version("v2", expected_lock_rev=s1.lock_rev)
            self.assertEqual(rb.recipe_version, "v2")
            self.assertGreater(rb.state_epoch, s1.state_epoch)
            self.assertEqual(ledger.get_active_snapshot().recipe_version, "v2")
        finally:
            ledger.close()

    def test_missing_recipe_version_raises_not_found(self) -> None:
        ledger = ApothecaryWalLedger(":memory:")
        try:
            with self.assertRaises(RecipeNotFoundError):
                ledger.get_active_snapshot()
            s1 = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), 0.0, True)
            with self.assertRaises(RecipeNotFoundError):
                ledger.rollback_recipe_version("v99", expected_lock_rev=s1.lock_rev)
        finally:
            ledger.close()
