"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

from decoction_kettle_merge.coordinator import DecoctionCoordinator
from decoction_kettle_merge.http_api import create_server
from decoction_kettle_merge.kettle_batch_ingest.contracts import KettleAssayRecord
from decoction_kettle_merge.kettle_retract_probe.service import KettleRetractProbe
from decoction_kettle_merge.shift_handoff_attribution import (
    ConflictPolicy,
    CorrectionRequest,
    ShiftWindow,
    run_shift_handoff_bench,
)


def run_demo() -> dict[str, object]:
    """Execute end-to-end multi-kettle calibration, retraction, and rollback demo."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "kettle_demo.db")
        coord = DecoctionCoordinator(db_path=db_file)
        try:
            snap_init = coord.ledger.get_active_snapshot()
            batch_records = coord.probe.generate_synthetic_kettles(
                14,
                seed=101,
                include_wash=True,
                include_sentinels=True,
                steam_offset=1e8,
            )
            batch_records.append(
                KettleAssayRecord(
                    run_id="run-future-fence",
                    kettle_id="K-02",
                    shard_id="line-A",
                    assay_ts=90000.0,
                    brix_pct=78.0,
                    relative_density=1.35,
                    steam_flow_kg_h=240.0,
                    vacuum_kpa=55.0,
                    target_paste_brix=75.0,
                )
            )
            commit_res = coord.process_and_commit(
                batch_id="batch-2026-01",
                records=batch_records,
                idempotency_key="demo-commit-001",
                expected_lock_rev=snap_init.lock_rev,
                batch_size=4,
                cutoff_ts=5000.0,
            )
            commit_rev = int(commit_res["commit"]["snapshot"]["lock_rev"])  # type: ignore[index]
            retract_res = coord.retract_and_recompute(
                run_ids=["run-00002"],
                expected_lock_rev=commit_rev,
                batch_size=4,
            )
            recompute_rev = int(retract_res["recompute"]["commit"]["snapshot"]["lock_rev"])  # type: ignore[index]
            rollback_res = coord.rollback_version("v2", expected_lock_rev=recompute_rev)
            return {
                "command": "demo",
                "journal_mode": coord.ledger.journal_mode(),
                "commit_ingest": commit_res["ingest"],
                "commit_weights": commit_res["commit"]["snapshot"]["weights"],  # type: ignore[index]
                "retracted": retract_res["retracted_run_ids"],
                "recompute_weights": retract_res["recompute"]["commit"]["snapshot"]["weights"],  # type: ignore[index]
                "rollback": rollback_res,
            }
        finally:
            coord.close()


def run_bench(items: int) -> dict[str, object]:
    """Run linear scaling and tracemalloc memory benchmark."""
    probe = KettleRetractProbe()
    res = probe.run_linear_bench(items=items)
    payload = res.to_dict()
    payload["command"] = "bench"
    return payload


def run_fault_replay() -> dict[str, object]:
    """Run multi-split parity, masking, scale, retraction, and rollback fault replay."""
    probe = KettleRetractProbe()
    res = probe.run_fault_replay()
    payload = res.to_dict()
    payload["command"] = "fault-replay"
    return payload


def run_shift_handoff() -> dict[str, object]:
    """Demo cross-shift attribution: clock-skew conflict, hold, evidence correction, settlement."""
    from decoction_kettle_merge.shift_handoff_attribution import KettleIntakeEvent

    shifts = [
        ShiftWindow("shift-A", 0.0, 1000.0),
        ShiftWindow("shift-B", 1000.0, 2000.0),
    ]
    events = [
        # Same kettle, arrival order says run-2 came second, but skewed clock stamps it before run-1.
        KettleIntakeEvent("run-1", "K-01", "line-A", device_ts=990.0, arrival_seq=0, arrival_ts=995.0, brix_pct=40.0),
        KettleIntakeEvent("run-2", "K-01", "line-A", device_ts=980.0, arrival_seq=1, arrival_ts=1005.0, brix_pct=42.5),
        KettleIntakeEvent("run-3", "K-02", "line-A", device_ts=1200.0, arrival_seq=2, arrival_ts=1210.0, brix_pct=44.0),
        KettleIntakeEvent("run-oor", "K-03", "line-A", device_ts=2600.0, arrival_seq=3, arrival_ts=2605.0, brix_pct=50.0),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "shift_handoff.db")
        coord = DecoctionCoordinator(db_path=db_file)
        try:
            held = coord.attribute_shift_intake(
                shifts=shifts,
                events=events,
                conflict_policy=ConflictPolicy.HOLD_PENDING,
            )
            blocked = coord.settle_shift("shift-A")
            coord.correct_shift_attribution(
                CorrectionRequest(
                    run_id="run-1",
                    target_shift_id="shift-A",
                    evidence_ref="paper-batch-log-2026-12-10",
                    reason="manual batch log confirms run-1 was handed over inside shift-A",
                ),
                correction_id="demo-corr-run-1",
            )
            correction = coord.correct_shift_attribution(
                CorrectionRequest(
                    run_id="run-2",
                    target_shift_id="shift-B",
                    evidence_ref="paper-batch-log-2026-12-10",
                    reason="manual batch log proves run-2 physically arrived after handover",
                ),
                correction_id="demo-corr-run-2",
            )
            retry = coord.correct_shift_attribution(
                CorrectionRequest(
                    run_id="run-2",
                    target_shift_id="shift-B",
                    evidence_ref="paper-batch-log-2026-12-10",
                ),
                correction_id="demo-corr-run-2",
            )
            settled_a = coord.settle_shift("shift-A")
            settled_b = coord.settle_shift("shift-B")
            return {
                "command": "shift-handoff",
                "journal_mode": coord.shift_ledger.journal_mode(),
                "initial_attribution": held,
                "settlement_blocked_while_pending": blocked,
                "correction": correction,
                "retry_deduplicated": retry["receipt"]["deduplicated"],
                "settled_shift_a": settled_a,
                "settled_shift_b": settled_b,
            }
        finally:
            coord.close()


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="decoction_kettle_merge",
        description="Herbal decoction multi-kettle batch alignment and retraction CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run multi-kettle ingest, retraction, and rollback demo")

    bench_p = sub.add_parser("bench", help="Run O(N) latency and peak memory benchmark")
    bench_p.add_argument("--items", type=int, default=800, help="Number of kettle records")

    sub.add_parser("fault-replay", help="Run parity and fault-isolation replay suite")

    sub.add_parser("shift-handoff", help="Run cross-shift attribution, correction, and settlement demo")

    shift_bench = sub.add_parser("shift-bench", help="Run O(N) latency and memory benchmark for shift attribution")
    shift_bench.add_argument("--items", type=int, default=800, help="Number of kettle intake events")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("DECOCTION_DB_PATH", ":memory:"),
        help="SQLite ledger database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        out = run_fault_replay()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("all_passed") else 1
    if args.command == "shift-handoff":
        print(json.dumps(run_shift_handoff(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "shift-bench":
        out = run_shift_handoff_bench(args.items).to_dict()
        out["command"] = "shift-bench"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["within_three_x_budget"] else 1
    if args.command == "serve":
        server, coordinator = create_server(host=args.host, port=args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coordinator.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
