"""Unit tests for HTTP API router, ephemeral ThreadingHTTPServer smoke, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from decoction_kettle_merge.cli import main as cli_main
from decoction_kettle_merge.coordinator import DecoctionCoordinator
from decoction_kettle_merge.http_api import DecoctionApiRouter, create_server


def _sample_dicts() -> list[dict[str, object]]:
    return [
        {
            "run_id": f"http-run-{i}",
            "kettle_id": f"K-0{i + 1}",
            "shard_id": "line-A" if i % 2 == 0 else "line-B",
            "assay_ts": 100.0 + i * 10.0,
            "brix_pct": 38.0 + i * 3.5,
            "relative_density": 1.15 + i * 0.015,
            "steam_flow_kg_h": 190.0 + i * 12.0,
            "vacuum_kpa": 40.0 + i * 2.0,
            "target_paste_brix": 60.0 + i * 1.8,
        }
        for i in range(4)
    ]


class TestCliAndHttpApi(unittest.TestCase):
    """Tests for DecoctionApiRouter, ThreadingHTTPServer, and CLI."""

    def test_http_healthz_and_routes_listing(self) -> None:
        coord = DecoctionCoordinator(db_path=":memory:")
        try:
            router = DecoctionApiRouter(coord)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/batches/ingest-commit", paths)
            self.assertIn("/api/v1/batches/retract", paths)
        finally:
            coord.close()

    def test_http_ingest_commit_idempotency_and_lock_conflict(self) -> None:
        coord = DecoctionCoordinator(db_path=":memory:")
        try:
            router = DecoctionApiRouter(coord)
            _, active = router.dispatch("GET", "/api/v1/recipes/active")
            rev = active["snapshot"]["lock_rev"]

            body = {
                "batch_id": "http-b1",
                "idempotency_key": "http-idem-1",
                "expected_lock_rev": rev,
                "records": _sample_dicts(),
            }
            c1, res1 = router.dispatch("POST", "/api/v1/batches/ingest-commit", body)
            self.assertEqual(c1, 200)
            self.assertFalse(res1["commit"]["deduplicated"])

            c2, res2 = router.dispatch("POST", "/api/v1/batches/ingest-commit", body)
            self.assertEqual(c2, 200)
            self.assertTrue(res2["commit"]["deduplicated"])

            c_stale, _ = router.dispatch(
                "POST",
                "/api/v1/batches/ingest-commit",
                {**body, "idempotency_key": "http-idem-2", "expected_lock_rev": rev},
            )
            self.assertEqual(c_stale, 409)
        finally:
            coord.close()

    def test_http_retract_and_rollback_endpoints(self) -> None:
        coord = DecoctionCoordinator(db_path=":memory:")
        try:
            router = DecoctionApiRouter(coord)
            _, active = router.dispatch("GET", "/api/v1/recipes/active")
            rev = active["snapshot"]["lock_rev"]

            c1, res1 = router.dispatch(
                "POST",
                "/api/v1/batches/ingest-commit",
                {
                    "batch_id": "http-b2",
                    "idempotency_key": "http-idem-b2",
                    "expected_lock_rev": rev,
                    "records": _sample_dicts(),
                },
            )
            self.assertEqual(c1, 200)
            rev2 = res1["commit"]["snapshot"]["lock_rev"]

            c_ret, ret_res = router.dispatch(
                "POST",
                "/api/v1/batches/retract",
                {"run_ids": ["http-run-3"], "expected_lock_rev": rev2},
            )
            self.assertEqual(c_ret, 200)
            self.assertEqual(ret_res["remaining_count"], 3)
            rev3 = ret_res["recompute"]["commit"]["snapshot"]["lock_rev"]

            c_rb, rb_res = router.dispatch(
                "POST",
                "/api/v1/recipes/rollback",
                {"target_version": "v2", "expected_lock_rev": rev3},
            )
            self.assertEqual(c_rb, 200)
            self.assertEqual(rb_res["snapshot"]["recipe_version"], "v2")
        finally:
            coord.close()

    def test_http_diagnostics_parity_and_unknown_404(self) -> None:
        coord = DecoctionCoordinator(db_path=":memory:")
        try:
            router = DecoctionApiRouter(coord)
            c_par, par = router.dispatch("GET", "/api/v1/diagnostics/parity")
            self.assertEqual(c_par, 200)
            self.assertTrue(par["all_match"])

            c_404, err = router.dispatch("GET", "/unknown/endpoint")
            self.assertEqual(c_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_http_ephemeral_port_smoke(self) -> None:
        server, coord = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()
            thread.join(timeout=1.0)

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (["demo"], ["bench", "--items", "60"], ["fault-replay"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["command"], argv[0])

    def test_cli_shift_handoff_and_shift_bench_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["shift-handoff"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["retry_deduplicated"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["shift-bench", "--items", "120"])
        self.assertEqual(rc, 0)
        bench = json.loads(buf.getvalue())
        self.assertEqual(bench["command"], "shift-bench")
        self.assertTrue(bench["within_three_x_budget"])

    def test_http_shift_handoff_attribute_correct_settle_flow(self) -> None:
        coord = DecoctionCoordinator(db_path=":memory:")
        try:
            router = DecoctionApiRouter(coord)
            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/shift-handoff/attribute", paths)
            self.assertIn("/api/v1/shift-handoff/correct", paths)
            self.assertIn("/api/v1/shift-handoff/settle", paths)

            body = {
                "conflict_policy": "hold_pending",
                "shifts": [
                    {"shift_id": "shift-A", "start_ts": 0.0, "end_ts": 1000.0},
                    {"shift_id": "shift-B", "start_ts": 1000.0, "end_ts": 2000.0},
                ],
                "events": [
                    {
                        "run_id": "s-run-1", "kettle_id": "K-01", "shard_id": "line-A",
                        "device_ts": 990.0, "arrival_seq": 0, "arrival_ts": 995.0, "brix_pct": 40.0,
                    },
                    {
                        "run_id": "s-run-2", "kettle_id": "K-01", "shard_id": "line-A",
                        "device_ts": 980.0, "arrival_seq": 1, "arrival_ts": 1005.0, "brix_pct": 42.0,
                    },
                    {
                        "run_id": "s-run-oor", "kettle_id": "K-02", "shard_id": "line-A",
                        "device_ts": 5000.0, "arrival_seq": 2, "arrival_ts": 5005.0, "brix_pct": 42.0,
                    },
                ],
            }
            c_attr, attr = router.dispatch("POST", "/api/v1/shift-handoff/attribute", body)
            self.assertEqual(c_attr, 200)
            self.assertEqual(set(attr["conflict_run_ids"]), {"s-run-1", "s-run-2"})
            self.assertEqual(attr["out_of_range_run_ids"], ["s-run-oor"])

            c_block, blocked = router.dispatch(
                "POST", "/api/v1/shift-handoff/settle", {"shift_id": "shift-A"}
            )
            self.assertEqual(c_block, 200)
            self.assertFalse(blocked["allowed"])

            for run_id, target in (("s-run-1", "shift-A"), ("s-run-2", "shift-B")):
                c_corr, corr = router.dispatch(
                    "POST",
                    "/api/v1/shift-handoff/correct",
                    {
                        "run_id": run_id,
                        "target_shift_id": target,
                        "evidence_ref": "paper-log-1",
                        "correction_id": f"cid-{run_id}",
                    },
                )
                self.assertEqual(c_corr, 200)
                self.assertFalse(corr["receipt"]["deduplicated"])

            # Retry with the same correction id is deduplicated and applies no second revision.
            c_retry, retry = router.dispatch(
                "POST",
                "/api/v1/shift-handoff/correct",
                {
                    "run_id": "s-run-2",
                    "target_shift_id": "shift-B",
                    "evidence_ref": "paper-log-1",
                    "correction_id": "cid-s-run-2",
                },
            )
            self.assertEqual(c_retry, 200)
            self.assertTrue(retry["receipt"]["deduplicated"])
            self.assertEqual(retry["receipt"]["revision"], 1)

            c_settle_a, settle_a = router.dispatch(
                "POST", "/api/v1/shift-handoff/settle", {"shift_id": "shift-A"}
            )
            c_settle_b, settle_b = router.dispatch(
                "POST", "/api/v1/shift-handoff/settle", {"shift_id": "shift-B"}
            )
            self.assertTrue(settle_a["allowed"])
            self.assertTrue(settle_b["allowed"])
            self.assertEqual(settle_a["account"]["settled_run_ids"], ["s-run-1"])
            self.assertEqual(settle_b["account"]["settled_run_ids"], ["s-run-2"])

            # Missing evidence is a client error, never silently accepted.
            c_bad, bad = router.dispatch(
                "POST",
                "/api/v1/shift-handoff/correct",
                {"run_id": "s-run-1", "target_shift_id": "shift-B", "evidence_ref": ""},
            )
            self.assertEqual(c_bad, 400)
            self.assertEqual(bad["error"], "invalid_request")
        finally:
            coord.close()
