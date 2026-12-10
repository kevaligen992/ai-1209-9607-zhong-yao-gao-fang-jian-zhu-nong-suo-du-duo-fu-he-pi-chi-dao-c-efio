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
