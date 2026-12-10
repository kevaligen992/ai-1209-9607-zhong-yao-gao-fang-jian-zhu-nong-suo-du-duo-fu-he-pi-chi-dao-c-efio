"""Standard-library ThreadingHTTPServer API for kettle alignment and retraction."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from decoction_kettle_merge.apothecary_wal_db.contracts import (
    OptimisticLockError,
    RecipeNotFoundError,
)
from decoction_kettle_merge.coordinator import DecoctionCoordinator
from decoction_kettle_merge.decoct_drift_fence.contracts import StaleVersionFenceError
from decoction_kettle_merge.kettle_batch_ingest.contracts import (
    BatchIngestError,
    KettleAssayRecord,
)
from decoction_kettle_merge.shift_handoff_attribution import (
    ConflictPolicy,
    CorrectionRequest,
    ShiftHandoffError,
)


REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz"},
    {"method": "GET", "path": "/routes"},
    {"method": "GET", "path": "/api/v1/recipes/active"},
    {"method": "GET", "path": "/api/v1/diagnostics/parity"},
    {"method": "POST", "path": "/api/v1/batches/ingest-commit"},
    {"method": "POST", "path": "/api/v1/batches/retract"},
    {"method": "POST", "path": "/api/v1/recipes/rollback"},
    {"method": "POST", "path": "/api/v1/shift-handoff/attribute"},
    {"method": "POST", "path": "/api/v1/shift-handoff/correct"},
    {"method": "POST", "path": "/api/v1/shift-handoff/settle"},
)


class DecoctionApiRouter:
    """Stateless HTTP request router backed by a DecoctionCoordinator instance."""

    def __init__(self, coordinator: DecoctionCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route HTTP method and path to coordinator actions and return (status, payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()
        payload = body or {}

        try:
            if verb == "GET" and path == "/healthz":
                status = self.coordinator.active_status()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "decoction_kettle_merge",
                    "journal_mode": status["journal_mode"],
                    "recipe_version": status["snapshot"]["recipe_version"],  # type: ignore[index]
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/api/v1/recipes/active":
                return int(HTTPStatus.OK), self.coordinator.active_status()

            if verb == "GET" and path == "/api/v1/diagnostics/parity":
                sample = self.coordinator.probe.generate_synthetic_kettles(18, seed=31)
                parity = self.coordinator.probe.verify_five_way_parity(sample)
                return int(HTTPStatus.OK), parity.to_dict()

            if verb == "POST" and path == "/api/v1/batches/ingest-commit":
                batch_id = str(payload.get("batch_id", "")).strip()
                idem_key = str(payload.get("idempotency_key", "")).strip()
                if not batch_id or not idem_key:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "batch_id and idempotency_key are required",
                    }
                expected_rev = int(payload["expected_lock_rev"])
                batch_size = int(payload.get("batch_size", 4))
                cutoff_raw = payload.get("cutoff_ts")
                cutoff_ts = float(cutoff_raw) if cutoff_raw is not None else None
                raw_records = payload.get("records", [])
                if not isinstance(raw_records, list):
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "records must be a list",
                    }
                records = [KettleAssayRecord.from_dict(item) for item in raw_records]
                result = self.coordinator.process_and_commit(
                    batch_id=batch_id,
                    records=records,
                    idempotency_key=idem_key,
                    expected_lock_rev=expected_rev,
                    batch_size=batch_size,
                    cutoff_ts=cutoff_ts,
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/batches/retract":
                run_ids = payload.get("run_ids", [])
                if not isinstance(run_ids, list) or not run_ids:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "run_ids must be a non-empty list",
                    }
                expected_rev = int(payload["expected_lock_rev"])
                batch_size = int(payload.get("batch_size", 4))
                res = self.coordinator.retract_and_recompute(
                    run_ids=[str(r) for r in run_ids],
                    expected_lock_rev=expected_rev,
                    batch_size=batch_size,
                )
                return int(HTTPStatus.OK), res

            if verb == "POST" and path == "/api/v1/recipes/rollback":
                target_ver = str(payload.get("target_version", "")).strip()
                if not target_ver:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "target_version is required",
                    }
                expected_rev = int(payload["expected_lock_rev"])
                res = self.coordinator.rollback_version(target_ver, expected_lock_rev=expected_rev)
                return int(HTTPStatus.OK), res

            if verb == "POST" and path == "/api/v1/shift-handoff/attribute":
                shifts = payload.get("shifts", [])
                events = payload.get("events", [])
                if not isinstance(shifts, list) or not shifts or not isinstance(events, list) or not events:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "non-empty shifts and events lists are required",
                    }
                policy_raw = str(payload.get("conflict_policy", ConflictPolicy.HOLD_PENDING.value))
                try:
                    policy = ConflictPolicy(policy_raw)
                except ValueError:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": f"unknown conflict_policy: {policy_raw!r}",
                    }
                res = self.coordinator.attribute_shift_intake(
                    shifts=shifts,
                    events=events,
                    conflict_policy=policy,
                )
                return int(HTTPStatus.OK), res

            if verb == "POST" and path == "/api/v1/shift-handoff/correct":
                run_id = str(payload.get("run_id", "")).strip()
                target_shift = str(payload.get("target_shift_id", "")).strip()
                evidence = str(payload.get("evidence_ref", "")).strip()
                if not run_id or not target_shift or not evidence:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "run_id, target_shift_id, and evidence_ref are all required",
                    }
                correction_id = payload.get("correction_id")
                res = self.coordinator.correct_shift_attribution(
                    CorrectionRequest(
                        run_id=run_id,
                        target_shift_id=target_shift,
                        evidence_ref=evidence,
                        reason=str(payload.get("reason", "")),
                    ),
                    correction_id=str(correction_id) if correction_id is not None else None,
                )
                return int(HTTPStatus.OK), res

            if verb == "POST" and path == "/api/v1/shift-handoff/settle":
                shift_id = str(payload.get("shift_id", "")).strip()
                if not shift_id:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "invalid_request",
                        "detail": "shift_id is required",
                    }
                res = self.coordinator.settle_shift(shift_id)
                return int(HTTPStatus.OK), res

            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "path": path}

        except (OptimisticLockError, StaleVersionFenceError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "detail": str(exc)}
        except RecipeNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "recipe_not_found", "detail": str(exc)}
        except (BatchIngestError, ShiftHandoffError, KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_request", "detail": str(exc)}


def make_handler(router: DecoctionApiRouter) -> type[BaseHTTPRequestHandler]:
    """Build a BaseHTTPRequestHandler bound to router."""

    class _DecoctionHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, data = router.dispatch("GET", self.path)
            self._send_json(code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "invalid_json", "detail": str(exc)})
                return
            code, data = router.dispatch("POST", self.path, parsed)
            self._send_json(code, data)

    return _DecoctionHttpHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, DecoctionCoordinator]:
    """Create a ThreadingHTTPServer and its backing DecoctionCoordinator."""
    coordinator = DecoctionCoordinator(db_path=db_path)
    router = DecoctionApiRouter(coordinator)
    server = ThreadingHTTPServer((host, port), make_handler(router))
    return server, coordinator
