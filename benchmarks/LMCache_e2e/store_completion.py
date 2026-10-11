"""Collect native LMCache request-store completion receipts for one engine attempt.

This acknowledges completed request-side STORE RPCs, including requests which did
not store anything. It is not an assertion that blocks were admitted, nor an L2
durability barrier; the runner must still wait for the storage controllers.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any


_MAX_BODY_BYTES = 1024 * 1024
_MAX_EVENT_REQUESTS = 4096
_MAX_REQUEST_ID_LENGTH = 512
_CALLBACK_FIELDS = {"event", "request_ids_set", "model_name", "world_size", "kv_rank"}
_INTERNAL_ID = re.compile(r"^(chatcmpl-.+)-[0-9a-f]{8}$")


def _response_id(internal_id: str) -> str:
    """Map the vLLM 0.29 single-output chat ID without changing engine identity.

    Chat serving exposes ``chatcmpl-<base>`` and InputProcessor.assign_request_id
    appends exactly eight hexadecimal random characters. Parallel sampling and
    multiple prompt inputs are outside this benchmark's single-chat contract.
    Never strip an arbitrary suffix or disable upstream ID randomization.
    """
    if not isinstance(internal_id, str) or len(internal_id) > _MAX_REQUEST_ID_LENGTH:
        raise ValueError("STORE receipt request ID must be a bounded string")
    match = _INTERNAL_ID.fullmatch(internal_id)
    if match is None:
        raise ValueError("STORE receipt is not a vLLM randomized single-chat request ID")
    return match.group(1)


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate telemetry field: {key}")
        result[key] = value
    return result


class _ReceiverServer(ThreadingHTTPServer):
    # Close waits for active handlers before the owner closes the diagnostic file.
    daemon_threads = False
    block_on_close = True
    request_queue_size = 64

    def __init__(self, owner: StoreCompletionReceiver) -> None:
        self.owner = owner
        self._slots = threading.BoundedSemaphore(32)
        super().__init__(("127.0.0.1", 0), _ReceiptHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self.owner._fail("STORE receipt receiver concurrency limit exceeded")
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class _ReceiptHandler(BaseHTTPRequestHandler):
    server: _ReceiverServer

    def setup(self) -> None:
        # Bound incomplete clients as well as JSON body reads.
        self.request.settimeout(2.0)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        if self.path != self.server.owner._path:
            self.send_error(404)
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isdigit():
                raise ValueError("Telemetry requires one Content-Length")
            size = int(lengths[0])
            if not 0 < size <= _MAX_BODY_BYTES:
                raise ValueError("Telemetry body size is outside the accepted range")
            if self.headers.get("Transfer-Encoding") is not None:
                raise ValueError("Telemetry does not accept transfer encoding")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Telemetry requires application/json")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete telemetry body")
            payload = json.loads(body.decode("utf-8"), object_pairs_hook=_json_object)
            self.server.owner._receive(payload)
        except (ValueError, UnicodeError, OSError) as error:
            self.server.owner._fail(str(error))
            self.send_error(400, "Invalid request-store completion receipt")
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()


class StoreCompletionReceiver:
    """Bounded loopback receiver using the host's existing HTTP telemetry hook.

    Register response IDs after successful HTTP completion with ``expect``. Native
    receipts can arrive before the HTTP response and are retained. Duplicate rank
    receipts are idempotent, but two internal IDs for one response are ambiguous
    and invalidate the barrier. Create a fresh receiver for each engine attempt.
    """

    def __init__(
        self, *, model_name: str, world_size: int, expected_ranks: Iterable[int],
        diagnostics_path: Path, max_requests: int = 100_000,
    ) -> None:
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Telemetry model_name must be a nonempty string")
        if type(world_size) is not int or world_size <= 0:
            raise ValueError("Telemetry world_size must be a positive integer")
        ranks = tuple(expected_ranks)
        if (not ranks or any(type(rank) is not int or not 0 <= rank < world_size
                             for rank in ranks) or len(set(ranks)) != len(ranks)):
            raise ValueError("Telemetry expected_ranks must be unique valid KV ranks")
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError("Telemetry max_requests must be a positive integer")
        self.model_name = model_name
        self.world_size = world_size
        self.expected_ranks = frozenset(ranks)
        self.diagnostics_path = Path(diagnostics_path)
        self.max_requests = max_requests
        self._path = f"/store-completion/{secrets.token_urlsafe(32)}"
        self._condition = threading.Condition()
        self._expected: set[str] = set()
        self._receipts: dict[str, tuple[str, set[int]]] = {}
        self._error: str | None = None
        self._duplicates = 0
        self._server: _ReceiverServer | None = None
        self._thread: threading.Thread | None = None
        self._log: Any = None
        self._closed = False

    @property
    def endpoint(self) -> str:
        if self._server is None or self._closed:
            raise RuntimeError("STORE receipt receiver is not running")
        return f"http://127.0.0.1:{self._server.server_port}{self._path}"

    def start(self) -> StoreCompletionReceiver:
        if self._server is not None or self._closed:
            raise RuntimeError("STORE receipt receiver can only be started once")
        self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.diagnostics_path.open("x", encoding="utf-8", newline="\n")
        try:
            self._server = _ReceiverServer(self)
            self._thread = threading.Thread(
                target=self._server.serve_forever, kwargs={"poll_interval": 0.1},
                name="benchmark-store-completion", daemon=True,
            )
            self._thread.start()
        except BaseException:
            if self._server is not None:
                self._server.server_close()
            self._log.close()
            self._closed = True
            raise
        return self

    def _record(self, record: dict[str, Any]) -> None:
        # Caller holds the condition. Receipt writes are buffered; each completed
        # or failed barrier flushes them before the runner persists final metrics.
        if self._log is not None:
            self._log.write(json.dumps({"time_ns": time.time_ns(), **record}) + "\n")

    def _fail(self, reason: str) -> None:
        with self._condition:
            if self._error is None:
                self._error = reason
                self._record({"event": "receiver_error", "error": reason})
            self._condition.notify_all()

    def _receive(self, payload: Any) -> None:
        if not isinstance(payload, dict) or payload.keys() != _CALLBACK_FIELDS:
            raise ValueError("Telemetry fields do not match the native STORE event")
        if payload["event"] != "request_store_finished":
            raise ValueError("Unsupported telemetry event")
        if payload["model_name"] != self.model_name:
            raise ValueError("Telemetry model_name does not match the engine model path")
        if type(payload["world_size"]) is not int or payload["world_size"] != self.world_size:
            raise ValueError("Telemetry KV world_size does not match the engine")
        rank = payload["kv_rank"]
        if type(rank) is not int or rank not in self.expected_ranks:
            raise ValueError("Telemetry kv_rank is not an expected KV writer")
        ids = payload["request_ids_set"]
        if not isinstance(ids, list) or not 0 < len(ids) <= _MAX_EVENT_REQUESTS:
            raise ValueError("Telemetry request_ids_set must be a bounded nonempty list")
        mapped = [(_response_id(internal), internal) for internal in ids]
        with self._condition:
            if self._closed:
                raise ValueError("STORE receipt receiver is closed")
            event_requests: dict[str, str] = {}
            for response_id, internal_id in mapped:
                if event_requests.setdefault(response_id, internal_id) != internal_id:
                    raise ValueError(f"Ambiguous internal STORE IDs for {response_id}")
            new_requests = sum(response not in self._receipts for response in event_requests)
            if len(self._receipts) + new_requests > self.max_requests:
                raise ValueError("STORE receipt receiver request limit exceeded")
            for response_id, internal_id in mapped:
                previous = self._receipts.get(response_id)
                if previous is not None and previous[0] != internal_id:
                    raise ValueError(f"Ambiguous internal STORE IDs for {response_id}")
            for response_id, internal_id in mapped:
                _, ranks = self._receipts.setdefault(response_id, (internal_id, set()))
                self._duplicates += int(rank in ranks)
                ranks.add(rank)
            self._record(payload)
            self._condition.notify_all()

    def expect(self, response_id: str) -> None:
        if (not isinstance(response_id, str) or not response_id.startswith("chatcmpl-")
                or len(response_id) <= len("chatcmpl-")
                or len(response_id) > _MAX_REQUEST_ID_LENGTH - 9):
            raise ValueError("Expected a bounded vLLM chat completion response ID")
        with self._condition:
            if self._closed or self._server is None:
                raise RuntimeError("STORE receipt receiver is not running")
            if response_id in self._expected:
                raise ValueError(f"Duplicate HTTP response request ID: {response_id}")
            if len(self._expected) >= self.max_requests:
                raise ValueError("Expected request limit exceeded")
            self._expected.add(response_id)
            self._condition.notify_all()

    def _snapshot(self, request_ids: set[str]) -> dict[str, Any]:
        missing = {}
        receipts = 0
        for request_id in sorted(request_ids):
            ranks = self._receipts.get(request_id, ("", set()))[1]
            receipts += len(ranks)
            absent = self.expected_ranks - ranks
            if absent:
                missing[request_id] = sorted(absent)
        return {
            "expected_requests": len(request_ids),
            "completed_requests": len(request_ids) - len(missing),
            "expected_receipts": len(request_ids) * len(self.expected_ranks),
            "received_receipts": receipts,
            "duplicate_receipts": self._duplicates,
            "unregistered_receipt_requests": len(self._receipts.keys() - self._expected),
            "expected_ranks": sorted(self.expected_ranks),
            "missing": missing,
            "error": self._error,
        }

    def summary(self) -> dict[str, Any]:
        with self._condition:
            return self._snapshot(self._expected)

    def wait(
        self, request_ids: Iterable[str] | None = None, *, timeout_s: float,
        processes: Sequence[tuple[str, Any]] = (), boundary: str,
    ) -> dict[str, Any]:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("STORE completion timeout must be finite and positive")
        start = time.monotonic()
        with self._condition:
            selected = set(self._expected if request_ids is None else request_ids)
            if selected - self._expected:
                raise ValueError("Cannot wait for unregistered response IDs")
            while True:
                snapshot = self._snapshot(selected)
                error = self._error
                if self._closed:
                    error = error or "STORE receipt receiver closed before the barrier"
                if error is None:
                    for name, process in processes:
                        if process is not None and process.poll() is not None:
                            error = f"{name} exited before request-store completion"
                            break
                remaining = timeout_s - (time.monotonic() - start)
                ready = not snapshot["missing"] and error is None
                if ready or error is not None or remaining <= 0:
                    status = "ready" if ready else "error" if error else "timeout"
                    record = {
                        "event": "store_completion_barrier", "boundary": boundary,
                        "status": status, **snapshot, "error": error,
                        "wait_ms": (time.monotonic() - start) * 1000.0,
                    }
                    self._record(record)
                    if self._log is not None:
                        self._log.flush()
                    if not ready:
                        reason = error or f"missing {len(snapshot['missing'])} request receipt sets"
                        raise RuntimeError(f"STORE completion {status} at {boundary}: {reason}; "
                                           f"diagnostics={self.diagnostics_path}")
                    return record
                self._condition.wait(min(remaining, 0.2))

    def close(self) -> None:
        if self._closed:
            return
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join()
        with self._condition:
            self._closed = True
            self._record({"event": "receiver_closed", **self._snapshot(self._expected)})
            if self._log is not None:
                self._log.close()
                self._log = None
            self._condition.notify_all()

    def __enter__(self) -> StoreCompletionReceiver:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()
