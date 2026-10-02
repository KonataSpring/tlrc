"""Immutable serving requests and final-input tokenization, before measurement."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from common.record_io import publish_json_once


class PromptTokenMismatch(RuntimeError):
    """A serving instance disagrees with the paired input contract."""


def chat_render_payload(model: str, messages: Sequence[dict[str, str]]) -> dict:
    return {"model": model, "messages": list(messages),
            "chat_template_kwargs": {"enable_thinking": False}}


def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _validate_input_reference(reference: Any, path: Path) -> dict:
    if (not isinstance(reference, dict) or reference.get("schema") != 3
            or not isinstance(reference.get("requests"), list)
            or any(not isinstance(request, dict)
                   or not isinstance(request.get("request_body_sha256"), str)
                   or len(request["request_body_sha256"]) != 64
                   or any(c not in "0123456789abcdef" for c in request["request_body_sha256"])
                   for request in reference["requests"])
            or not isinstance(reference.get("trace"), dict)
            or reference.get("trace_sha256") != json_hash(reference["trace"])):
        raise PromptTokenMismatch(f"Invalid prepared-input reference: {path}; use a new run ID")
    return reference


def read_input_reference(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8")
        return _validate_input_reference(json.loads(text), path)
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise PromptTokenMismatch(
            f"Invalid prepared-input reference: {path}; use a new run ID"
        ) from error


def verify_input_reference(path: Path, records: Sequence[Any], trace: dict) -> None:
    """Publish a prepared trace once; paired workers validate final fingerprints."""
    requests = [
        {"prompt_id": p.prompt_id, "request_sha256": p.request_sha256,
         "request_body_sha256": p.request_body_sha256,
         "token_sha256": p.server_token_sha256, "input_tokens": p.input_tokens}
        for p in records
    ]

    def compare(reference: dict) -> None:
        if _validate_input_reference(reference, path)["requests"] != requests:
            raise PromptTokenMismatch(f"Paired benchmark inputs differ from {path}")

    expected = {"schema": 3, "requests": requests, "trace": trace,
                "trace_sha256": json_hash(trace)}
    try:
        publish_json_once(path, expected, compare)
    except ValueError as error:
        raise PromptTokenMismatch(
            f"Invalid prepared-input reference: {path}; use a new run ID"
        ) from error


@dataclass(frozen=True)
class PreparedChatRequest:
    """Only these immutable bytes are sent; mutable preparation records are not."""

    body: bytes
    parameters: tuple[str, int, float, bool, int]
    input_tokens: int
    request_sha256: str
    request_body_sha256: str
    server_token_sha256: str
    input_trace_sha256: str


@dataclass
class TokenObservation:
    ids: list[int]
    payload: dict
    local_count: int
    diagnostics: dict

    def prepare(self, *, max_tokens: int, temperature: float,
                stream: bool, seed: int) -> PreparedChatRequest:
        payload = {**self.payload, "max_tokens": max_tokens, "temperature": temperature,
                   "stream": stream, "seed": seed}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        body = json.dumps(payload).encode("utf-8")
        return PreparedChatRequest(
            body=body,
            parameters=(payload["model"], max_tokens, temperature, stream, seed),
            input_tokens=len(self.ids),
            request_sha256=self.diagnostics["request_sha256"],
            request_body_sha256=hashlib.sha256(body).hexdigest(),
            server_token_sha256=self.diagnostics["server_token_sha256"],
            input_trace_sha256=hashlib.sha256(
                json.dumps(payload["messages"], sort_keys=True).encode()
            ).hexdigest(),
        )


class ServerChatPreflight:
    """Inspect final candidates explicitly; never substitute a local count API."""

    def __init__(self, local: Any, *, engine: str, base_url: str, model: str,
                 request_json: Callable[..., Any], timeout_s: float):
        endpoints = {"vllm": "/tokenize", "sglang": "/v1/tokenize"}
        if engine not in endpoints:
            raise ValueError(f"Unsupported tokenizer engine: {engine}")
        self.local = local
        self.model = model
        self.url = base_url.rstrip("/") + endpoints[engine]
        self.request_json = request_json
        self.timeout_s = timeout_s
        self.max_model_len: int | None = None
        self.http_calls = 0

    def inspect(self, record: Any) -> TokenObservation:
        # Snapshot the draft before either endpoint can consume it.
        payload = chat_render_payload(self.model, [dict(m) for m in record.messages])
        result = self.request_json("POST", self.url, payload, timeout_s=self.timeout_s)
        self.http_calls += 1
        ids = result.get("tokens") if isinstance(result, dict) else None
        if (not isinstance(ids, list) or not ids
                or any(type(i) is not int or i < 0 for i in ids)
                or type(result.get("count")) is not int or result["count"] != len(ids)):
            raise ValueError("Engine chat tokenizer returned invalid tokens/count")
        maximum = result.get("max_model_len")
        if type(maximum) is int and maximum > 0:
            self.max_model_len = min(self.max_model_len or maximum, maximum)
        local_ids = self.local.apply_chat_template(
            payload["messages"], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        first = next((i for i, (a, b) in enumerate(zip(local_ids, ids)) if a != b),
                     min(len(local_ids), len(ids)) if len(local_ids) != len(ids) else None)
        diagnostics = {
            "prompt_id": record.prompt_id, "local_count": len(local_ids),
            "server_count": len(ids), "request_sha256": json_hash(payload),
            "server_token_sha256": json_hash(ids),
            "local_token_sha256": json_hash(list(local_ids)), "first_difference": first,
            "local_window": None if first is None else list(local_ids[max(0, first-3):first+4]),
            "server_window": None if first is None else ids[max(0, first-3):first+4],
        }
        if record.server_token_sha256 and (
            record.server_token_sha256 != diagnostics["server_token_sha256"]
            or record.request_sha256 != diagnostics["request_sha256"]
        ):
            raise PromptTokenMismatch(f"Scenario input token sequence changed: {record.prompt_id}")
        return TokenObservation(ids, payload, len(local_ids), diagnostics)
