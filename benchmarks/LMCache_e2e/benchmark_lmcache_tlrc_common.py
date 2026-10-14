#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence, Mapping


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BENCHMARKS_DIR.parent
sys.path.insert(0, str(BENCHMARKS_DIR))
from common.experiment_utils import runtime_info, write_json
from LMCache_e2e.engine_configuration import (
    DEFAULT_LMCACHE_LOCK_TTL_SECONDS,
    DEFAULT_VLLM_SHUTDOWN_TIMEOUT_SECONDS,
    DEFAULT_REQUEST_CONCURRENCY,
    aligned_chunk_from_startup, chunk_size_argument, model_profile, recorded_geometry,
    lmcache_endpoint_arguments, validate_server_extra_args,
    validate_store_receipt_topology,
    workload_request_concurrency,
)
from LMCache_e2e.engine_metrics import cache_counter_delta, read_cache_counters
from LMCache_e2e.lookup_metrics import (
    DEFAULT_LOOKUP_METRICS_TIMEOUT_S, lookup_metrics_timeout, read_lookup_counters,
)
from LMCache_e2e.recovery_coverage import build_recovery_coverage
from LMCache_e2e.store_completion import StoreCompletionReceiver
from LMCache_e2e.request_tokens import (
    PreparedChatRequest, PromptTokenMismatch, ServerChatPreflight,
    read_input_reference, verify_input_reference,
)
from LMCache_e2e.validity import (
    BenchmarkValidityError, RuntimeLogAudit, validate_runtime_health,
)


DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset"
DEFAULT_DATASET_REPO = "THUDM/LongBench-v2"
DEFAULT_SCBENCH_REPO = "microsoft/SCBench"
DEFAULT_SCBENCH_SPLIT = "test"
DEFAULT_SCBENCH_CONFIGS = (
    "scbench_kv",
    "scbench_prefix_suffix",
    "scbench_vt",
    "scbench_repoqa",
    "scbench_qa_eng",
    "scbench_qa_chn",
    "scbench_choice_eng",
    "scbench_many_shot",
    "scbench_summary",
    "scbench_mf",
    "scbench_summary_with_needles",
    "scbench_repoqa_and_kv",
)
DEFAULT_SHAREGPT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
DEFAULT_SHAREGPT_FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
DEFAULT_SHAREGPT_RELATIVE_PATH = (
    Path(DEFAULT_SHAREGPT_REPO) / DEFAULT_SHAREGPT_FILENAME
)
DEFAULT_DATASET_SPLIT = "train"
DEFAULT_MODEL_NAME = "Qwen/Qwen3.5-4B"
DEFAULT_TOKEN_PAIR_SPECS = ("(32768,1024)",)
DEFAULT_LDQA_DOCUMENT_LENGTH = 10000
DEFAULT_LDQA_QUESTION_TOKEN_RESERVE = 512
ENGINE_WARMUP_REQUEST_COUNT = 5
AUTO_MODEL_LEN_MARGIN_TOKENS = 256
DEFAULT_CHAT_TEMPLATE_MARGIN_TOKENS = 16
MODEL_CONTEXT_LIMIT_KEYS = (
    "max_position_embeddings",
    "model_max_length",
    "max_sequence_length",
    "max_seq_len",
    "seq_length",
    "n_positions",
)
DATASET_METADATA_FILENAMES = {"dataset_infos.json", "dataset_info.json", "state.json"}
TOKEN_PAIR_PATTERN = re.compile(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?")
TLRC_METRIC_KEYS = ('encode_attempts',
 'encode_successes',
 'encode_errors',
 'store_submitted_objects',
 'store_rejected_objects',
 'store_copy_errors',
 'store_raw_bytes',
 'store_blob_bytes',
 'encode_ms',
 'decode_attempts',
 'decode_successes',
 'decode_errors',
 'decode_raw_bytes',
 'decode_blob_bytes',
 'restore_ms',
 'compression_ratio')
LMCACHE_STATUS_FIELDS = {'lmcache_l1_used_bytes': ('l1_manager', 'memory_used_bytes'),
 'lmcache_l1_total_bytes': ('l1_manager', 'memory_total_bytes'),
 'lmcache_l1_object_count': ('l1_manager', 'total_object_count'),
 'lmcache_l1_write_locked_count': ('l1_manager', 'write_locked_count'),
 'lmcache_l1_read_locked_count': ('l1_manager', 'read_locked_count'),
 'lmcache_l1_temporary_count': ('l1_manager', 'temporary_count'),
 'lmcache_store_pending_keys_count': ('store_controller', 'pending_keys_count'),
 'lmcache_store_inflight_tasks': ('store_controller', 'in_flight_task_count'),
 'lmcache_prefetch_submission_queue_size': ('prefetch_controller', 'submission_queue_size'),
 'lmcache_prefetch_pending_queue_size': ('prefetch_controller', 'pending_queue_size'),
 'lmcache_prefetch_inflight_requests': ('prefetch_controller', 'in_flight_request_count')}
DEFAULT_SCBENCH_TASKS = DEFAULT_SCBENCH_CONFIGS


Engine = Literal["vllm", "sglang"]
Scenario = Literal["baseline", "tlrc"]
Phase = Literal["fill", "reuse", "continuous"]
StorageMode = Literal["quiescent", "continuous"]


@dataclass
class PromptRecord:
    prompt_id: str
    dataset_row_index: int
    dataset_config: str
    dataset_split: str
    prompt: str
    messages: list[dict[str, str]]
    input_tokens: int
    input_preparation: str = "unmodified"
    source_text_tokens: int | None = None
    retained_text_tokens: int | None = None
    previous_request_shared_tokens: int | None = None
    chunk_aligned_shared_tokens: int | None = None
    history_turns: int | None = None
    source_round_index: int | None = None
    local_input_tokens: int | None = None
    request_sha256: str = ""
    server_token_sha256: str = ""
    request_body_sha256: str = ""
    input_group_id: str = ""
    workset_role: str = "session"
    source_query_index: int | None = None
    prepared_request: PreparedChatRequest | None = None


@dataclass(frozen=True)
class SourceText:
    source_id: str
    row_index: int
    text: str
    domain: str = ""
    sub_domain: str = ""
    difficulty: str = ""
    length_label: str = ""
    question: str = ""
    choice_a: str = ""
    choice_b: str = ""
    choice_c: str = ""
    choice_d: str = ""
    answer: str = ""
    queries: tuple[str, ...] = ()
    conversation: tuple[dict[str, str], ...] = ()
    task_config: str = ""
    original_text_tokens: int | None = None
    retained_text_tokens: int | None = None


@dataclass(frozen=True)
class TokenPair:
    label: str
    max_input_tokens: int
    max_tokens: int


@dataclass(frozen=True)
class StorageSettleResult:
    elapsed_ms: float
    poll_count: int
    status: dict[str, Any]


@dataclass
class RequestMetric:
    scenario: str
    engine: str
    workload: str
    data_source: str
    token_pair_label: str
    max_input_tokens: int
    max_tokens: int
    max_model_len: int | None
    phase: str
    iteration: int
    request_index: int
    prompt_id: str
    input_tokens: int
    output_tokens: int | None
    latency_ms: float
    ttft_ms: float | None
    ok: int
    error: str
    tpot_ms: float | None = None
    visible_ttft_ms: float | None = None
    engine_prompt_tokens: int | None = None
    completion_tokens_source: str = "unavailable"
    finish_reason: str | None = None
    input_trace_sha256: str = ""
    started_at_unix_ns: int | None = None
    finished_at_unix_ns: int | None = None
    input_preparation: str = "unmodified"
    source_text_tokens: int | None = None
    retained_text_tokens: int | None = None
    previous_request_shared_tokens: int | None = None
    chunk_aligned_shared_tokens: int | None = None
    history_turns: int | None = None
    source_round_index: int | None = None
    input_validation_error: bool = False
    local_input_tokens: int | None = None
    request_sha256: str = ""
    server_token_sha256: str = ""
    request_body_sha256: str = ""

    policy_optimizations: bool = False
    input_group_id: str = ""
    workset_role: str = "session"
    source_query_index: int | None = None
    engine_request_id: str | None = None


@dataclass
class IterationMetric:
    scenario: str
    engine: str
    workload: str
    data_source: str
    tlrc_enabled: int
    token_pair_label: str
    max_input_tokens: int
    max_tokens: int
    max_model_len: int | None
    phase: str
    storage_mode: str
    storage_metric_scope: str
    iteration: int
    request_count: int
    ok_count: int
    failed_count: int
    total_input_tokens: int
    total_output_tokens: int | None
    wall_ms: float
    storage_settle_ms: float | None
    storage_settle_poll_count: int | None
    committed_request_count: int | None
    committed_wall_ms: float | None
    committed_request_throughput_rps: float | None
    mean_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    mean_ttft_ms: float | None
    request_throughput_rps: float | None
    input_throughput_tokens_s: float | None
    output_throughput_tokens_s: float | None
    lmcache_l1_used_bytes: int | float | None
    lmcache_l1_total_bytes: int | float | None
    lmcache_l1_object_count: int | float | None
    lmcache_l1_write_locked_count: int | float | None
    lmcache_l1_read_locked_count: int | float | None
    lmcache_l1_temporary_count: int | float | None
    lmcache_store_pending_keys_count: int | float | None
    lmcache_store_inflight_tasks: int | float | None
    lmcache_prefetch_submission_queue_size: int | float | None
    lmcache_prefetch_pending_queue_size: int | float | None
    lmcache_prefetch_inflight_requests: int | float | None
    lmcache_tlrc_encode_attempts: int | float | None
    lmcache_tlrc_encode_successes: int | float | None
    lmcache_tlrc_encode_errors: int | float | None
    lmcache_tlrc_store_submitted_objects: int | float | None
    lmcache_tlrc_store_rejected_objects: int | float | None
    lmcache_tlrc_store_copy_errors: int | float | None
    lmcache_tlrc_store_raw_bytes: int | float | None
    lmcache_tlrc_store_blob_bytes: int | float | None
    lmcache_tlrc_encode_ms: int | float | None
    lmcache_tlrc_decode_attempts: int | float | None
    lmcache_tlrc_decode_successes: int | float | None
    lmcache_tlrc_decode_errors: int | float | None
    lmcache_tlrc_decode_raw_bytes: int | float | None
    lmcache_tlrc_decode_blob_bytes: int | float | None
    lmcache_tlrc_restore_ms: int | float | None
    lmcache_tlrc_compression_ratio: int | float | None
    lmcache_tlrc_encode_attempts_delta: int | float | None
    lmcache_tlrc_encode_successes_delta: int | float | None
    lmcache_tlrc_encode_errors_delta: int | float | None
    lmcache_tlrc_store_submitted_objects_delta: int | float | None
    lmcache_tlrc_store_rejected_objects_delta: int | float | None
    lmcache_tlrc_store_copy_errors_delta: int | float | None
    lmcache_tlrc_store_raw_bytes_delta: int | float | None
    lmcache_tlrc_store_blob_bytes_delta: int | float | None
    lmcache_tlrc_encode_ms_delta: int | float | None
    lmcache_tlrc_decode_attempts_delta: int | float | None
    lmcache_tlrc_decode_successes_delta: int | float | None
    lmcache_tlrc_decode_errors_delta: int | float | None
    lmcache_tlrc_decode_raw_bytes_delta: int | float | None
    lmcache_tlrc_decode_blob_bytes_delta: int | float | None
    lmcache_tlrc_restore_ms_delta: int | float | None
    l2_disk_bytes: int | None
    engine_rss_bytes: int | None
    notes: str
    lmcache_chunk_tokens: int | None = None
    gpu_prefix_queried_tokens_delta: float | None = None
    gpu_prefix_hit_tokens_delta: float | None = None
    gpu_prefix_hit_rate: float | None = None
    connector_prefix_queried_tokens_delta: float | None = None
    connector_prefix_hit_tokens_delta: float | None = None
    connector_prefix_hit_rate: float | None = None
    p50_ttft_ms: float | None = None
    p95_ttft_ms: float | None = None
    p99_ttft_ms: float | None = None
    p50_tpot_ms: float | None = None
    p95_tpot_ms: float | None = None
    p99_tpot_ms: float | None = None
    p99_latency_ms: float | None = None
    lookup_requested_tokens_delta: float | None = None
    lookup_l1_hit_tokens_delta: float | None = None
    lookup_l2_hit_tokens_delta: float | None = None
    lookup_token_hit_rate: float | None = None

    policy_optimizations: bool = False
    request_store_wait_ms: float | None = None
    request_store_completion: str = "unverified"


class ManagedProcess:
    def __init__(
        self, name: str, cmd: Sequence[str], env: dict[str, str], log_path: Path,
        *, shutdown_timeout_s: float = 360.0,
    ):
        if not math.isfinite(shutdown_timeout_s) or shutdown_timeout_s <= 0:
            raise ValueError("shutdown_timeout_s must be finite and positive")
        self.name = name
        self.cmd = list(cmd)
        self.env = dict(env)
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any | None = None
        self._stopped = False
        self.shutdown_timeout_s = shutdown_timeout_s
        self.stop_report: dict[str, Any] = {}

    def start(self) -> None:
        self._stopped = False
        self.stop_report = {}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        self._log_fh.write("$ " + " ".join(self.cmd) + "\n\n")
        self._log_fh.flush()
        kwargs: dict[str, Any] = {
            "stdout": self._log_fh,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "env": self.env,
            "cwd": str(PROJECT_ROOT),
        }
        if os.name != "nt":
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen(self.cmd, **kwargs)

    @property
    def pid(self) -> int | None:
        return None if self.proc is None else self.proc.pid

    def poll(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def log_tail(self, max_lines: int = 80) -> str:
        if self._log_fh is not None:
            self._log_fh.flush()
        if not self.log_path.exists():
            return ""
        try:
            lines = self.log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-max_lines:])

    def _group_active(self) -> bool:
        """Check the isolated POSIX group, including children of an exited leader."""
        proc = self.proc
        if proc is None or os.name == "nt":
            return False
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return False
        if sys.platform.startswith("linux"):
            # An orphan zombie cannot write files and may await container PID 1.
            # Do not mistake it for a live server or wait forever for its reaper.
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    fields = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except PermissionError:
                    return True
                if int(fields[2]) == proc.pid and fields[0] not in ("Z", "X"):
                    return True
            return False
        return True

    def _signal_tree(self, action: Literal["terminate", "kill"]) -> None:
        proc = self.proc
        if proc is None:
            return
        if action not in ("terminate", "kill"):
            raise ValueError(f"Unsupported process action: {action}")
        group_signalled = False
        if os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL if action == "kill" else signal.SIGTERM)
                group_signalled = True
            except ProcessLookupError:
                pass
        if proc.poll() is None and (action == "kill" or not group_signalled):
            # Also target the owned leader directly: a missing/changed group is
            # not proof that the Popen process has exited.
            try:
                if action == "kill":
                    proc.kill()
                else:
                    proc.terminate()
            except ProcessLookupError:
                pass

    def _wait_stopped(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            parent_stopped = self.proc is None or self.proc.poll() is not None
            if parent_stopped and not self._group_active():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.05, remaining))

    def stop(
        self, timeout_s: float | None = None, *,
        terminate_timeout_s: float = 20.0, kill_timeout_s: float = 20.0,
    ) -> None:
        timeout_s = self.shutdown_timeout_s if timeout_s is None else timeout_s
        if any(not math.isfinite(value) or value <= 0
               for value in (timeout_s, terminate_timeout_s, kill_timeout_s)):
            raise ValueError("Process shutdown timeouts must be finite and positive")
        try:
            if self._stopped:
                return
            self.stop_report = {
                "phases": [], "forced_escalation": False, "stopped": False,
            }
            if self.proc is None:
                self.stop_report.update(stopped=True, returncode=None)
                self._stopped = True
                return
            # The service leader owns its connector and child-process teardown.
            # Signalling the group here would interrupt that coordination.
            phases = (
                ("leader_terminate", timeout_s),
                ("group_terminate", terminate_timeout_s),
                ("group_kill", kill_timeout_s),
            )
            for phase, budget in phases:
                if self._wait_stopped(0):
                    break
                started = time.monotonic()
                if phase == "leader_terminate":
                    if self.proc.poll() is None:
                        try:
                            self.proc.terminate()
                        except ProcessLookupError:
                            pass
                else:
                    self.stop_report["forced_escalation"] = True
                    self._signal_tree("kill" if phase == "group_kill" else "terminate")
                stopped = self._wait_stopped(budget)
                self.stop_report["phases"].append({
                    "action": phase, "timeout_s": budget,
                    "elapsed_s": time.monotonic() - started, "stopped": stopped,
                })
                if stopped:
                    break
            if not self._wait_stopped(0):
                raise RuntimeError(
                    f"{self.name} process tree (pid={self.proc.pid}) is still active "
                    f"after leader terminate ({timeout_s}s), group terminate "
                    f"({terminate_timeout_s}s) and kill ({kill_timeout_s}s)"
                )
            self._stopped = True
        finally:
            if self.stop_report:
                self.stop_report["stopped"] = self._stopped
                self.stop_report["returncode"] = self.poll()
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                finally:
                    self._log_fh = None


def stop_serving_processes(
    processes: Sequence[tuple[str, ManagedProcess | None]],
    *, before_lmcache_stop: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Stop producers before LMCache; retain the service if safe drain is unknown."""
    records: list[dict[str, Any]] = []
    seen: set[int] = set()
    # Keep the dependency order explicit even if the caller's list changes.
    ordered = sorted(reversed(processes), key=lambda item: item[0] == "lmcache")
    for name, process in ordered:
        if process is None or id(process) in seen:
            continue
        seen.add(id(process))
        record = {"name": name, "pid": getattr(process, "pid", None), "stopped": False}
        if name == "lmcache" and any(not item["stopped"] for item in records):
            record.update(
                action="retained", error_type="ProducerStillActive",
                error="LMCache retained because an engine process tree is still active",
            )
            records.append(record)
            continue
        try:
            if (name == "lmcache" and before_lmcache_stop is not None
                    and process.pid is not None and process.poll() is None):
                try:
                    before_lmcache_stop()
                except Exception as error:
                    record.update(
                        action="retained", error_type=type(error).__name__,
                        error=f"LMCache retained because post-engine drain was not confirmed: {error}",
                    )
                    records.append(record)
                    continue
            process.stop()
            record["stopped"] = True
        except Exception as error:
            record.update(error_type=type(error).__name__, error=str(error))
        if getattr(process, "stop_report", None):
            record["shutdown"] = process.stop_report
        records.append(record)
    return {"processes": records, "processes_stopped": all(r["stopped"] for r in records)}


def positive_int(value: str) -> int:
    out = int(value)
    if out <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return out


def nonnegative_int(value: str) -> int:
    out = int(value)
    if out < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return out


def positive_float(value: str) -> float:
    out = float(value)
    if out <= 0.0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return out


def path_for_record(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def sanitize_path_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "default"


def default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def model_output_path(model_name: str) -> Path:
    parts = [
        sanitize_path_token(part)
        for part in str(model_name).replace("\\", "/").split("/")
        if part
    ]
    return Path(*parts) if parts else Path("model")


def default_output_dir(model_name: str, run_id: str, engine: str) -> Path:
    return (
        PROJECT_ROOT
        / "BM_results"
        / "LMCache_e2e"
        / "direct"
        / model_output_path(model_name)
        / engine
        / run_id
    ).resolve()


def model_download_message(model_name: str, model_dir: Path) -> str:
    return (
        f"Model directory does not exist: {model_dir}\n"
        "Download it first from the workspace root, for example:\n"
        f"  hf download {model_name} --local-dir model/{model_name}\n"
        "If Hugging Face is unreachable, use:\n"
        f"  HF_ENDPOINT=https://hf-mirror.com hf download {model_name} "
        f"--local-dir model/{model_name}"
    )


def resolve_model_dir(model_root: Path, model_name: str) -> Path:
    model_dir = (model_root / Path(model_name)).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(model_download_message(model_name, model_dir))
    if not model_dir.is_dir():
        raise NotADirectoryError(f"Model path is not a directory: {model_dir}")
    return model_dir


def infer_model_context_limit(model_dir: Path) -> int | None:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(config, dict):
        return None

    def valid_int(value: Any) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        if value <= 0 or value >= 1_000_000_000:
            return None
        return value

    scopes: list[dict[str, Any]] = [config]
    for key in ("text_config", "llm_config"):
        nested = config.get(key)
        if isinstance(nested, dict):
            scopes.append(nested)

    for key in MODEL_CONTEXT_LIMIT_KEYS:
        values = [valid_int(scope.get(key)) for scope in scopes]
        candidates = [value for value in values if value is not None]
        if candidates:
            return max(candidates)
    return None


def parse_token_pairs(specs: Sequence[str] | None) -> list[TokenPair]:
    text = " ".join(specs or DEFAULT_TOKEN_PAIR_SPECS)
    pairs: list[TokenPair] = []
    pos = 0
    for match in TOKEN_PAIR_PATTERN.finditer(text):
        between = text[pos : match.start()]
        if between.strip(" ,;"):
            raise ValueError(
                "Invalid --token-pairs syntax near "
                f"{between!r}; expected values like '(32768,512),(8192,256)'."
            )
        max_input_tokens = int(match.group(1))
        max_tokens = int(match.group(2))
        if max_input_tokens <= 0 or max_tokens <= 0:
            raise ValueError(
                f"Invalid --token-pairs entry ({max_input_tokens},{max_tokens}); "
                "both values must be positive."
            )
        label = f"in{max_input_tokens}_out{max_tokens}"
        pairs.append(
            TokenPair(
                label=label,
                max_input_tokens=max_input_tokens,
                max_tokens=max_tokens,
            )
        )
        pos = match.end()
    trailing = text[pos:]
    if trailing.strip(" ,;"):
        raise ValueError(
            "Invalid --token-pairs trailing text "
            f"{trailing!r}; expected values like '(32768,512),(8192,256)'."
        )
    if not pairs:
        raise ValueError("--token-pairs must contain at least one '(input,output)' pair")
    seen: set[str] = set()
    for pair in pairs:
        if pair.label in seen:
            raise ValueError(f"Duplicate --token-pairs entry: {pair.label}")
        seen.add(pair.label)
    return pairs


def resolve_model_length_budget(args: argparse.Namespace, model_dir: Path) -> None:
    context_flag = "--max-model-len" if args.engine == "vllm" else "--context-length"
    context_limit = infer_model_context_limit(model_dir)
    context_limit = min(context_limit, args.context_window_limit) if context_limit is not None else args.context_window_limit
    chat_margin = int(args.chat_template_margin_tokens)
    prepared_peak = getattr(args, "prepared_input_peak_tokens", args.max_input_tokens)
    if args.max_model_len is None:
        requested = prepared_peak + max(
            int(args.max_tokens), AUTO_MODEL_LEN_MARGIN_TOKENS
        ) + chat_margin
        if context_limit is not None:
            requested = min(requested, context_limit)
        args.max_model_len = requested
        print(
            f"[config] auto {context_flag}="
            f"{args.max_model_len} from token pair {args.token_pair_label} "
            f"({args.max_input_tokens},{args.max_tokens}); "
            f"pass {context_flag} explicitly to override."
        )

    max_input_allowed = int(args.max_model_len) - int(args.max_tokens) - chat_margin
    if max_input_allowed <= 0:
        raise ValueError(
            f"{context_flag} must leave room for output tokens and chat-template "
            f"margin: max_model_len={args.max_model_len}, "
            f"max_tokens={args.max_tokens}, margin={chat_margin}"
        )
    if prepared_peak > max_input_allowed:
        raise ValueError(
            f"Token pair {args.token_pair_label} ({args.max_input_tokens},"
            f"{args.max_tokens}) leaves no chat-template margin under "
            f"{context_flag}={args.max_model_len}. Use input <= {max_input_allowed}, "
            "lower output tokens, lower --chat-template-margin-tokens, or pass a "
            f"larger {context_flag} if the model supports it."
        )


def make_token_pair_args(
    args: argparse.Namespace, token_pair: TokenPair
) -> argparse.Namespace:
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.token_pair_label = token_pair.label
    runtime_args.max_input_tokens = token_pair.max_input_tokens
    runtime_args.max_tokens = token_pair.max_tokens
    runtime_args.max_model_len = args.max_model_len
    return runtime_args


def resolve_prepared_length_budget(args: argparse.Namespace, model_dir: Path, records: Sequence[PromptRecord]) -> None:
    if not records:
        raise ValueError("Cannot size a serving window without prepared requests")
    args.selection_input_cap_tokens = args.max_input_tokens
    peak = max(record.input_tokens for record in records)
    if peak > args.selection_input_cap_tokens:
        raise ValueError("Prepared request exceeds the selection input ceiling")
    # The declared budget and output path stay stable across serving scenarios.
    # The engine validates the actual peak after its renderer is available.
    args.prepared_input_peak_tokens = peak
    resolve_model_length_budget(args, model_dir)
    if args.max_model_len > args.context_window_limit:
        raise ValueError("Explicit max-model-len exceeds context-window-limit")


def manifest_arg_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, TokenPair):
        return asdict(value)
    if isinstance(value, list):
        return [manifest_arg_value(item) for item in value]
    if isinstance(value, tuple):
        return [manifest_arg_value(item) for item in value]
    return value


def prompt_record_for_trace(prompt: PromptRecord) -> dict[str, Any]:
    return {field.name: getattr(prompt, field.name) for field in fields(PromptRecord)
            if field.name != "prepared_request"}


def prompt_record_for_manifest(prompt: PromptRecord) -> dict[str, Any]:
    payload = prompt_record_for_trace(prompt)
    payload["prompt"] = ""
    payload["messages"] = [
        {"role": message.get("role", ""), "content": ""}
        for message in prompt.messages
    ]
    return payload


def dataset_download_message(dataset_repo: str, dataset_dir: Path) -> str:
    local_dir = path_for_record(dataset_dir)
    return (
        f"Dataset directory does not exist: {dataset_dir}\n"
        "Download it first from the workspace root, for example:\n"
        f"  hf download {dataset_repo} --repo-type dataset "
        f"--local-dir {local_dir}\n"
        "If Hugging Face is unreachable, use:\n"
        f"  HF_ENDPOINT=https://hf-mirror.com hf download {dataset_repo} "
        f"--repo-type dataset --local-dir {local_dir}"
    )


def dataset_repo_path(dataset_root: Path, dataset_repo: str) -> Path:
    parts = [
        sanitize_path_token(part)
        for part in str(dataset_repo).replace("\\", "/").split("/")
        if part
    ]
    if not parts:
        raise ValueError(f"Invalid dataset repo: {dataset_repo!r}")
    return (dataset_root / Path(*parts)).resolve()


def resolve_dataset_dir(dataset_root: Path, dataset_repo: str) -> Path:
    dataset_dir = dataset_repo_path(dataset_root, dataset_repo)
    if not dataset_dir.exists():
        raise FileNotFoundError(dataset_download_message(dataset_repo, dataset_dir))
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")
    return dataset_dir


def local_data_files(dataset_dir: Path, split: str) -> tuple[str, list[str]] | None:
    def usable(path: Path) -> bool:
        return path.name.lower() not in DATASET_METADATA_FILENAMES

    candidates = [
        ("parquet", sorted(dataset_dir.rglob("*.parquet"))),
        (
            "json",
            [
                path
                for path in sorted(dataset_dir.rglob("*.jsonl"))
                + sorted(dataset_dir.rglob("*.json"))
                if usable(path)
            ],
        ),
        ("csv", [path for path in sorted(dataset_dir.rglob("*.csv")) if usable(path)]),
    ]
    split_lower = split.lower()
    for builder, files in candidates:
        if not files:
            continue
        split_files = [
            path
            for path in files
            if split_lower in path.stem.lower() or split_lower in path.parent.name.lower()
        ]
        selected = split_files or files
        return builder, [str(path) for path in selected]
    return None


def load_local_json_dataset(dataset_dir: Path, split: str) -> list[dict[str, Any]] | None:
    data_files = local_data_files(dataset_dir, split)
    if data_files is None:
        return None
    builder, files = data_files
    if builder != "json":
        return None

    rows: list[dict[str, Any]] = []
    for file_name in files:
        path = Path(file_name)
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    payload = json.loads(line)
                    rows.append(payload if isinstance(payload, dict) else {"value": payload})
            continue

        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            for item in payload:
                rows.append(item if isinstance(item, dict) else {"value": item})
        elif isinstance(payload, dict):
            candidate = payload.get(split)
            if isinstance(candidate, list):
                for item in candidate:
                    rows.append(item if isinstance(item, dict) else {"value": item})
            else:
                rows.append(payload)
    return rows


def load_local_dataset(dataset_dir: Path, dataset_config: str | None, split: str) -> Any:
    if dataset_config is None:
        json_rows = load_local_json_dataset(dataset_dir, str(split))
        if json_rows is not None:
            return json_rows

    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing Python dependency: datasets. Install it first, for example: pip install datasets"
        ) from exc

    try:
        return load_dataset(
            str(dataset_dir),
            name=None if dataset_config is None else str(dataset_config),
            split=str(split),
        )
    except Exception as first_exc:
        data_files = local_data_files(dataset_dir, str(split))
        if data_files is None:
            raise RuntimeError(
                f"Could not load local dataset from {dataset_dir}; "
                "no parquet/json/jsonl/csv files were found."
            ) from first_exc
        builder, files = data_files
        try:
            return load_dataset(builder, data_files={str(split): files}, split=str(split))
        except Exception as second_exc:
            raise RuntimeError(
                f"Could not load local dataset from {dataset_dir} with datasets.load_dataset()."
            ) from second_exc


def discover_scbench_configs(dataset_dir: Path) -> list[str]:
    """Return SCBench HF config names from a local dataset checkout."""
    try:
        from datasets import load_dataset_builder
    except Exception:
        return list(DEFAULT_SCBENCH_CONFIGS)

    try:
        builder = load_dataset_builder(str(dataset_dir))
        if builder.builder_configs:
            return list(builder.builder_configs.keys())
    except Exception:
        pass

    configs = [
        child.name
        for child in sorted(dataset_dir.iterdir())
        if child.is_dir() and child.name.startswith("scbench_")
    ]
    if configs:
        return configs
    return list(DEFAULT_SCBENCH_CONFIGS)


def _load_scbench_config_dataset(
    dataset_dir: Path,
    config_name: str,
    split: str,
) -> Any:
    from datasets import load_dataset

    errors: list[str] = []
    for candidate in (split, DEFAULT_SCBENCH_SPLIT, "train", "validation"):
        if not candidate:
            continue
        try:
            return load_dataset(str(dataset_dir), config_name, split=candidate)
        except Exception as exc:
            errors.append(f"{config_name}@{candidate}: {exc}")
    joined = "; ".join(errors[:3])
    if len(errors) > 3:
        joined += f" (+{len(errors) - 3} more)"
    raise RuntimeError(
        f"Could not load SCBench config {config_name} from {dataset_dir}. {joined}"
    )


def iter_scbench_rows(
    dataset_dir: Path,
    *,
    dataset_config: str | None,
    dataset_split: str,
    task_filter: set[str],
) -> Any:
    """Yield SCBench rows config-by-config; never merge incompatible parquet schemas."""
    if dataset_config:
        config_names = [dataset_config]
    elif task_filter:
        config_names = sorted(task_filter)
    else:
        config_names = discover_scbench_configs(dataset_dir)

    loaded_configs = 0
    row_count = 0
    for config_name in config_names:
        if task_filter and config_name not in task_filter:
            continue
        dataset = _load_scbench_config_dataset(dataset_dir, config_name, dataset_split)
        loaded_configs += 1
        for row in dataset:
            row_dict = dict(row) if isinstance(row, dict) else dict(row)
            row_dict.setdefault("task", config_name)
            row_count += 1
            yield row_dict
    if loaded_configs == 0 or row_count == 0:
        raise RuntimeError(
            "No SCBench rows were loaded. Check --dataset-config/--scbench-task-filter "
            f"and that {dataset_dir} contains HF configs such as scbench_qa_eng."
        )


def row_text_value(row: Any, keys: Sequence[str]) -> str:
    if not isinstance(row, dict):
        try:
            row = dict(row)
        except Exception:
            return str(row)

    chunks: list[str] = []
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            chunks.append(value.strip())
        elif isinstance(value, list):
            text_items = [str(item).strip() for item in value if str(item).strip()]
            if text_items:
                chunks.append("\n".join(text_items))
    if chunks:
        return "\n\n".join(chunks)

    fallback: list[str] = []
    for key, value in row.items():
        if isinstance(value, str) and value.strip():
            fallback.append(f"{key}: {value.strip()}")
    if fallback:
        return "\n\n".join(fallback)
    return json.dumps(row, ensure_ascii=False)


def truncate_prompt(tokenizer: Any, text: str, max_tokens: int | None) -> tuple[str, int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if max_tokens is not None and len(encoded) > max_tokens:
        encoded = encoded[:max_tokens]
        text = tokenizer.decode(encoded, skip_special_tokens=True)
    return text, len(encoded)


def messages_to_text(messages: Sequence[dict[str, str]]) -> str:
    return "\n".join(
        f"{message.get('role', 'user')}: {message.get('content', '')}" for message in messages
    )


def chat_token_ids(tokenizer: Any, messages: Sequence[dict[str, str]], limit: int | None = None) -> list[int]:
    # Transformers 5 defaults to BatchEncoding, whose len() counts fields, not tokens.
    bounded = {} if limit is None else {"truncation": True, "max_length": limit}
    return tokenizer.apply_chat_template(list(messages), tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False, **bounded)


def count_messages_tokens(tokenizer: Any, messages: Sequence[dict[str, str]]) -> int:
    return len(chat_token_ids(tokenizer, messages))


def synthetic_text_for_tokens(tokenizer: Any, target_tokens: int, seed_text: str) -> str:
    if target_tokens <= 0:
        return ""
    unit = (
        f"{seed_text} This synthetic benchmark passage is deterministic, "
        "content-rich enough for tokenization, and intentionally repetitive. "
    )
    unit_ids = tokenizer.encode(unit, add_special_tokens=False)
    if not unit_ids:
        unit = "benchmark token "
        unit_ids = tokenizer.encode(unit, add_special_tokens=False)
    if not unit_ids:
        raise RuntimeError("Tokenizer produced no tokens for synthetic benchmark text")
    repeats = target_tokens // len(unit_ids) + 2
    # Repeating isolated token IDs changes token boundaries after decode and
    # re-encode. Tokenize the repeated text first, then take a checked prefix.
    text = unit * repeats
    actual = len(tokenizer.encode(text, add_special_tokens=False))
    while actual < target_tokens:
        repeats = max(repeats + 1, (repeats * target_tokens + max(actual, 1) - 1) // max(actual, 1) + 1)
        text = unit * repeats
        actual = len(tokenizer.encode(text, add_special_tokens=False))
    fitted, _, _ = fit_text_prefix(
        tokenizer, text, target_tokens,
        lambda candidate: len(tokenizer.encode(candidate, add_special_tokens=False)) <= target_tokens)
    return fitted


def fit_messages_to_max_input(
    tokenizer: Any, messages: Sequence[dict[str, str]], max_input_tokens: int
) -> tuple[list[dict[str, str]], int]:
    fitted = [dict(message) for message in messages]
    while count_messages_tokens(tokenizer, fitted) > max_input_tokens:
        first = 1 if fitted and fitted[0].get("role") == "system" else 0
        if len(fitted) - first >= 3 and fitted[first]["role"] == "user" and fitted[first + 1]["role"] == "assistant":
            del fitted[first:first + 2]
            continue
        encoded = [tokenizer.encode(message.get("content", ""), add_special_tokens=False) for message in fitted]
        index = max(range(len(encoded)), key=lambda i: len(encoded[i]))
        tokens = encoded[index]
        if not tokens:
            raise ValueError("Input budget is smaller than the model's empty chat template")
        lo, hi, best = 0, len(tokens) - 1, ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = tokenizer.decode(tokens[:mid], skip_special_tokens=True)
            fitted[index]["content"] = candidate
            if count_messages_tokens(tokenizer, fitted) <= max_input_tokens:
                best, lo = candidate, mid + 1
            else:
                hi = mid - 1
        fitted[index]["content"] = best
    return fitted, count_messages_tokens(tokenizer, fitted)


def make_single_user_prompt_record(
    *,
    prompt_id: str,
    dataset_row_index: int,
    dataset_config: str,
    dataset_split: str,
    prompt: str,
    input_tokens: int,
) -> PromptRecord:
    return PromptRecord(
        prompt_id=prompt_id,
        dataset_row_index=dataset_row_index,
        dataset_config=dataset_config,
        dataset_split=dataset_split,
        prompt=prompt,
        messages=[{"role": "user", "content": prompt}],
        input_tokens=input_tokens,
    )



def normalize_role(role: str) -> str:
    role_l = str(role or "").strip().lower()
    if role_l in {"human", "user", "prompter", "问", "客户"}:
        return "user"
    if role_l in {"gpt", "assistant", "bot", "model", "chatgpt", "答"}:
        return "assistant"
    if role_l in {"system", "instruction"}:
        return "system"
    return "user" if not role_l else role_l


def normalize_message(value: Any) -> dict[str, str] | None:
    if isinstance(value, str):
        text = value.strip()
        return {"role": "user", "content": text} if text else None
    if not isinstance(value, Mapping):
        return None
    role = normalize_role(
        str(
            value.get("role")
            or value.get("from")
            or value.get("speaker")
            or value.get("author")
            or "user"
        )
    )
    content = value.get("content")
    if content is None:
        content = value.get("value")
    if content is None:
        content = value.get("text")
    if content is None:
        content = value.get("message")
    text = str(content or "").strip()
    if not text:
        return None
    return {"role": role, "content": text}


def normalize_messages(values: Any) -> tuple[dict[str, str], ...]:
    if not isinstance(values, list):
        return ()
    out: list[dict[str, str]] = []
    for item in values:
        msg = normalize_message(item)
        if msg is not None:
            out.append(msg)
    return tuple(out)


def row_first_text(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            pieces = [str(item).strip() for item in value if str(item).strip()]
            if pieces:
                return "\n".join(pieces)
    return ""


def extract_scbench_queries(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Use actual questions/options, never task labels or reference answers."""
    turns = row.get("multi_turns")
    if not isinstance(turns, list):
        turns = row.get("queries") or row.get("questions") or []
    if not turns:
        turns = [row]
    queries: list[str] = []
    for turn in turns:
        if isinstance(turn, str):
            question = turn.strip()
        elif isinstance(turn, Mapping):
            question = row_first_text(turn, ("input", "question", "query", "prompt"))
            # A top-level input can be the context in some SCBench tasks.
            if turn is row:
                question = row_first_text(turn, ("question", "query", "prompt"))
            options = turn.get("options") or turn.get("choices")
            if question and isinstance(options, list):
                question += "\nChoices:\n" + "\n".join(
                    f"{chr(65 + i)}. {option}" for i, option in enumerate(options))
            elif question and isinstance(options, Mapping):
                question += "\nChoices:\n" + "\n".join(
                    f"{label}. {option}" for label, option in options.items())
        else:
            continue
        if question and question not in queries:
            queries.append(question)
    return tuple(queries)


def scbench_context_text(config_name: str, row_dict: Mapping[str, Any]) -> str:
    """Extract shared context for SCBench rows, including task-specific shapes."""
    if config_name == "scbench_vt":
        value = row_dict.get("input")
        if isinstance(value, str) and value.strip():
            return value.strip()
    context = row_dict.get("context")
    if config_name == "scbench_mf":
        if isinstance(context, list):
            numbers = " ".join(str(item) for item in context)
        elif isinstance(context, str) and context.strip():
            numbers = context.strip()
        else:
            numbers = ""
        prefix = ""
        multi_turns = row_dict.get("multi_turns")
        if isinstance(multi_turns, list) and multi_turns:
            first_turn = multi_turns[0]
            if isinstance(first_turn, Mapping):
                turn_input = first_turn.get("input")
                if isinstance(turn_input, str) and turn_input.strip():
                    prefix = turn_input.strip()
        parts = [part for part in (prefix, numbers) if part]
        return "\n\n".join(parts)
    if isinstance(context, str) and context.strip():
        return context.strip()
    if isinstance(context, list):
        pieces = [str(item).strip() for item in context if str(item).strip()]
        if pieces:
            return "\n".join(pieces)
    return ""


def longbench_choice_value(row_dict: Mapping[str, Any], letter: str) -> str:
    for key in (f"choice_{letter}", f"choice_{letter.upper()}", letter, letter.upper()):
        value = row_dict.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    choices = row_dict.get("choices") or row_dict.get("options")
    if isinstance(choices, Mapping):
        value = choices.get(letter) or choices.get(letter.upper())
        return str(value or "").strip()
    if isinstance(choices, list):
        idx = "abcd".index(letter.lower())
        if idx < len(choices):
            return str(choices[idx] or "").strip()
    return ""


def resolve_dataset_repo_for_source(args: argparse.Namespace) -> str:
    if getattr(args, "dataset_repo_explicit", False):
        return args.dataset_repo
    if args.data_source == "scbench":
        return DEFAULT_SCBENCH_REPO
    if args.data_source == "longbench":
        return DEFAULT_DATASET_REPO
    return args.dataset_repo


def resolve_optional_dataset_path(
    args: argparse.Namespace,
    *,
    default_relative_path: Path | None = None,
) -> Path | None:
    raw = getattr(args, "dataset_path", None)
    if raw:
        return resolve_workspace_path(raw)
    if default_relative_path:
        candidate = args.dataset_root / default_relative_path
        if candidate.exists():
            return candidate.resolve()
    return None


def ordered_dataset_rows(args: argparse.Namespace, dataset: Any, label: str) -> Any:
    indices = list(range(args.row_offset, len(dataset)))
    if not args.disable_dataset_shuffle:
        random.Random(f"{args.seed}:{label}").shuffle(indices)
    for index in indices:
        row = dataset[index]
        if isinstance(row, Mapping):
            yield index, dict(row)


def source_content_digest(args: argparse.Namespace, source: SourceText) -> str:
    # Questions and later reference answers must not make duplicated reusable
    # context look like additional cache pressure.
    content = (json.dumps(sharegpt_tail_requests(args, source.conversation)[0],
                          ensure_ascii=False, sort_keys=True, separators=(",", ":"))
               if args.data_source == "sharegpt" else source.text)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def select_workset_prefix(
    args: argparse.Namespace, sources: Sequence[SourceText], minimum: int,
    label: str,
) -> list[SourceText]:
    target = args.workset_min_tokens
    total = 0
    for count, source in enumerate(sources, 1):
        total += int(source.retained_text_tokens or 0)
        if count >= minimum and total >= target:
            return list(sources[:count])
    raise ValueError(
        f"{label}: {len(sources)} distinct valid sources provide {total} reusable "
        f"tokens; need at least {minimum} sources and {target} tokens within "
        f"workset-max-sources={args.workset_max_sources}. Prepare a different "
        "fixed workload; runtime selection does not resize it.")


def rank_document_sources(
    args: argparse.Namespace, tokenizer: Any, candidates: Any, count: int, label: str
) -> list[SourceText]:
    if count < 1:
        raise ValueError(f"{label}: workset-max-sources does not allow a candidate for every requested task")
    selected = []
    scanned = 0
    seen_ids, seen_content = set(), set()
    synthetic = args.data_source == "synthetic"
    shortest_per_task = args.data_source == "scbench"
    target = args.longbench_target_tokens if args.data_source == "longbench" else None

    def order(source: SourceText) -> tuple:
        size = source.original_text_tokens
        return (abs(size - target), size, source.source_id) if target is not None else (size, source.source_id)

    for source in candidates:
        scanned += 1
        if scanned % 50 == 0:
            print(f"[selection] {label}: scanned={scanned}, candidates={len(selected)}", flush=True)
        if source.source_id in seen_ids:
            continue
        digest = source_content_digest(args, source)
        if digest in seen_content:
            continue
        if not synthetic:
            # A bounded body encoding eliminates candidates that cannot beat
            # the current ranking; retained candidates have exact lengths.
            bound = None if shortest_per_task else args.max_input_tokens
            if len(selected) == count:
                worst = selected[-1].original_text_tokens
                bound = worst if shortest_per_task else min(bound, target + abs(worst - target) if target is not None else worst)
            encoding_options = {} if bound is None else {"truncation": True, "max_length": bound + 1}
            ids = tokenizer.encode(source.text, add_special_tokens=False, **encoding_options)
            if not ids or (bound is not None and len(ids) > bound):
                continue
            source = replace(source, original_text_tokens=len(ids), retained_text_tokens=len(ids))
            if len(selected) == count and order(source) >= order(selected[-1]):
                continue
        prepared = source if shortest_per_task else prepare_ldqa_source(args, tokenizer, source)
        if prepared is None:
            continue
        seen_ids.add(source.source_id)
        seen_content.add(digest)
        selected.append(prepared)
        if synthetic and len(selected) == count:
            break
        selected.sort(key=order)
        del selected[count:]
    if shortest_per_task:
        prepared_sources = []
        retained_content = set()
        for source in selected:
            prepared = prepare_ldqa_source(args, tokenizer, source)
            if prepared is None:
                continue
            digest = source_content_digest(args, prepared)
            if digest not in retained_content:
                prepared_sources.append(prepared)
                retained_content.add(digest)
        selected = prepared_sources
    print(f"[selection] {label}: scanned={scanned}, distinct_candidates={len(selected)}", flush=True)
    return selected


def select_document_sources(
    args: argparse.Namespace, tokenizer: Any, candidates: Any, count: int, label: str
) -> list[SourceText]:
    limit = args.workset_max_sources if args.workset_min_tokens else count
    selected = rank_document_sources(args, tokenizer, candidates, limit, label)
    return select_workset_prefix(args, selected, count, label)


def load_scbench_source_texts(args: argparse.Namespace, tokenizer: Any) -> list[SourceText]:
    dataset_dir = resolve_dataset_dir(args.dataset_root, resolve_dataset_repo_for_source(args))
    configs = ([args.dataset_config] if args.dataset_config else
               list(dict.fromkeys(args.scbench_task_filter or DEFAULT_SCBENCH_TASKS)))
    quota_floor = args.scbench_samples_per_config
    if not args.workset_min_tokens and quota_floor and args.sample_limit > quota_floor * len(configs):
        raise ValueError("sample-limit exceeds SCBench task count x samples-per-config")
    # Even allocation across explicitly selected tasks, without borrowing a
    # missing task's quota from a different task.
    quotas = {name: args.sample_limit // len(configs) + (i < args.sample_limit % len(configs))
              for i, name in enumerate(configs)}
    if args.workset_min_tokens:
        minimum_quota = max(1, quota_floor, (args.sample_limit + len(configs) - 1) // len(configs))
        quotas = {name: minimum_quota for name in configs}
    texts = []
    pools: dict[str, list[SourceText]] = {}
    for config, quota in quotas.items():
        if not quota:
            continue
        dataset = _load_scbench_config_dataset(dataset_dir, config, args.dataset_split)

        def candidates():
            for index, row in ordered_dataset_rows(args, dataset, config):
                context = scbench_context_text(config, row)
                queries = extract_scbench_queries(row)
                if not context or not queries:
                    continue
                yield SourceText(
                    source_id=f"{config}_{row.get('id', row.get('_id', index))}",
                    row_index=index, text=context, task_config=config,
                    domain=str(row.get("category") or config),
                    sub_domain=str(row.get("sub_domain") or ""),
                    queries=queries, question=queries[0])

        if args.scbench_source_ids:
            if len(configs) != 1 or quota != len(args.scbench_source_ids):
                raise ValueError("Fixed SCBench IDs require one task and sample-limit equal to the ID count")
            requested = [f"{config}_{identity}" for identity in args.scbench_source_ids]
            found = {}
            for source in candidates():
                if source.source_id not in requested:
                    continue
                if source.source_id in found:
                    raise ValueError(f"Duplicate SCBench source ID: {source.source_id}")
                prepared = prepare_ldqa_source(args, tokenizer, source)
                if prepared is None:
                    raise ValueError(f"Fixed source cannot satisfy the preparation budget: {source.source_id}")
                found[source.source_id] = prepared
            if set(found) != set(requested):
                raise ValueError(f"Missing SCBench IDs: {sorted(set(requested) - set(found))}")
            texts.extend(found[name] for name in requested)
        else:
            limit = (args.workset_max_sources // len(configs)
                     if args.workset_min_tokens else quota)
            pools[config] = rank_document_sources(args, tokenizer, candidates(), limit, config)
    if not pools:
        return select_workset_prefix(args, texts, args.sample_limit, "SCBench fixed IDs")
    if not args.workset_min_tokens:
        for config, quota in quotas.items():
            selected = pools.get(config, [])[:quota]
            if len(selected) != quota:
                raise ValueError(f"SCBench {config}: only {len(selected)}/{quota} distinct valid sources")
            texts.extend(selected)
        return texts
    # Every task receives the same quota. Grow the frozen selection after a
    # single ranking scan, never by inspecting measured cache hits or capacity.
    maximum_quota = args.workset_max_sources // len(configs)
    for quota in range(minimum_quota, maximum_quota + 1):
        texts, identities, content = [], set(), set()
        for config in configs:
            selected = []
            for source in pools.get(config, []):
                digest = source_content_digest(args, source)
                if source.source_id in identities or digest in content:
                    continue
                selected.append(source)
                identities.add(source.source_id)
                content.add(digest)
                if len(selected) == quota:
                    break
            if len(selected) != quota:
                raise ValueError(
                    f"SCBench {config}: cannot supply {quota} unique sources per task; "
                    "the frozen workset cannot meet its token target with balanced tasks")
            texts.extend(selected)
        if sum(int(source.retained_text_tokens or 0) for source in texts) >= args.workset_min_tokens:
            return texts
    raise ValueError("SCBench balanced workset cannot reach its token target within workset-max-sources")


def sharegpt_complete_pairs(conversation: Sequence[dict[str, str]]) -> tuple[list[dict[str, str]], list[list[dict[str, str]]]]:
    messages = [dict(message) for message in conversation]
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    turns = messages[len(system):]
    if len(turns) % 2:
        raise ValueError("ShareGPT conversation has an incomplete user/assistant pair")
    pairs = [turns[i:i + 2] for i in range(0, len(turns), 2)]
    if any([m["role"] for m in pair] != ["user", "assistant"] for pair in pairs):
        raise ValueError("ShareGPT conversation is not an alternating user/assistant trace")
    return system, pairs


def load_sharegpt_source_texts(args: argparse.Namespace, tokenizer: Any) -> list[SourceText]:
    path = resolve_optional_dataset_path(args, default_relative_path=DEFAULT_SHAREGPT_RELATIVE_PATH)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Missing ShareGPT JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = next((payload[key] for key in ("data", "train", "conversations")
                        if isinstance(payload.get(key), list)), None)
    if not isinstance(payload, list):
        raise ValueError(f"Unsupported ShareGPT JSON shape: {path}")
    needed = max(args.sharegpt_min_turns, args.mrc_min_history_turns + args.mrc_rounds)
    count = args.mrc_session_count or args.sample_limit
    limit = args.workset_max_sources if args.workset_min_tokens else count
    ranked, pending = [], []
    seen_ids, seen_content = set(), set()

    def consume() -> None:
        if not pending:
            return
        # Batch CPU tokenization uses the tokenizer's native parallel encoder.
        # Rank the final measured input, not an unused final reference answer.
        encoded = tokenizer.apply_chat_template(
            [requests[-1] for _, requests in pending], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False, truncation=True,
            max_length=args.max_input_tokens + 1, tokenizer_kwargs={"return_attention_mask": False})
        for (source, requests), ids in zip(pending, encoded):
            score = len(ids)
            if not args.min_input_tokens <= score <= args.max_input_tokens:
                continue
            if len(ranked) == limit and (-score, source.source_id) >= (-ranked[-1][0], ranked[-1][1].source_id):
                continue
            digest = source_content_digest(args, source)
            if source.source_id in seen_ids or digest in seen_content:
                continue
            sizes = [len(chat_token_ids(tokenizer, messages, args.max_input_tokens + 1)) for messages in requests[:-1]]
            if any(size < args.min_input_tokens or size > args.max_input_tokens for size in sizes):
                continue
            first_tokens = sizes[0] if sizes else score
            source = replace(source, original_text_tokens=first_tokens, retained_text_tokens=first_tokens)
            seen_ids.add(source.source_id)
            seen_content.add(digest)
            ranked.append((score, source))
            ranked.sort(key=lambda item: (-item[0], item[1].source_id))
            del ranked[limit:]
        pending.clear()

    for scanned, (index, row) in enumerate(ordered_dataset_rows(args, payload, "sharegpt"), 1):
        if scanned % 5000 == 0:
            print(f"[selection] ShareGPT: scanned={scanned}, candidates={len(ranked)}", flush=True)
        conversation = normalize_messages(row.get("conversations") or row.get("conversation") or row.get("messages"))
        try:
            _, pairs = sharegpt_complete_pairs(conversation)
            if len(pairs) < needed:
                continue
            requests = sharegpt_tail_requests(args, conversation)
        except ValueError:
            continue
        source = SourceText(
            source_id=str(row.get("id") or row.get("conversation_id") or f"sharegpt{index:06d}"),
            row_index=index, text="", domain="sharegpt", conversation=conversation)
        pending.append((source, requests))
        if len(pending) == 32:
            consume()
    consume()
    selected = select_workset_prefix(args, [source for _, source in ranked], count, "ShareGPT")
    print(f"[selection] ShareGPT: selected={len(selected)}, "
          f"first_input_tokens={sum(source.retained_text_tokens for source in selected)}", flush=True)
    return selected


def load_longbench_source_texts(args: argparse.Namespace, tokenizer: Any) -> list[SourceText]:
    directory = resolve_dataset_dir(args.dataset_root, resolve_dataset_repo_for_source(args))
    dataset = load_local_dataset(directory, args.dataset_config, args.dataset_split)

    def candidates():
        for index, row in ordered_dataset_rows(args, dataset, "longbench"):
            context, question = str(row.get("context") or "").strip(), str(row.get("question") or "").strip()
            if not context or not question:
                continue
            yield SourceText(
                source_id=str(row.get("_id") or f"row{index:06d}"), row_index=index, text=context,
                domain=str(row.get("domain") or ""), sub_domain=str(row.get("sub_domain") or ""),
                difficulty=str(row.get("difficulty") or ""), length_label=str(row.get("length") or ""),
                question=question, choice_a=longbench_choice_value(row, "a"),
                choice_b=longbench_choice_value(row, "b"), choice_c=longbench_choice_value(row, "c"),
                choice_d=longbench_choice_value(row, "d"), answer=str(row.get("answer") or ""))

    return select_document_sources(args, tokenizer, candidates(), args.sample_limit, "LongBench-v2")


def make_synthetic_source_texts(
    args: argparse.Namespace, tokenizer: Any, *, target_tokens: int
) -> list[SourceText]:
    texts: list[SourceText] = []
    count = int((args.mrc_session_count or args.sample_limit)
                if args.workload == "multi-round-chat" else args.sample_limit)
    for idx in range(count):
        texts.append(
            SourceText(
                source_id=f"synthetic{idx:06d}",
                row_index=idx,
                text=synthetic_text_for_tokens(
                    tokenizer,
                    target_tokens,
                    f"Synthetic source {idx}.",
                ),
            )
        )
    return texts


def load_source_texts(
    args: argparse.Namespace, tokenizer: Any, *, prepare_sources: bool = False,
) -> list[SourceText]:
    if args.source_manifest:
        return load_selected_sources(args, tokenizer)
    if args.workset_min_tokens and args.data_source != "synthetic" and not prepare_sources:
        raise ValueError(
            "A real-data workset token target requires a frozen source manifest; "
            "run benchmarks/helper/prepare_e2e_samples.py before benchmarking")
    if args.data_source == "longbench":
        return load_longbench_source_texts(args, tokenizer)
    if args.data_source == "scbench":
        return load_scbench_source_texts(args, tokenizer)
    if args.data_source == "sharegpt":
        return load_sharegpt_source_texts(args, tokenizer)
    if args.data_source == "synthetic":
        target_tokens = (
            (args.ldqa_document_length or DEFAULT_LDQA_DOCUMENT_LENGTH)
            if args.workload == "long-doc-qa"
            else args.mrc_chat_history_length or args.max_input_tokens
        )
        sources = make_synthetic_source_texts(args, tokenizer, target_tokens=target_tokens)
        if args.workload == "long-doc-qa":
            return select_document_sources(args, tokenizer, sources, args.sample_limit, "synthetic QA")
        return sources
    raise ValueError(f"Unsupported data source: {args.data_source}")


def source_selection_spec(args: argparse.Namespace) -> dict[str, Any]:
    spec = {"version": 3, "model": args.model_name, "source": args.data_source, "workload": args.workload,
            "max_input_tokens": args.max_input_tokens, "min_input_tokens": args.min_input_tokens,
            "sample_limit": args.sample_limit, "seed": args.seed,
            "workset_min_tokens": args.workset_min_tokens,
            "workset_max_sources": args.workset_max_sources,
            "dataset_split": args.dataset_split, "dataset_config": args.dataset_config,
            "row_offset": args.row_offset, "shuffle": not args.disable_dataset_shuffle}
    if args.workload == "long-doc-qa":
        spec.update(queries_per_document=args.ldqa_query_per_document,
                    max_queries_per_document=args.ldqa_max_queries_per_document,
                    document_cap=args.ldqa_document_length, question_reserve=args.ldqa_question_token_reserve,
                    hot_source_count=args.hot_source_count,
                    cold_requests_per_hot=args.cold_requests_per_hot)
    else:
        spec.update(minimum_history_turns=args.mrc_min_history_turns, measured_rounds=args.mrc_rounds,
                    minimum_turns=args.sharegpt_min_turns, session_count=args.mrc_session_count)
    if args.data_source == "longbench":
        spec.update(selection="nearest_original_body", target_body_tokens=args.longbench_target_tokens)
    if args.data_source == "scbench":
        spec.update(selection="fixed_original_ids" if args.scbench_source_ids else "shortest_original_per_task",
                    tasks=list(args.scbench_task_filter), samples_per_task=args.scbench_samples_per_config,
                    source_ids=args.scbench_source_ids,
                    overflow_body_tokens=args.scbench_overflow_body_tokens)
    if args.data_source == "sharegpt":
        spec.update(selection="longest_complete_tail_requests")
    return spec


def source_workset_evidence(
    args: argparse.Namespace, tokenizer: Any, sources: Sequence[SourceText], *,
    records: Sequence[PromptRecord] | None = None,
) -> dict[str, Any]:
    minimum = ((args.mrc_session_count or args.sample_limit)
               if args.workload == "multi-round-chat" else args.sample_limit)
    count = len(sources)
    if (count < minimum or count > args.workset_max_sources
            or (not args.workset_min_tokens and count != minimum)):
        raise ValueError("Prepared workset source count violates its fixed selection settings")
    first_records: dict[str, PromptRecord] = {}
    for record in records or ():
        first_records.setdefault(record.input_group_id, record)
    details = []
    identities, digests = set(), set()
    for index, source in enumerate(sources):
        digest = source_content_digest(args, source)
        if source.source_id in identities or digest in digests:
            raise ValueError("Prepared workset contains duplicated source IDs or reusable content")
        identities.add(source.source_id)
        digests.add(digest)
        if args.workload == "long-doc-qa":
            tokens = source.retained_text_tokens
        else:
            first = first_records.get(source.source_id)
            if first is None:
                first = prepare_mrc_session(args, tokenizer, source, index)[0]
            tokens = first.input_tokens
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"Prepared source has no positive reusable token budget: {source.source_id}")
        details.append({"source_id": source.source_id, "content_sha256": digest, "tokens": tokens})
    total = sum(item["tokens"] for item in details)
    if total < args.workset_min_tokens:
        raise ValueError(
            f"Prepared workset provides {total} tokens, below the fixed target "
            f"{args.workset_min_tokens}; prepare a larger common input manifest "
            "before running either baseline or TLRC")
    return {
        "budget_kind": ("sum_distinct_document_body_tokens" if args.workload == "long-doc-qa"
                        else "sum_distinct_first_request_input_tokens"),
        "minimum_sources": minimum, "maximum_sources": args.workset_max_sources,
        "minimum_tokens": args.workset_min_tokens, "source_count": count,
        "reusable_tokens": total, "sources": details,
    }


_SOURCE_MANIFEST_FIELDS = frozenset({
    "schema_version", "selection_spec", "selection_policy", "resolved_input_tokens",
    "resolved_max_model_len", "sources", "request_lengths", "requests",
    "tokenizer_class", "tokenizer_versions", "source_ids", "workset",
})


def load_selected_sources(args: argparse.Namespace, tokenizer: Any) -> list[SourceText]:
    path = resolve_workspace_path(args.source_manifest)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 4
            or manifest.get("selection_spec") != source_selection_spec(args)):
        raise ValueError(f"Source manifest requires schema v4 and matching settings: {path}; prepare a new manifest")
    unknown_fields = manifest.keys() - _SOURCE_MANIFEST_FIELDS
    if unknown_fields:
        raise ValueError(f"Unsupported source manifest fields: {sorted(unknown_fields)}")
    if manifest.get("tokenizer_class") != type(tokenizer).__name__:
        raise ValueError("Tokenizer class differs from the fixed source selection")
    sources = [SourceText(**row) for row in manifest["sources"]]
    if manifest.get("source_ids") != [source.source_id for source in sources]:
        raise ValueError("Fixed selection source IDs differ from the manifest index")
    if args.data_source == "scbench" and args.scbench_source_ids:
        tasks = [args.dataset_config] if args.dataset_config else args.scbench_task_filter
        if len(tasks) != 1 or [s.source_id for s in sources] != [f"{tasks[0]}_{i}" for i in args.scbench_source_ids]:
            raise ValueError("Fixed SCBench manifest does not contain the requested IDs in order")
    elif args.data_source == "scbench" and args.workset_min_tokens:
        tasks = ([args.dataset_config] if args.dataset_config else
                 list(dict.fromkeys(args.scbench_task_filter or DEFAULT_SCBENCH_TASKS)))
        counts = {task: sum(source.task_config == task for source in sources) for task in tasks}
        if (sum(counts.values()) != len(sources) or len(set(counts.values())) != 1
                or min(counts.values(), default=0) < args.scbench_samples_per_config):
            raise ValueError("Fixed SCBench workset must have equal positive source quotas for all requested tasks")
    first_records = []
    for index, source in enumerate(sources):
        if args.workload == "long-doc-qa":
            actual = len(tokenizer.encode(source.text, add_special_tokens=False))
            if (source.retained_text_tokens != actual or type(source.original_text_tokens) is not int
                    or source.original_text_tokens < actual or ldqa_query_count(args, source) == 0):
                raise ValueError("Tokenizer differs from the fixed document selection")
            if source.original_text_tokens != actual and not (
                    args.data_source == "scbench" and 0 < actual <= args.scbench_overflow_body_tokens):
                raise ValueError("Cropped document is inconsistent with the source selection policy")
            document_record(args, tokenizer, source, None)
            for query in range(ldqa_query_count(args, source)):
                document_record(args, tokenizer, source, query)
        else:
            first_records.append(prepare_mrc_session(args, tokenizer, source, index)[0])
    evidence = source_workset_evidence(args, tokenizer, sources, records=first_records)
    if manifest.get("workset") != evidence:
        raise ValueError("Prepared workset token counts or content differ from the frozen manifest")
    print(f"[selection] fixed sources loaded: {path}")
    return sources


def longbench_question_block(source: SourceText, *, query_idx: int | None = None) -> str:
    question = source.question.strip()
    choices = [
        ("A", source.choice_a.strip()),
        ("B", source.choice_b.strip()),
        ("C", source.choice_c.strip()),
        ("D", source.choice_d.strip()),
    ]
    choice_lines = [f"{label}. {text}" for label, text in choices if text]
    if not question and not choice_lines:
        suffix = "" if query_idx is None else f" {query_idx}"
        return f"Question{suffix}: Answer a concise question about the supplied context."

    if query_idx and query_idx > 0:
        prefix = (
            f"Follow-up {query_idx}: Re-evaluate the same LongBench-v2 "
            "multiple-choice question using the document."
        )
    else:
        prefix = "Question:"
    block = [prefix]
    if question:
        block.append(question)
    if choice_lines:
        block.append("Choices:")
        block.extend(choice_lines)
    block.append("Answer with the best option letter and a brief explanation.")
    return "\n".join(block)


def synthetic_question_block(query_idx: int) -> str:
    return (
        f"Question {query_idx}: Please answer a concise question about this "
        "document. Summarize the most important facts and cite the document ID."
    )


def source_question_block(args: argparse.Namespace, source: SourceText, query_idx: int) -> str:
    if source.queries and query_idx < len(source.queries):
        body = source.queries[query_idx]
        return f"Question {query_idx}:\n{body}\n\nAnswer concisely using only the supplied shared context."
    if args.data_source == "longbench":
        return longbench_question_block(source, query_idx=query_idx)
    if args.data_source == "scbench" and source.question:
        return f"Question {query_idx}:\n{source.question}\n\nAnswer concisely using only the supplied shared context."
    return synthetic_question_block(query_idx)


def compose_ldqa_document_prefix(*, source: SourceText, document: str) -> str:
    return (
        f"Document ID: {source.source_id}\n\n"
        f"Document:\n{document}\n\n"
    )


def compose_ldqa_prompt(
    *, source: SourceText, document: str, question: str
) -> str:
    return compose_ldqa_document_prefix(source=source, document=document) + question


def ldqa_document_token_budget(args: argparse.Namespace) -> int | None:
    length = int(getattr(args, "ldqa_document_length", 0) or 0)
    if length <= 0:
        return None
    reserve = int(
        getattr(args, "ldqa_question_token_reserve", DEFAULT_LDQA_QUESTION_TOKEN_RESERVE)
        or 0
    )
    return max(1, length - reserve)


def ldqa_query_count(args: argparse.Namespace, source: SourceText) -> int:
    floor = args.ldqa_query_per_document
    available = len(source.queries)
    cap = int(args.ldqa_max_queries_per_document or 0)
    if args.data_source == "scbench":
        if available < floor:
            return 0
        return min(available, cap) if cap else available
    return floor


def ldqa_dataset_config_label(args: argparse.Namespace, source: SourceText) -> str:
    task = source.task_config.strip() if source.task_config else args.data_source
    return f"long-doc-qa/{args.data_source}/{task}/{args.ldqa_shuffle_policy}"


def fit_text_prefix(tokenizer: Any, text: str, limit: int, fits: Any) -> tuple[str, int, int]:
    """Crop only the designated body; check the complete templated requests."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    upper = min(len(tokens), max(0, limit))

    def prefix(size: int) -> str:
        return text if size == len(tokens) else tokenizer.decode(tokens[:size], skip_special_tokens=False)

    candidate = prefix(upper)
    if fits(candidate):
        return candidate, len(tokens), len(tokenizer.encode(candidate, add_special_tokens=False))
    if not fits(""):
        raise ValueError("Input cap cannot fit the preserved question/template or conversation turns")
    lo, hi, best = 0, upper - 1, ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = prefix(mid)
        if fits(candidate):
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    # Tokenizer decode/re-encode is not assumed to preserve token counts exactly.
    if not fits(best):
        raise ValueError("Tokenized body exceeds its full-request budget")
    return best, len(tokens), len(tokenizer.encode(best, add_special_tokens=False))


def prepare_ldqa_source(args: argparse.Namespace, tokenizer: Any, source: SourceText) -> SourceText | None:
    count = ldqa_query_count(args, source)
    if count == 0 or (args.data_source == "longbench" and not source.question):
        return None
    questions = [source_question_block(args, source, i) for i in range(count)]

    def lengths(document: str) -> list[int]:
        fill = compose_ldqa_document_prefix(source=source, document=document)
        return [count_messages_tokens(tokenizer, [{"role": "user", "content": text}])
                for text in [fill, *(fill + question for question in questions)]]

    if args.data_source != "synthetic":
        # Rank original SCBench bodies first; only an over-budget selected
        # record may be cropped. LongBench remains original-only.
        actual_lengths = lengths(source.text)
        if (max(actual_lengths) > args.max_input_tokens and args.data_source == "scbench"
                and args.scbench_overflow_body_tokens > 0):
            limit = min(args.scbench_overflow_body_tokens, args.max_input_tokens)
            try:
                document, original, retained = fit_text_prefix(
                    tokenizer, source.text, limit,
                    lambda body: len(tokenizer.encode(body, add_special_tokens=False)) <= limit
                    and max(lengths(body)) <= args.max_input_tokens)
            except ValueError:
                return None
            if retained == 0 or min(lengths(document)) < args.min_input_tokens:
                return None
            return replace(source, text=document, original_text_tokens=original, retained_text_tokens=retained)
        if min(actual_lengths) < args.min_input_tokens or max(actual_lengths) > args.max_input_tokens:
            return None
        size = source.original_text_tokens
        if size is None:
            size = len(tokenizer.encode(source.text, add_special_tokens=False))
        return replace(source, original_text_tokens=size, retained_text_tokens=size)
    limit = min(args.max_input_tokens, ldqa_document_token_budget(args) or args.max_input_tokens)
    try:
        document, original, retained = fit_text_prefix(
            tokenizer, source.text, limit,
            lambda body: max(lengths(body)) <= args.max_input_tokens)
    except ValueError:
        return None
    if min(lengths(document)) < args.min_input_tokens:
        return None
    return replace(source, text=document, original_text_tokens=original, retained_text_tokens=retained)


def document_record(args: argparse.Namespace, tokenizer: Any, source: SourceText, query: int | None) -> PromptRecord:
    if source.retained_text_tokens is None:
        raise ValueError("Document must be prepared before constructing fill/reuse requests")
    prompt = compose_ldqa_document_prefix(source=source, document=source.text)
    if query is not None:
        prompt += source_question_block(args, source, query)
    messages = [{"role": "user", "content": prompt}]
    tokens = count_messages_tokens(tokenizer, messages)
    if not args.min_input_tokens <= tokens <= args.max_input_tokens:
        raise ValueError(f"Prepared document request length outside target band: {tokens}")
    return PromptRecord(
        prompt_id=f"fill_{source.source_id}" if query is None else f"ldqa_{source.source_id}_q{query:02d}",
        dataset_row_index=source.row_index,
        dataset_config=ldqa_dataset_config_label(args, source),
        dataset_split=args.dataset_split if args.data_source in {"longbench", "scbench"} else "synthetic",
        prompt=prompt, messages=messages, input_tokens=tokens, input_group_id=source.source_id,
        source_query_index=query,
        input_preparation="document_prefix_crop" if source.original_text_tokens != source.retained_text_tokens else "document_original",
        source_text_tokens=source.original_text_tokens, retained_text_tokens=source.retained_text_tokens)


def make_long_doc_qa_prompt_records(
    args: argparse.Namespace, tokenizer: Any, source_texts: Sequence[SourceText]
) -> list[PromptRecord]:
    per_doc = [[document_record(args, tokenizer, source, q)
                for q in range(ldqa_query_count(args, source))] for source in source_texts]
    if not per_doc or not all(per_doc):
        raise RuntimeError("No usable long-doc-qa questions were selected")
    hot_count = args.hot_source_count
    if hot_count:
        if hot_count >= len(per_doc):
            raise ValueError("hot-source-count must leave at least one cold document")
        # Cold documents keep their full round-robin query trace. Hot requests
        # are extra, explicitly repeated accesses; they never replace cold work.
        hot, cold = per_doc[:hot_count], per_doc[hot_count:]
        cold_order = [records[q] for q in range(max(map(len, cold)))
                      for records in cold if q < len(records)]
        ordered = []
        hot_visits = [0] * hot_count
        for index, record in enumerate(cold_order):
            if index % args.cold_requests_per_hot == 0:
                source = (index // args.cold_requests_per_hot) % hot_count
                visit = hot_visits[source]
                selected = hot[source][visit % len(hot[source])]
                ordered.append(replace(selected, workset_role="hot",
                                       prompt_id=f"{selected.prompt_id}_hot{visit:05d}"))
                hot_visits[source] += 1
            ordered.append(replace(record, workset_role="cold"))
        return ordered
    if args.ldqa_shuffle_policy == "tile":
        return [replace(records[q], workset_role="cold")
                for q in range(max(map(len, per_doc))) for records in per_doc if q < len(records)]
    records = [replace(record, workset_role="cold") for group in per_doc for record in group]
    if args.ldqa_shuffle_policy == "random":
        random.Random(args.seed).shuffle(records)
    return records


def make_ldqa_fill_prompt_records(
    args: argparse.Namespace, tokenizer: Any, source_texts: Sequence[SourceText]
) -> list[PromptRecord]:
    # The exact same prepared body is used by fill and every question.
    if args.hot_source_count >= len(source_texts):
        raise ValueError("hot-source-count must leave at least one cold document")
    ordered = list(enumerate(source_texts))
    # End measured fill with the hot set so reuse starts with natural GPU hits.
    ordered = ordered[args.hot_source_count:] + ordered[:args.hot_source_count]
    return [replace(document_record(args, tokenizer, source, None),
                    workset_role="hot" if index < args.hot_source_count else "cold")
            for index, source in ordered]


def make_engine_warmup_prompt_records(
    args: argparse.Namespace,
    tokenizer: Any,
) -> list[PromptRecord]:
    """Build unrelated sub-chunk requests that warm only the serving engine."""
    max_warmup_tokens = max(
        1,
        min(args.max_input_tokens, args.lmcache_chunk_size - 1, 128),
    )
    records: list[PromptRecord] = []
    for request_idx in range(ENGINE_WARMUP_REQUEST_COUNT):
        messages, input_tokens = fit_messages_to_max_input(
            tokenizer,
            [
                {
                    "role": "user",
                    "content": (
                        f"Engine warmup request {request_idx}. "
                        "Reply with the single word OK."
                    ),
                }
            ],
            max_warmup_tokens,
        )
        if input_tokens >= args.lmcache_chunk_size:
            raise RuntimeError(
                "Engine warmup prompt reached one complete LMCache chunk; "
                "it would contaminate the cold storage baseline"
            )
        records.append(
            PromptRecord(
                prompt_id=f"engine_warmup_{request_idx:02d}",
                dataset_row_index=-1,
                dataset_config="engine-warmup",
                dataset_split="synthetic",
                prompt=messages_to_text(messages),
                messages=messages,
                input_tokens=input_tokens,
                input_preparation="engine_warmup",
            )
        )
    return records


def load_prompt_records(
    args: argparse.Namespace,
    model_dir: Path,
    tokenizer: Any,
    source_texts: Sequence[SourceText],
) -> list[PromptRecord]:
    del model_dir
    if args.workload == "long-doc-qa":
        return make_long_doc_qa_prompt_records(args, tokenizer, source_texts)
    if args.workload == "multi-round-chat":
        return []
    raise ValueError(f"Unsupported workload: {args.workload}")


def http_request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | bytes | None = None,
    timeout_s: float = 30.0,
) -> Any:
    body = http_request_body(method, url, payload, timeout_s)
    if not body:
        return None
    return json.loads(body)


def http_request_body(
    method: str,
    url: str,
    payload: dict[str, Any] | bytes | None = None,
    timeout_s: float = 30.0,
) -> str:
    data = payload if isinstance(payload, bytes) else (
        None if payload is None else json.dumps(payload).encode("utf-8"))
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read()
    return body.decode("utf-8", errors="replace")


def lmcache_storage_idle(status: Any) -> bool:
    """Return whether healthy LMCache controllers have no pending work."""
    validate_runtime_health(status)
    if not isinstance(status, dict):
        raise ValueError("status response must be a JSON object")
    sm = status.get("storage_manager")
    if not isinstance(sm, dict):
        sm = status
    required = (
        ("l1_manager", "write_locked_count"),
        ("store_controller", "in_flight_task_count"),
        ("store_controller", "pending_keys_count"),
        ("prefetch_controller", "submission_queue_size"),
        ("prefetch_controller", "pending_queue_size"),
        ("prefetch_controller", "in_flight_request_count"),
        ("prefetch_controller", "lookup_phase_count"),
        ("prefetch_controller", "load_phase_count"),
    )
    pending_values = []
    for controller, field in required:
        section = sm.get(controller)
        if not isinstance(section, dict) or field not in section:
            raise ValueError(f"missing required status field: {controller}.{field}")
        value = section[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"status field {controller}.{field} must be a nonnegative integer; got {value!r}")
        pending_values.append(value)
    return all(value == 0 for value in pending_values)


def wait_for_lmcache_storage_idle(
    args: argparse.Namespace,
    *,
    poll_s: float = 0.25,
    process: ManagedProcess | None = None,
    diagnostics_path: Path | None = None,
) -> StorageSettleResult:
    """Poll controller-owned storage work; caller must first confirm request stores."""
    started = time.perf_counter()
    deadline = started + args.request_timeout_s
    poll_count = 0
    url = f"http://{args.lmcache_http_host}:{args.lmcache_http_port}/status"
    last_error: Exception | None = None
    last_status: Any = None

    def record(outcome: str, **details: Any) -> None:
        entry = {"recorded_at_unix_ns": time.time_ns(), "url": url,
                 "poll_count": poll_count, "elapsed_ms": (time.perf_counter() - started) * 1000,
                 "outcome": outcome, **details}
        if diagnostics_path is not None:
            try:
                with diagnostics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError as error:
                print(f"Could not write storage diagnostics to {diagnostics_path}: {error}", file=sys.stderr)

    while True:
        if process is not None and (returncode := process.poll()) is not None:
            record("service_exited", returncode=returncode, last_status=last_status)
            raise RuntimeError(f"LMCache exited with returncode={returncode} while waiting for {url}") from last_error
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            record("deadline_exceeded", last_status=last_status,
                   last_error=None if last_error is None else repr(last_error))
            detail = (f"last request error: {last_error!r}" if last_error is not None
                      else "no confirmed idle state within the deadline")
            raise TimeoutError(
                f"Timed out waiting for {url} to become quiescent after "
                f"{args.request_timeout_s:.1f}s ({poll_count} polls; {detail})"
            ) from last_error
        poll_count += 1
        try:
            body = http_request_body("GET", url, timeout_s=min(10.0, remaining))
        except urllib.error.HTTPError as error:
            retry = error.code in (408, 429) or 500 <= error.code < 600
            record("http_error", error_type=type(error).__name__, error=str(error),
                   http_status=error.code, retry=retry)
            error.close()
            if not retry:
                raise RuntimeError(f"LMCache status request failed: {url}: HTTP {error.code} {error.reason}") from error
            last_error = error
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            record("transport_error", error_type=type(error).__name__, error=str(error), retry=True)
            last_error = error
        else:
            try:
                status = json.loads(body)
            except json.JSONDecodeError as error:
                record("invalid_json", error_type=type(error).__name__, error=str(error),
                       response_excerpt=body[:4096], response_characters=len(body))
                raise RuntimeError(f"LMCache {url} returned invalid JSON: {error}") from error
            try:
                idle = lmcache_storage_idle(status)
            except ValueError as error:
                record("invalid_state", error=str(error), response=status)
                raise RuntimeError(f"LMCache {url} returned invalid controller state: {error}") from error
            last_status = status
            last_error = None
            if idle and time.perf_counter() <= deadline:
                record("idle")
                return StorageSettleResult(
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    poll_count=poll_count,
                    status=status,
                )
        time.sleep(min(poll_s, max(0.0, deadline - time.perf_counter())))


def settle_lmcache_storage(
    args: argparse.Namespace, *, process: ManagedProcess | None = None,
    diagnostics_path: Path | None = None,
) -> StorageSettleResult:
    """Drain storage controllers after the caller's request-completion boundary."""
    return wait_for_lmcache_storage_idle(args, process=process, diagnostics_path=diagnostics_path)


def clear_lmcache_l1_after_engine_warmup(
    args: argparse.Namespace,
    *, process: ManagedProcess | None = None, diagnostics_path: Path | None = None,
) -> StorageSettleResult:
    """Clear warmup objects after storage is idle, then verify an empty L1."""
    response = http_request_json(
        "POST",
        f"http://{args.lmcache_http_host}:{args.lmcache_http_port}/cache/clear",
        timeout_s=30.0,
    )
    if not isinstance(response, dict) or response.get("status") != "ok":
        raise RuntimeError(f"LMCache /cache/clear failed: {response!r}")
    result = settle_lmcache_storage(args, process=process, diagnostics_path=diagnostics_path)
    metrics = extract_lmcache_status(result.status)
    if metrics["lmcache_l1_object_count"] != 0:
        raise RuntimeError(
            "LMCache L1 is not empty after engine warmup cleanup: "
            f"object_count={metrics['lmcache_l1_object_count']}"
        )
    return result


def validate_cold_storage_baseline(status: dict[str, Any]) -> None:
    metrics = extract_lmcache_status(status)
    for name in ("lmcache_l1_object_count", "lmcache_l1_write_locked_count",
                 "lmcache_l1_read_locked_count", "lmcache_tlrc_encode_attempts"):
        if metrics.get(name) not in (None, 0):
            raise RuntimeError(f"Warmup contaminated storage baseline: {name}={metrics[name]}")










def validate_lmcache_metrics_available(
    *, engine: Engine, scenario: Scenario, phase: str, iteration: int,
    status: Any | None,
) -> None:
    validate_runtime_health(status)
    metrics = extract_lmcache_status(status)
    location = f"{engine}/{scenario}/{phase}/{iteration}"
    for name in ("lmcache_l1_used_bytes", "lmcache_l1_total_bytes", "lmcache_l1_object_count"):
        if metrics[name] is None:
            raise RuntimeError(f"Missing LMCache status field {name} at {location}")
    if scenario == "tlrc":
        for field in TLRC_METRIC_KEYS:
            name = f"lmcache_tlrc_{field}"
            if metrics[name] is None:
                raise RuntimeError(f"Missing codec metric {field} at {location}")
            if field in ("encode_errors", "store_copy_errors", "decode_errors") and metrics[name]:
                raise RuntimeError(f"TLRC {field}={metrics[name]} at {location}; inspect server log")


def wait_for_url(
    url: str,
    *,
    timeout_s: float,
    process: ManagedProcess | None = None,
    label: str,
) -> None:
    deadline = time.perf_counter() + timeout_s
    last_error: str | None = None
    while time.perf_counter() < deadline:
        if process is not None and process.poll() is not None:
            tail = process.log_tail()
            tail_msg = "" if not tail else f"\n\nLast {process.name} log lines:\n{tail}"
            raise RuntimeError(
                f"{label} exited while waiting for {url}. "
                f"See log: {process.log_path}{tail_msg}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {label} at {url}; last_error={last_error}")


@dataclass
class Completion:
    text: str
    ttft_ms: float | None
    visible_ttft_ms: float | None
    output_tokens: int | None
    prompt_tokens: int | None
    tpot_ms: float | None
    finish_reason: str | None
    request_id: str | None = None


def chat_completion(
    *, base_url: str, prepared: PreparedChatRequest, timeout_s: float,
) -> Completion:
    stream = prepared.parameters[3]
    if not stream:
        body = http_request_json("POST", base_url.rstrip("/") + "/v1/chat/completions",
                                 prepared.body, timeout_s=timeout_s)
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        return Completion(str((choice.get("message") or {}).get("content") or ""),
                          None, None, usage.get("completion_tokens"), usage.get("prompt_tokens"),
                          None, choice.get("finish_reason"), body.get("id"))
    request = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
        data=prepared.body, method="POST", headers={"Content-Type": "application/json"})
    parts = []
    start = time.perf_counter()
    first = visible_first = last = None
    usage = {}
    finish_reason = None
    request_id = None
    completed = False
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                completed = True
                break
            if not data:
                continue
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("id") is not None:
                if request_id is not None and request_id != event["id"]:
                    raise RuntimeError("SSE response changed its request id")
                request_id = event["id"]
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if content or reasoning:
                now = time.perf_counter()
                first = now if first is None else first
                last = now
            if content:
                visible_first = now if visible_first is None else visible_first
                parts.append(str(content))
    if not completed:
        raise RuntimeError("Incomplete SSE response: missing [DONE]")
    tokens = usage.get("completion_tokens")
    # Request-level mean only. SSE events can contain multiple tokens and are not ITL samples.
    tpot = ((last - first) * 1000 / (tokens - 1)
            if isinstance(tokens, int) and tokens > 1 and first is not None and last is not None else None)
    return Completion("".join(parts), None if first is None else (first - start) * 1000,
                      None if visible_first is None else (visible_first - start) * 1000,
                      tokens, usage.get("prompt_tokens"), tpot, finish_reason, request_id)


def request_input_metadata(prompt: PromptRecord, chunk_tokens: int | None = None) -> dict[str, Any]:
    result = {name: getattr(prompt, name) for name in (
        "input_preparation", "source_text_tokens", "retained_text_tokens",
        "previous_request_shared_tokens", "chunk_aligned_shared_tokens", "history_turns", "source_round_index", "local_input_tokens", "request_sha256", "server_token_sha256", "request_body_sha256",
        "input_group_id", "workset_role", "source_query_index")}
    if chunk_tokens is not None and result["previous_request_shared_tokens"] is not None:
        shared = result["previous_request_shared_tokens"]
        result["chunk_aligned_shared_tokens"] = shared // chunk_tokens * chunk_tokens
    return result


def run_one_request(
    *,
    args: argparse.Namespace,
    scenario: str,
    engine: str,
    phase: str,
    iteration: int,
    request_index: int,
    prompt: PromptRecord,
    base_url: str,
    model_name: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    stream: bool,
    store_completion: StoreCompletionReceiver | None = None,
) -> tuple[RequestMetric, str]:
    started_ns = time.time_ns()
    t0 = time.perf_counter()
    completion: Completion | None = None
    try:
        prepared = prompt.prepared_request
        if (prepared is None or prepared.input_tokens != prompt.input_tokens
                or prepared.parameters != (model_name, max_tokens, temperature, stream, args.seed)):
            raise PromptTokenMismatch("Request has not been certified for these serving parameters")
        completion = chat_completion(base_url=base_url, prepared=prepared, timeout_s=timeout_s)
        if store_completion is not None:
            store_completion.expect(completion.request_id)
        output_text, ttft_ms = completion.text, completion.ttft_ms
        if type(completion.prompt_tokens) is not int or completion.prompt_tokens != prompt.input_tokens:
            raise PromptTokenMismatch(
                f"Client/server prompt token mismatch: client={prompt.input_tokens}, "
                f"engine={completion.prompt_tokens}; check tokenizer and chat-template settings")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        output_tokens = completion.output_tokens
        return RequestMetric(
            scenario=scenario,
            engine=engine,
            workload=args.workload,
            data_source=args.data_source,
            token_pair_label=args.token_pair_label,
            max_input_tokens=args.max_input_tokens,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            phase=phase,
            iteration=iteration,
            request_index=request_index,
            prompt_id=prompt.prompt_id,
            input_tokens=prompt.input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            ok=1,
            error="",
            tpot_ms=completion.tpot_ms,
            visible_ttft_ms=completion.visible_ttft_ms,
            engine_prompt_tokens=completion.prompt_tokens,
            policy_optimizations=args.policy_optimizations,
            completion_tokens_source="engine_usage" if output_tokens is not None else "unavailable",
            finish_reason=completion.finish_reason,
            engine_request_id=completion.request_id,
            input_trace_sha256=prepared.input_trace_sha256,
            started_at_unix_ns=started_ns,
            finished_at_unix_ns=time.time_ns(),
            **request_input_metadata(prompt, args.lmcache_chunk_size),
        ), output_text
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RequestMetric(
            scenario=scenario,
            engine=engine,
            workload=args.workload,
            data_source=args.data_source,
            token_pair_label=args.token_pair_label,
            max_input_tokens=args.max_input_tokens,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            phase=phase,
            iteration=iteration,
            request_index=request_index,
            prompt_id=prompt.prompt_id,
            input_tokens=prompt.input_tokens,
            output_tokens=None,
            latency_ms=latency_ms,
            ttft_ms=None,
            ok=0,
            error=repr(exc),
            started_at_unix_ns=started_ns,
            finished_at_unix_ns=time.time_ns(),
            engine_prompt_tokens=None if completion is None else completion.prompt_tokens,
            engine_request_id=None if completion is None else completion.request_id,
            input_validation_error=isinstance(exc, PromptTokenMismatch),
            policy_optimizations=args.policy_optimizations,
            **request_input_metadata(prompt, args.lmcache_chunk_size),
        ), ""


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def lookup_delta(current: Any, previous: Any) -> dict[str, float] | None:
    now = (current or {}).get("benchmark_lookup_counters")
    before = (previous or {}).get("benchmark_lookup_counters")
    if not now or not before or now["dropped"] != before["dropped"]:
        return None
    delta = {key: now[key] - before[key] for key in ("requested", "l1", "l2")}
    return delta if all(value >= 0 for value in delta.values()) else None


def mean_optional(values: Iterable[float | None]) -> float | None:
    filtered = [value for value in values if value is not None]
    return None if not filtered else statistics.mean(filtered)


def sum_optional_int(values: Iterable[int | None]) -> int | None:
    items = list(values)
    return None if not items or any(value is None for value in items) else int(sum(items))


def bytes_in_dir(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def process_rss_bytes(pid: int | None) -> int | None:
    if pid is None:
        return None
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            return None
    return None


def extract_lmcache_status(status: Any | None) -> dict[str, Any]:
    result = {name: None for name in LMCACHE_STATUS_FIELDS}
    result.update({f"lmcache_tlrc_{name}": None for name in TLRC_METRIC_KEYS})
    if not isinstance(status, dict):
        return result
    sm = status.get("storage_manager", status)
    if not isinstance(sm, dict):
        return result
    for name, (section, field) in LMCACHE_STATUS_FIELDS.items():
        part = sm.get(section)
        if isinstance(part, dict):
            result[name] = _number_or_none(part.get(field))
    codec = sm.get("tlrc")
    if isinstance(codec, dict):
        for name in TLRC_METRIC_KEYS:
            result[f"lmcache_tlrc_{name}"] = _number_or_none(codec.get(name))
    return result


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _number_or_none(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return int(parsed) if parsed.is_integer() else parsed


def _metric_delta(
    current: dict[str, Any],
    previous: dict[str, Any] | None,
    key: str,
) -> int | float | None:
    current_value = _number_or_none(current.get(key))
    if current_value is None:
        return None
    if previous is None:
        return current_value
    previous_value = _number_or_none(previous.get(key))
    if previous_value is None:
        return current_value
    return current_value - previous_value


def _safe_rate(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _safe_throughput_gbs(
    byte_count: int | float | None,
    elapsed_ms: int | float | None,
) -> float | None:
    if byte_count is None or elapsed_ms is None or elapsed_ms <= 0:
        return None
    if byte_count <= 0:
        return None
    return float(byte_count) / float(elapsed_ms) / 1e6














def build_mrc_order(args: argparse.Namespace, session_count: int) -> list[tuple[int, int]]:
    rng = random.Random(args.seed)
    policy = getattr(args, "mrc_schedule_policy", "round_robin")
    pairs = [(round_idx, session_idx) for round_idx in range(args.mrc_rounds) for session_idx in range(session_count)]
    if policy == "session_burst":
        return [(round_idx, session_idx) for session_idx in range(session_count) for round_idx in range(args.mrc_rounds)]
    if policy in {"random", "zipf"}:
        weights = [1.0 / (idx + 1) for idx in range(session_count)]
        next_round = [0 for _ in range(session_count)]
        out: list[tuple[int, int]] = []
        while len(out) < len(pairs):
            available = [idx for idx in range(session_count) if next_round[idx] < args.mrc_rounds]
            if not available:
                break
            if policy == "zipf":
                available_weights = [weights[idx] for idx in available]
                session_idx = rng.choices(available, weights=available_weights, k=1)[0]
            else:
                session_idx = rng.choice(available)
            out.append((next_round[session_idx], session_idx))
            next_round[session_idx] += 1
        return out
    return pairs

def sharegpt_tail_requests(args: argparse.Namespace, conversation: Sequence[dict[str, str]]) -> list[list[dict[str, str]]]:
    system, pairs = sharegpt_complete_pairs(conversation)
    initial = len(pairs) - args.mrc_rounds
    if initial < args.mrc_min_history_turns or len(pairs) < args.sharegpt_min_turns:
        raise ValueError("ShareGPT trace has too few original turns; cycling is not allowed")
    history = system + [message for pair in pairs[:initial] for message in pair]
    requests = []
    for pair in pairs[initial:]:
        requests.append(history + [pair[0]])
        history = history + pair
    return requests


def prepare_mrc_session(
    args: argparse.Namespace, tokenizer: Any, source: SourceText, session_index: int
) -> list[PromptRecord]:
    original = retained = None
    if args.data_source == "sharegpt":
        _, pairs = sharegpt_complete_pairs(source.conversation)
        initial_turns = len(pairs) - args.mrc_rounds
        requests = sharegpt_tail_requests(args, source.conversation)
        policy = "real_conversation_tail_unpadded"
    elif args.data_source == "synthetic":
        initial_turns = 1
        shared = synthetic_text_for_tokens(
            tokenizer, args.mrc_shared_prompt_length, "Shared context across synthetic sessions.")
        users = [
            f"Round {index} question for session {session_index}:\n" + synthetic_text_for_tokens(
                tokenizer, args.mrc_user_input_length,
                f"Follow-up user query for session {session_index}, round {index}.")
            for index in range(args.mrc_rounds)]

        def requests_for(body: str) -> list[list[dict[str, str]]]:
            history = [
                {"role": "system", "content": "Use the following shared context:\n" + shared},
                {"role": "user", "content": f"Earlier context for session {session_index}:\n" + body},
                {"role": "assistant", "content": "I have read the context and am ready for questions."},
            ]
            requests = []
            for user in users:
                messages = history + [{"role": "user", "content": user}]
                requests.append(messages)
                history = messages + [{"role": "assistant", "content": "Acknowledged. Continue with the next question."}]
            return requests

        body, original, retained = fit_text_prefix(
            tokenizer, source.text, args.max_input_tokens,
            lambda text: all(count_messages_tokens(tokenizer, m) <= args.max_input_tokens
                             for m in requests_for(text)))
        requests = requests_for(body)
        policy = "synthetic_history_prefit_all_rounds"
    else:
        raise ValueError("Multi-round chat requires synthetic or ShareGPT source conversations")

    records = []
    previous_ids = None
    for index, messages in enumerate(requests):
        ids = chat_token_ids(tokenizer, messages)
        if not args.min_input_tokens <= len(ids) <= args.max_input_tokens:
            raise ValueError(f"Conversation request outside input target band: {len(ids)} tokens")
        shared = None
        if previous_ids is not None:
            shared = 0
            for left, right in zip(previous_ids, ids):
                if left != right:
                    break
                shared += 1
        records.append(PromptRecord(
            prompt_id=f"mrc_session{session_index:04d}_round{index:03d}",
            dataset_row_index=source.row_index, input_group_id=source.source_id,
            dataset_config=f"multi-round-chat/{args.data_source}/{args.mrc_schedule_policy}",
            dataset_split=args.data_source, prompt=messages_to_text(messages),
            messages=messages, input_tokens=len(ids), input_preparation=policy,
            source_text_tokens=original, retained_text_tokens=retained,
            history_turns=initial_turns + index,
            source_round_index=initial_turns + index + 1 if args.data_source == "sharegpt" else None,
            previous_request_shared_tokens=shared,
            chunk_aligned_shared_tokens=None if shared is None else shared // args.lmcache_chunk_size * args.lmcache_chunk_size))
        previous_ids = ids
    return records


def build_mrc_batches(args: argparse.Namespace, tokenizer: Any, source_texts: Sequence[SourceText]) -> list[list[PromptRecord]]:
    session_count = len(source_texts)
    minimum = args.mrc_session_count or args.sample_limit
    if (session_count < minimum or session_count > args.workset_max_sources
            or (not args.workset_min_tokens and session_count != minimum)
            or len({source.source_id for source in source_texts}) != session_count):
        raise ValueError("Each MRC session requires a distinct selected source within the frozen workset")
    sessions = [prepare_mrc_session(args, tokenizer, source, index)
                for index, source in enumerate(source_texts)]
    order = build_mrc_order(args, session_count)
    batches = []
    index = 0
    while index < len(order):
        batch, used = [], set()
        while index < len(order) and len(batch) < args.request_concurrency:
            round_index, session = order[index]
            if session in used:
                break
            used.add(session)
            record = sessions[session][round_index]
            batch.append(replace(record, prompt_id=f"{record.prompt_id}_req{index:05d}"))
            index += 1
        batches.append(batch)
    return batches


def run_multi_round_chat_batch(
    *, args: argparse.Namespace, scenario: str, engine: str, phase: str, iteration: int,
    base_url: str,
    prepared_batches: list[list[PromptRecord]],
    store_completion: StoreCompletionReceiver | None = None,
) -> tuple[list[RequestMetric], float]:
    batches = prepared_batches
    results = []
    start = time.perf_counter()
    for batch in batches:
        metrics, _ = run_prompt_batch(args=args, scenario=scenario, engine=engine,
            phase=phase, iteration=iteration, prompts=batch, base_url=base_url,
            store_completion=store_completion,
        )
        offset = len(results)
        for metric in metrics:
            metric.request_index += offset
        results.extend(metrics)
        if any(metric.input_validation_error for metric in metrics):
            break
    return results, (time.perf_counter() - start) * 1000


def run_warmup_prompts(
    *,
    args: argparse.Namespace,
    scenario: str,
    engine: str,
    iteration: int,
    prompts: Sequence[PromptRecord],
    base_url: str,
    store_completion: StoreCompletionReceiver | None = None,
) -> None:
    """Send warmup prompts one at a time, matching official bench dispatch order."""
    if not prompts:
        return
    failed: list[tuple[str, str]] = []
    for idx, prompt in enumerate(prompts):
        metric, _ = run_one_request(
            args=args,
            scenario=scenario,
            engine=engine,
            phase="warmup",
            iteration=iteration,
            request_index=idx,
            prompt=prompt,
            base_url=base_url,
            model_name=args.served_model_name,
            max_tokens=1,
            temperature=args.temperature,
            timeout_s=args.request_timeout_s,
            stream=args.stream,
            store_completion=store_completion,
        )
        if not metric.ok:
            failed.append((prompt.prompt_id, metric.error))
            if metric.input_validation_error:
                break
    if failed:
        preview = "; ".join(
            f"{prompt_id}: {error}" for prompt_id, error in failed[:3]
        )
        suffix = "" if len(failed) <= 3 else f" (+{len(failed) - 3} more)"
        raise RuntimeError(
            f"Warmup failed for {len(failed)}/{len(prompts)} prompts "
            f"(scenario={scenario}, engine={engine}, iteration={iteration}). "
            f"Errors: {preview}{suffix}"
        )


def run_workload_batch(
    *,
    args: argparse.Namespace,
    scenario: str,
    engine: str,
    phase: str,
    iteration: int,
    prompts: Sequence[PromptRecord],
    base_url: str,
    prepared_mrc_batches: list[list[PromptRecord]] | None = None,
    store_completion: StoreCompletionReceiver | None = None,
) -> tuple[list[RequestMetric], float]:
    if args.workload == "multi-round-chat":
        if prepared_mrc_batches is None:
            raise ValueError("MRC requests must be prepared and certified before measurement")
        return run_multi_round_chat_batch(
            args=args,
            scenario=scenario,
            engine=engine,
            phase=phase,
            iteration=iteration,
            base_url=base_url,
            prepared_batches=prepared_mrc_batches,
            store_completion=store_completion,
        )
    return run_prompt_batch(
        args=args,
        scenario=scenario,
        engine=engine,
        phase=phase,
        iteration=iteration,
        prompts=prompts,
        base_url=base_url,
        store_completion=store_completion,
    )


def run_prompt_batch(
    *,
    args: argparse.Namespace,
    scenario: str,
    engine: str,
    phase: str,
    iteration: int,
    prompts: Sequence[PromptRecord],
    base_url: str,
    store_completion: StoreCompletionReceiver | None = None,
) -> tuple[list[RequestMetric], float]:
    max_tokens = args.max_tokens
    t0 = time.perf_counter()
    results: list[RequestMetric] = []
    if args.request_concurrency == 1:
        for idx, prompt in enumerate(prompts):
            metric, _ = run_one_request(
                args=args,
                scenario=scenario,
                engine=engine,
                phase=phase,
                iteration=iteration,
                request_index=idx,
                prompt=prompt,
                base_url=base_url,
                model_name=args.served_model_name,
                max_tokens=max_tokens,
                temperature=args.temperature,
                timeout_s=args.request_timeout_s,
                stream=args.stream,
                store_completion=store_completion,
            )
            results.append(metric)
            if metric.input_validation_error:
                break
    else:
        with ThreadPoolExecutor(max_workers=args.request_concurrency) as pool:
            queue = iter(enumerate(prompts))
            futures = set()
            stopped = False

            def submit_next() -> bool:
                try:
                    idx, prompt = next(queue)
                except StopIteration:
                    return False
                futures.add(pool.submit(
                    run_one_request,
                    args=args,
                    scenario=scenario,
                    engine=engine,
                    phase=phase,
                    iteration=iteration,
                    request_index=idx,
                    prompt=prompt,
                    base_url=base_url,
                    model_name=args.served_model_name,
                    max_tokens=max_tokens,
                    temperature=args.temperature,
                    timeout_s=args.request_timeout_s,
                    stream=args.stream,
                    store_completion=store_completion,
                ))
                return True

            for _ in range(args.request_concurrency):
                if not submit_next():
                    break
            while futures:
                completed, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    metric, _ = future.result()
                    results.append(metric)
                    stopped = stopped or metric.input_validation_error
                while not stopped and len(futures) < args.request_concurrency:
                    if not submit_next():
                        break
        results.sort(key=lambda item: item.request_index)
    return results, (time.perf_counter() - t0) * 1000.0


def aggregate_iteration(
    *,
    args: argparse.Namespace,
    scenario: str,
    engine: str,
    tlrc_enabled: bool,
    phase: str,
    storage_mode: StorageMode,
    storage_metric_scope: str,
    iteration: int,
    request_metrics: Sequence[RequestMetric],
    wall_ms: float,
    storage_settle_ms: float | None,
    storage_settle_poll_count: int | None,
    committed_request_count: int | None,
    committed_wall_ms: float | None,
    lmcache_status: Any | None,
    previous_lmcache_status: Any | None,
    l2_path: Path | None,
    engine_pid: int | None,
    lmcache_pid: int | None,
    notes: str = "",
    engine_cache_counters: dict | None = None,
    previous_engine_cache_counters: dict | None = None,
) -> IterationMetric:
    ok_metrics = [item for item in request_metrics if item.ok]
    latencies = [item.latency_ms for item in ok_metrics]
    ttfts = [item.ttft_ms for item in ok_metrics if item.ttft_ms is not None]
    tpots = [item.tpot_ms for item in ok_metrics if item.tpot_ms is not None]
    token_delta = lookup_delta(lmcache_status, previous_lmcache_status)
    engine_delta = cache_counter_delta(engine_cache_counters, previous_engine_cache_counters)
    total_input = sum(item.input_tokens for item in request_metrics)
    total_output = sum_optional_int(item.output_tokens for item in ok_metrics)
    lmcache = extract_lmcache_status(lmcache_status)
    previous_lmcache = (
        None
        if previous_lmcache_status is None
        else extract_lmcache_status(previous_lmcache_status)
    )
    elapsed_s = wall_ms / 1000.0 if wall_ms > 0 else 0.0
    committed_elapsed_s = (
        committed_wall_ms / 1000.0
        if committed_wall_ms is not None and committed_wall_ms > 0
        else 0.0
    )
    return IterationMetric(
        scenario=scenario,
        engine=engine,
        workload=args.workload,
        data_source=args.data_source,
        policy_optimizations=args.policy_optimizations,
        tlrc_enabled=1 if tlrc_enabled else 0,
        token_pair_label=args.token_pair_label,
        max_input_tokens=args.max_input_tokens,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        phase=phase,
        storage_mode=storage_mode,
        storage_metric_scope=storage_metric_scope,
        iteration=iteration,
        request_count=len(request_metrics),
        ok_count=len(ok_metrics),
        failed_count=len(request_metrics) - len(ok_metrics),
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        wall_ms=wall_ms,
        storage_settle_ms=storage_settle_ms,
        storage_settle_poll_count=storage_settle_poll_count,
        committed_request_count=committed_request_count,
        committed_wall_ms=committed_wall_ms,
        committed_request_throughput_rps=(
            None
            if committed_request_count is None or committed_elapsed_s <= 0
            else committed_request_count / committed_elapsed_s
        ),
        mean_latency_ms=None if not latencies else statistics.mean(latencies),
        p50_latency_ms=percentile(latencies, 0.50),
        p95_latency_ms=percentile(latencies, 0.95),
        p99_latency_ms=percentile(latencies, 0.99) if len(latencies) >= 1000 else None,
        p50_ttft_ms=percentile(ttfts, 0.50),
        p95_ttft_ms=percentile(ttfts, 0.95),
        p99_ttft_ms=percentile(ttfts, 0.99) if len(ttfts) >= 1000 else None,
        p50_tpot_ms=percentile(tpots, 0.50),
        p95_tpot_ms=percentile(tpots, 0.95),
        p99_tpot_ms=percentile(tpots, 0.99) if len(tpots) >= 1000 else None,
        lookup_requested_tokens_delta=None if token_delta is None else token_delta["requested"],
        lookup_l1_hit_tokens_delta=None if token_delta is None else token_delta["l1"],
        lookup_l2_hit_tokens_delta=None if token_delta is None else token_delta["l2"],
        lookup_token_hit_rate=(None if token_delta is None or token_delta["requested"] <= 0 else
                               (token_delta["l1"] + token_delta["l2"]) / token_delta["requested"]),
        mean_ttft_ms=mean_optional(item.ttft_ms for item in ok_metrics),
        request_throughput_rps=None if elapsed_s <= 0 else len(ok_metrics) / elapsed_s,
        input_throughput_tokens_s=None if elapsed_s <= 0 else total_input / elapsed_s,
        output_throughput_tokens_s=(
            None if elapsed_s <= 0 or total_output is None else total_output / elapsed_s
        ),
        lmcache_l1_used_bytes=lmcache['lmcache_l1_used_bytes'],
        lmcache_l1_total_bytes=lmcache['lmcache_l1_total_bytes'],
        lmcache_l1_object_count=lmcache['lmcache_l1_object_count'],
        lmcache_l1_write_locked_count=lmcache['lmcache_l1_write_locked_count'],
        lmcache_l1_read_locked_count=lmcache['lmcache_l1_read_locked_count'],
        lmcache_l1_temporary_count=lmcache['lmcache_l1_temporary_count'],
        lmcache_store_pending_keys_count=lmcache['lmcache_store_pending_keys_count'],
        lmcache_store_inflight_tasks=lmcache['lmcache_store_inflight_tasks'],
        lmcache_prefetch_submission_queue_size=lmcache['lmcache_prefetch_submission_queue_size'],
        lmcache_prefetch_pending_queue_size=lmcache['lmcache_prefetch_pending_queue_size'],
        lmcache_prefetch_inflight_requests=lmcache['lmcache_prefetch_inflight_requests'],
        lmcache_tlrc_encode_attempts=lmcache['lmcache_tlrc_encode_attempts'],
        lmcache_tlrc_encode_successes=lmcache['lmcache_tlrc_encode_successes'],
        lmcache_tlrc_encode_errors=lmcache['lmcache_tlrc_encode_errors'],
        lmcache_tlrc_store_submitted_objects=lmcache['lmcache_tlrc_store_submitted_objects'],
        lmcache_tlrc_store_rejected_objects=lmcache['lmcache_tlrc_store_rejected_objects'],
        lmcache_tlrc_store_copy_errors=lmcache['lmcache_tlrc_store_copy_errors'],
        lmcache_tlrc_store_raw_bytes=lmcache['lmcache_tlrc_store_raw_bytes'],
        lmcache_tlrc_store_blob_bytes=lmcache['lmcache_tlrc_store_blob_bytes'],
        lmcache_tlrc_encode_ms=lmcache['lmcache_tlrc_encode_ms'],
        lmcache_tlrc_decode_attempts=lmcache['lmcache_tlrc_decode_attempts'],
        lmcache_tlrc_decode_successes=lmcache['lmcache_tlrc_decode_successes'],
        lmcache_tlrc_decode_errors=lmcache['lmcache_tlrc_decode_errors'],
        lmcache_tlrc_decode_raw_bytes=lmcache['lmcache_tlrc_decode_raw_bytes'],
        lmcache_tlrc_decode_blob_bytes=lmcache['lmcache_tlrc_decode_blob_bytes'],
        lmcache_tlrc_restore_ms=lmcache['lmcache_tlrc_restore_ms'],
        lmcache_tlrc_compression_ratio=lmcache['lmcache_tlrc_compression_ratio'],
        lmcache_tlrc_encode_attempts_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_encode_attempts'),
        lmcache_tlrc_encode_successes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_encode_successes'),
        lmcache_tlrc_encode_errors_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_encode_errors'),
        lmcache_tlrc_store_submitted_objects_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_store_submitted_objects'),
        lmcache_tlrc_store_rejected_objects_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_store_rejected_objects'),
        lmcache_tlrc_store_copy_errors_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_store_copy_errors'),
        lmcache_tlrc_store_raw_bytes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_store_raw_bytes'),
        lmcache_tlrc_store_blob_bytes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_store_blob_bytes'),
        lmcache_tlrc_encode_ms_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_encode_ms'),
        lmcache_tlrc_decode_attempts_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_decode_attempts'),
        lmcache_tlrc_decode_successes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_decode_successes'),
        lmcache_tlrc_decode_errors_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_decode_errors'),
        lmcache_tlrc_decode_raw_bytes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_decode_raw_bytes'),
        lmcache_tlrc_decode_blob_bytes_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_decode_blob_bytes'),
        lmcache_tlrc_restore_ms_delta= _metric_delta(lmcache, previous_lmcache, 'lmcache_tlrc_restore_ms'),
        l2_disk_bytes=bytes_in_dir(l2_path),
        engine_rss_bytes=process_rss_bytes(engine_pid),
        notes=notes,
        lmcache_chunk_tokens=args.lmcache_chunk_size,
        gpu_prefix_queried_tokens_delta=None if engine_delta is None else engine_delta["gpu_queried_tokens"],
        gpu_prefix_hit_tokens_delta=None if engine_delta is None else engine_delta["gpu_hit_tokens"],
        gpu_prefix_hit_rate=None if engine_delta is None else _safe_rate(engine_delta["gpu_hit_tokens"], engine_delta["gpu_queried_tokens"]),
        connector_prefix_queried_tokens_delta=None if engine_delta is None else engine_delta["connector_queried_tokens"],
        connector_prefix_hit_tokens_delta=None if engine_delta is None else engine_delta["connector_hit_tokens"],
        connector_prefix_hit_rate=None if engine_delta is None else _safe_rate(engine_delta["connector_hit_tokens"], engine_delta["connector_queried_tokens"]),
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_clean_dir(path: Path) -> None:
    if path.exists():
        _robust_rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _validate_lmcache_l2_path(path: Path, *, scenario_dir: Path) -> Path:
    resolved_path = path.resolve()
    resolved_scenario = scenario_dir.resolve()
    if (path.is_symlink() or resolved_path != resolved_scenario / "lmcache_l2_fs"):
        raise RuntimeError(f"Refusing to clean unexpected LMCache L2 path: {resolved_path}")
    return resolved_path


def _robust_rmtree(path: Path, *, retries: int = 8, delay_s: float = 0.05) -> None:
    """Remove a directory tree, retrying races with concurrent writers."""
    resolved = path.resolve()
    if not resolved.exists():
        return
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            shutil.rmtree(resolved)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_s * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def cleanup_lmcache_l2_fs(path: Path, *, scenario_dir: Path) -> bool:
    if not path.exists():
        return False
    resolved_path = _validate_lmcache_l2_path(path, scenario_dir=scenario_dir)
    try:
        _robust_rmtree(resolved_path)
    except FileNotFoundError:
        return False
    return True


def cleanup_engine_scenario(
    processes: Sequence[tuple[str, ManagedProcess | None]],
    *, scenario_dir: Path, l2_path: Path, keep_l2: bool,
    compiler_cache: Path | None = None,
    before_lmcache_stop: Callable[[], None] | None = None,
) -> dict[str, Any]:
    report = stop_serving_processes(processes, before_lmcache_stop=before_lmcache_stop)
    report["recorded_at_unix_ns"] = time.time_ns()
    report["errors"] = [
        f"{r['name']}: {r['error']}" for r in report["processes"] if not r["stopped"]
    ]
    report["l2_path"] = path_for_record(l2_path)
    if keep_l2:
        report["l2_status"] = "kept"
    elif not report["processes_stopped"]:
        # A live process can recreate files, or still hold outstanding I/O.
        report["l2_status"] = "skipped_processes_active"
    else:
        try:
            removed = cleanup_lmcache_l2_fs(l2_path, scenario_dir=scenario_dir)
            report["l2_status"] = "removed" if removed else "absent"
        except Exception as error:
            report["l2_status"] = "failed"
            report["errors"].append(f"L2 cleanup: {error}")
    if compiler_cache is not None:
        expected = scenario_dir.resolve() / "tmp" / "compiler_cache"
        if compiler_cache.is_symlink() or compiler_cache.resolve() != expected:
            report["errors"].append("Refusing unexpected compiler-cache cleanup path")
        elif not report["processes_stopped"]:
            report["compiler_cache_status"] = "kept_processes_active"
        else:
            try:
                _robust_rmtree(compiler_cache)
                report["compiler_cache_status"] = "removed"
            except OSError as error:
                report["errors"].append(f"Compiler cache cleanup: {error}")
    report["complete"] = not report["errors"]
    try:
        write_json(scenario_dir / "cleanup.json", report)
    except OSError as error:
        report["complete"] = False
        report["errors"].append(f"Cleanup record: {error}")
    if not report["complete"]:
        print(f"[cleanup-failed] {scenario_dir}: {'; '.join(report['errors'])}", file=sys.stderr)
    return report


def make_lmcache_env(args: argparse.Namespace, tmp_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("LMCACHE_LOG_LEVEL", args.lmcache_log_level)
    env.setdefault("PROMETHEUS_MULTIPROC_DIR", str(tmp_dir / "prometheus"))
    Path(env["PROMETHEUS_MULTIPROC_DIR"]).mkdir(parents=True, exist_ok=True)
    return env


def tlrc_mode_json(args: argparse.Namespace) -> str:
    payload: dict[str, Any] = {"algorithm": args.algorithm}
    if args.codec_chunk_size is not None:
        payload["codec_chunk_size"] = args.codec_chunk_size
    return json.dumps(payload, separators=(",", ":"))


def format_gb_arg(value: int | float) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


def build_lmcache_mp_command(
    args: argparse.Namespace,
    *,
    tlrc_enabled: bool,
    l2_path: Path,
) -> list[str]:
    l2_adapter = {"type": "fs", "base_path": str(l2_path)}
    cmd = [
        sys.executable,
        "-m",
        "lmcache.v1.multiprocess.http_server",
        "--http-host",
        args.lmcache_http_host,
        "--http-port",
        str(args.lmcache_http_port),
        "--host",
        args.lmcache_host,
        "--port",
        str(args.lmcache_mp_port),
        "--chunk-size",
        str(args.lmcache_chunk_size),
        "--l1-size-gb",
        format_gb_arg(args.lmcache_l1_size_gb),
        "--l1-init-size-gb",
        format_gb_arg(args.lmcache_l1_size_gb),
        "--l1-read-ttl-seconds",
        str(args.lmcache_l1_read_ttl_seconds),
        "--l1-write-ttl-seconds",
        str(args.lmcache_l1_write_ttl_seconds),
        "--eviction-policy",
        args.lmcache_eviction_policy,
        "--eviction-trigger-watermark",
        str(args.lmcache_eviction_trigger_watermark),
        "--eviction-ratio",
        str(args.lmcache_eviction_ratio),
        "--max-workers",
        str(args.lmcache_max_workers),
        "--max-gpu-workers",
        str(args.lmcache_max_gpu_workers),
        "--max-cpu-workers",
        str(args.lmcache_max_cpu_workers),
        "--l2-store-policy",
        "default",
        "--l2-prefetch-policy",
        "default",
        "--l2-prefetch-max-in-flight",
        "8",
        "--l2-adapter",
        json.dumps(l2_adapter, separators=(",", ":")),
    ]
    cmd.append("--policy-optimizations" if args.policy_optimizations
               else "--no-policy-optimizations")
    if tlrc_enabled:
        cmd.extend(["--tlrc-mode", tlrc_mode_json(args)])
    if args.disable_lmcache_prometheus_observability:
        cmd.append("--disable-observability")
    else:
        cmd.append("--disable-logging")
    return cmd


def build_vllm_command(args: argparse.Namespace, model_dir: Path) -> list[str]:
    validate_store_receipt_topology(args.server_extra_args)
    kv_transfer_config = {
        "kv_connector": "LMCacheMPConnector",
        "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "lmcache.mp.host": f"tcp://{args.lmcache_connect_host}",
            "lmcache.mp.port": args.lmcache_mp_port,
            "lmcache.mp.mq_timeout": args.lmcache_mq_timeout_s,
            "lmcache.mp.policy_optimizations": args.policy_optimizations,
        },
    }
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model_dir),
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--enable-prefix-caching",
        "--shutdown-timeout",
        str(args.shutdown_timeout),
        "--language-model-only",
        "--kv-transfer-config",
        json.dumps(kv_transfer_config, separators=(",", ":")),
    ]
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if args.max_model_len is not None:
        cmd.extend(["--max-model-len", str(args.max_model_len)])
    if args.gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(args.gpu_memory_utilization)])
    if args.kv_cache_memory_bytes is not None:
        cmd.extend(["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)])
    if args.tensor_parallel_size is not None:
        cmd.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
    if model_profile(model_dir)["has_recurrent_layers"] and not any(
        value == "--mamba-cache-mode" or value.startswith("--mamba-cache-mode=")
        for value in args.server_extra_args
    ):
        cmd.extend(["--mamba-cache-mode", "align"])
    cmd.extend(args.server_extra_args)
    return cmd


def write_sglang_lmcache_config(
    args: argparse.Namespace,
    path: Path,
) -> None:
    lines = [
        f"mp_host: {args.lmcache_connect_host}",
        f"mp_port: {args.lmcache_mp_port}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_sglang_command(
    args: argparse.Namespace,
    model_dir: Path,
    *,
    lmcache_config_path: Path,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_dir),
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--enable-lmcache",
        "--lmcache-config-file",
        str(lmcache_config_path),
        "--page-size",
        str(args.sglang_page_size),
    ]
    if args.max_model_len is not None:
        cmd.extend(["--context-length", str(args.max_model_len)])
    if args.tensor_parallel_size is not None:
        cmd.extend(["--tp-size", str(args.tensor_parallel_size)])
    if args.mem_fraction_static is not None:
        cmd.extend(["--mem-fraction-static", str(args.mem_fraction_static)])
    cmd.extend(args.server_extra_args)
    return cmd


def read_engine_kv_capacity(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    result: dict[str, Any] = {"engine": engine, "source": "vllm:cache_config_info",
                             "gpu_memory_utilization_override": args.gpu_memory_utilization,
                             "kv_cache_memory_bytes_override": args.kv_cache_memory_bytes,
                             "records": [], "allocated_kv_bytes": None,
                             "note": "Exact KV allocation bytes are not exposed here; do not derive them from token count for hybrid models"}
    if engine != "vllm":
        result["source"] = None
        return result
    try:
        from prometheus_client.parser import text_string_to_metric_families
        with urllib.request.urlopen(f"http://{args.host}:{args.port}/metrics", timeout=10) as response:
            body = response.read().decode("utf-8")
        for family in text_string_to_metric_families(body):
            for sample in family.samples:
                if sample.name != "vllm:cache_config_info":
                    continue
                record: dict[str, Any] = {"engine_index": sample.labels.get("engine"),
                                          "cache_dtype": sample.labels.get("cache_dtype")}
                for key, convert in (("num_gpu_blocks", int), ("block_size", int),
                                     ("kv_cache_size_tokens", int), ("kv_cache_max_concurrency", float),
                                     ("gpu_memory_utilization", float)):
                    value = sample.labels.get(key)
                    record[key] = None if value in (None, "None", "") else convert(value)
                result["records"].append(record)
        if not result["records"]:
            result["unavailable_reason"] = "Engine did not expose cache_config_info"
    except (OSError, ValueError, ImportError) as error:
        result["unavailable_reason"] = str(error)
    return result


def load_tokenizer_for_counting(model_dir: Path, trust_remote_code: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing Python dependency: transformers. Install it first, for example: pip install transformers"
        ) from exc
    return AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )


def compiler_cache_environment(env: dict[str, str], cache_root: Path, engine: str) -> dict[str, str]:
    """Each scenario starts with empty compiler caches, including AOT/startup plans."""
    cache_root.mkdir(parents=True, exist_ok=True)
    controls = {
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "inductor"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
    }
    if engine == "vllm":
        previous_root = Path(env.get("VLLM_CACHE_ROOT", str(
            Path(env.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "vllm"))).expanduser()
        # Model/assets caches are not compilation state; keep their existing location.
        controls["VLLM_ASSETS_CACHE"] = env.get("VLLM_ASSETS_CACHE", str(previous_root / "assets"))
        controls["VLLM_CACHE_ROOT"] = str(cache_root / "vllm")
    for key, value in controls.items():
        if key != "VLLM_ASSETS_CACHE":
            Path(value).mkdir(parents=True, exist_ok=True)
    return controls


def start_engine_services(
    args: argparse.Namespace, *, engine: Engine, scenario: Scenario,
    model_dir: Path, scenario_dir: Path, logs_dir: Path, tmp_dir: Path, l2_path: Path,
    owned_processes: list[tuple[str, ManagedProcess | None]] | None = None,
    owned_receivers: list[StoreCompletionReceiver] | None = None,
) -> tuple[ManagedProcess, ManagedProcess, dict[str, Any], StoreCompletionReceiver | None]:
    """Start one pair, with at most one explicit auto-chunk alignment restart."""
    # Each scenario negotiates independently; paired standalone runs must not
    # give only the second variant a pre-resolved chunk and a different startup.
    args.lmcache_chunk_size = (256 if args.requested_lmcache_chunk_size == "auto"
                              else args.requested_lmcache_chunk_size)
    args._chunk_negotiated = False
    cache_controls = compiler_cache_environment(os.environ, tmp_dir / "compiler_cache", engine)
    startup: dict[str, Any] = {
        "cache_policy": "native_cooperation",
        "policy_optimizations": args.policy_optimizations,
        "compiler_cache_policy": "isolated_empty_per_scenario",
        "compiler_cache_environment": cache_controls,
        "model_profile": model_profile(model_dir),
        "requested_lmcache_chunk_size": args.requested_lmcache_chunk_size,
        "attempts": [],
    }
    for attempt in range(2):
        attempt_logs = logs_dir / f"attempt-{attempt + 1}"
        attempt_logs.mkdir(parents=True, exist_ok=True)
        lmcache_proc = engine_proc = None
        receiver = None
        record = {"attempt": attempt + 1, "lmcache_chunk_size": args.lmcache_chunk_size}
        startup["attempts"].append(record)
        try:
            env = os.environ.copy()
            env.update(cache_controls)
            env.setdefault("PYTHONHASHSEED", "0")
            if args.cuda_visible_devices:
                env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
            if engine == "vllm":
                # Used once after warmup, never to clear cache during measurement.
                env["VLLM_SERVER_DEV_MODE"] = "1"
                # Keep the engine's ordinary randomized request identities. The
                # receiver validates the vLLM single-completion suffix mapping.
                env["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "0"
                tp = args.tensor_parallel_size or 1
                receiver = StoreCompletionReceiver(
                    model_name=str(model_dir), world_size=tp, expected_ranks=range(tp),
                    diagnostics_path=attempt_logs / "store_completion.jsonl").start()
                if owned_receivers is not None:
                    owned_receivers.append(receiver)
                env["LMCACHE_REQUEST_TELEMETRY_TYPE"] = "fastapi"
                env["LMCACHE_REQUEST_TELEMETRY_ENDPOINT"] = receiver.endpoint
                record["store_completion"] = {
                    "transport": "native_fastapi_request_telemetry",
                    "model_name": str(model_dir), "world_size": tp,
                    "expected_ranks": list(range(tp)),
                    "diagnostics": path_for_record(attempt_logs / "store_completion.jsonl"),
                }
            lmcache_env = make_lmcache_env(args, tmp_dir / f"attempt-{attempt + 1}")
            lmcache_env.update(cache_controls)
            if args.cuda_visible_devices:
                lmcache_env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
            lmcache_cmd = build_lmcache_mp_command(
                args, tlrc_enabled=scenario == "tlrc", l2_path=l2_path)
            record["lmcache_command"] = lmcache_cmd
            lmcache_proc = ManagedProcess("lmcache", lmcache_cmd, lmcache_env, attempt_logs / "lmcache.log")
            if owned_processes is not None:
                owned_processes.append(("lmcache", lmcache_proc))
            lmcache_proc.start()
            wait_for_url(f"http://{args.lmcache_http_host}:{args.lmcache_http_port}/healthcheck",
                         timeout_s=args.lmcache_startup_timeout_s, process=lmcache_proc, label="LMCache")
            if engine == "vllm":
                engine_cmd = build_vllm_command(args, model_dir)
            else:
                config_path = scenario_dir / "lmcache_config.yaml"
                write_sglang_lmcache_config(args, config_path)
                env["LMCACHE_CONFIG_FILE"] = str(config_path)
                engine_cmd = build_sglang_command(args, model_dir, lmcache_config_path=config_path)
            record["engine_command"] = engine_cmd
            engine_proc = ManagedProcess(
                engine, engine_cmd, env, attempt_logs / f"{engine}.log",
                shutdown_timeout_s=max(args.shutdown_timeout + 60, 120)
                if engine == "vllm" else 360)
            if owned_processes is not None:
                owned_processes.append((engine, engine_proc))
            engine_proc.start()
            wait_for_url(f"http://{args.host}:{args.port}/v1/models",
                         timeout_s=args.engine_startup_timeout_s, process=engine_proc, label=engine)
        except BaseException as error:
            stopped = stop_serving_processes([("lmcache", lmcache_proc), (engine, engine_proc)])
            if receiver is not None and stopped["processes_stopped"]:
                try:
                    receiver.close()
                except Exception as receiver_error:
                    record["receipt_cleanup_error"] = str(receiver_error)
            record["cleanup"] = stopped
            log = (attempt_logs / f"{engine}.log").read_text(errors="replace") if (attempt_logs / f"{engine}.log").exists() else ""
            record.update(status="failed", error=str(error)[-4000:], geometry=recorded_geometry(log))
            next_chunk = (aligned_chunk_from_startup(log, args.lmcache_chunk_size)
                          if isinstance(error, Exception) and engine == "vllm" and attempt == 0
                          and args.requested_lmcache_chunk_size == "auto"
                          and stopped["processes_stopped"]
                          and "receipt_cleanup_error" not in record
                          and not getattr(args, "_chunk_negotiated", False) else None)
            record["alignment_retry_chunk_size"] = next_chunk
            write_json(scenario_dir / "startup.json", startup)
            if next_chunk is None:
                raise
            args.lmcache_chunk_size = next_chunk
            print(f"[config] engine-reported alignment selects LMCache chunk={next_chunk}; "
                  "restarting both services before warmup/measurement", flush=True)
            continue
        log = (attempt_logs / f"{engine}.log").read_text(errors="replace")
        record.update(status="ready", geometry=recorded_geometry(log))
        startup["effective_lmcache_chunk_size"] = args.lmcache_chunk_size
        write_json(scenario_dir / "startup.json", startup)
        args._chunk_negotiated = True
        return lmcache_proc, engine_proc, startup, receiver
    raise RuntimeError("Engine chunk alignment did not converge")


def clear_vllm_warmup_cache(args: argparse.Namespace) -> dict[str, Any]:
    """Remove GPU warmup entries once, preserving the external cache contract."""
    start = time.perf_counter()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        request = urllib.request.Request(
            f"http://{args.host}:{args.port}/reset_prefix_cache?reset_external=false",
            data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.load(response)
        if result.get("success") is True:
            return {"success": True, "reset_external": False,
                    "scope": "after warmup only", "elapsed_ms": (time.perf_counter() - start) * 1000}
        time.sleep(0.05)
    raise RuntimeError("vLLM could not release warmup prefix-cache entries")


def input_reference_path(args: argparse.Namespace, output_dir: Path) -> Path:
    return (resolve_workspace_path(args.input_tokenization_reference)
            if args.input_tokenization_reference else
            output_dir / f"{args.token_pair_label}.input-tokenization.json")


def input_preparation_signature(args: argparse.Namespace) -> dict[str, Any]:
    names = {"engine", "model_name", "served_model_name", "model_dir", "dataset_root", "dataset_repo",
             "dataset_split", "dataset_path", "dataset_config", "disable_dataset_shuffle",
             "data_source", "workload", "seed", "sample_limit", "row_offset", "temperature", "stream",
             "server_extra_args", "tensor_parallel_size", "enforce_eager",
             "max_input_tokens", "min_input_tokens", "max_tokens", "max_model_len",
             "context_window_limit", "chat_template_margin_tokens", "request_concurrency",
             "trust_remote_code", "source_manifest", "workset_min_tokens", "workset_max_sources",
             "hot_source_count", "cold_requests_per_hot"}
    return {key: manifest_arg_value(value) for key, value in vars(args).items()
            if key in names or key.startswith(("ldqa_", "mrc_", "scbench_", "sharegpt_", "longbench_"))}


def prepared_trace(args: argparse.Namespace, candidate: tuple) -> dict[str, Any]:
    prompts, fill, batches, sources = candidate
    return {"signature": args.preparation_signature,
            "local_prepared_peak_tokens": args.prepared_input_peak_tokens,
            "max_model_len": args.max_model_len,
            "prompts": [prompt_record_for_trace(p) for p in prompts],
            "fill": [prompt_record_for_trace(p) for p in fill],
            "batches": None if batches is None else [
                [prompt_record_for_trace(p) for p in batch] for batch in batches],
            "sources": [asdict(source) for source in sources]}


def load_prepared_trace(trace: dict, args: argparse.Namespace) -> tuple:
    if trace["signature"] != args.preparation_signature:
        raise PromptTokenMismatch("Prepared input settings changed; use a new run ID")
    return ([PromptRecord(**p) for p in trace["prompts"]],
            [PromptRecord(**p) for p in trace["fill"]],
            None if trace["batches"] is None else [
                [PromptRecord(**p) for p in batch] for batch in trace["batches"]],
            [SourceText(**source) for source in trace["sources"]])


def calibrate_engine_inputs(
    args: argparse.Namespace, engine: Engine, local_tokenizer: Any,
    binding: dict[str, Any], diagnostics_path: Path,
    reference_path: Path,
) -> tuple[list[PromptRecord], list[PromptRecord], list[list[PromptRecord]] | None,
           list[SourceText], list[PromptRecord]]:
    """Certify final local drafts once per server; refit only overflowing groups."""
    server = ServerChatPreflight(
        local_tokenizer, engine=engine, base_url=f"http://{args.host}:{args.port}",
        model=args.served_model_name, request_json=http_request_json,
        timeout_s=min(60.0, args.request_timeout_s),
    )
    report: dict[str, Any] = {"endpoint": server.url, "outcome": "preparing", "records": []}
    prompts, fill, batches, prepared_sources = binding["prepared"]
    records = prompts + fill + [p for batch in (batches or []) for p in batch]
    groups: dict[str, list[PromptRecord]] = {}
    for record in records:
        groups.setdefault(record.input_group_id, []).append(record)
    source_indices = {source.source_id: i for i, source in enumerate(prepared_sources)}
    replacements: dict[str, PromptRecord] = {}
    prepared_sources = list(prepared_sources)

    def certify_group(group: list[PromptRecord], *, warmup: bool = False) -> list[PromptRecord]:
        # Each attempt verifies every final turn/question, not just an assumed
        # longest one. Fitting never calls this server through a tokenizer proxy.
        max_attempts = 3
        for attempt in range(max_attempts):
            observations = [server.inspect(record) for record in group]
            window = min(args.max_model_len, server.max_model_len or args.max_model_len)
            output = 1 if warmup else args.max_tokens
            ceiling = min(args.lmcache_chunk_size - 1 if warmup else args.selection_input_cap_tokens,
                          window - output)
            minimum = 0 if warmup else args.min_input_tokens
            for observation in observations:
                report["records"].append({**observation.diagnostics, "attempt": attempt,
                                          "accepted_input_ceiling": ceiling})
            if any(len(observation.ids) < minimum for observation in observations):
                raise ValueError("Selected request is below the server-tokenized minimum")
            excess = max(len(observation.ids) - ceiling for observation in observations)
            if excess <= 0:
                result = []
                previous: list[int] | None = None
                for record, observation in zip(group, observations, strict=True):
                    shared = None
                    if not warmup and args.workload == "multi-round-chat" and previous is not None:
                        shared = next((i for i, (a, b) in enumerate(zip(previous, observation.ids)) if a != b),
                                      min(len(previous), len(observation.ids)))
                    ready = observation.prepare(max_tokens=output, temperature=args.temperature,
                                                stream=args.stream, seed=args.seed)
                    result.append(replace(
                        record, messages=observation.payload["messages"],
                        input_tokens=ready.input_tokens, local_input_tokens=observation.local_count,
                        request_sha256=ready.request_sha256, server_token_sha256=ready.server_token_sha256,
                        request_body_sha256=ready.request_body_sha256, prepared_request=ready, previous_request_shared_tokens=shared,
                        chunk_aligned_shared_tokens=None if shared is None else
                        shared // args.lmcache_chunk_size * args.lmcache_chunk_size,
                    ))
                    previous = observation.ids
                return result
            if attempt + 1 == max_attempts or (binding.get("certified", False) and not warmup):
                raise ValueError("Server-tokenized request exceeds the paired input budget/window")
            local_cap = max(observation.local_count for observation in observations) - excess
            if local_cap <= 0:
                raise ValueError("Serving window cannot fit the preserved request structure")
            if warmup:
                fitted, count = fit_messages_to_max_input(local_tokenizer, group[0].messages, local_cap)
                group = [replace(group[0], messages=fitted, prompt=messages_to_text(fitted), input_tokens=count)]
                continue
            index = source_indices[group[0].input_group_id]
            source = prepared_sources[index]
            fitting_args = argparse.Namespace(**vars(args))
            fitting_args.max_input_tokens = min(args.selection_input_cap_tokens, local_cap)
            if args.workload == "multi-round-chat":
                if args.data_source != "synthetic":
                    raise ValueError("Selected real conversation exceeds the serving budget; no cropping allowed")
                fitted = prepare_mrc_session(fitting_args, local_tokenizer, source, index)
                group = [replace(new, prompt_id=old.prompt_id)
                         for old, new in zip(group, fitted, strict=True)]
            else:
                if args.data_source not in {"synthetic", "scbench"}:
                    raise ValueError("Selected original document exceeds the serving budget; no cropping allowed")
                fitted_source = prepare_ldqa_source(fitting_args, local_tokenizer, source)
                if fitted_source is None:
                    raise ValueError("Selected document cannot meet the serving input budget")
                fitted_source = replace(fitted_source, original_text_tokens=source.original_text_tokens)
                prepared_sources[index] = fitted_source
                # Preserve the already frozen hot/cold order and repeated IDs;
                # refit each request's body without rerunning global scheduling.
                group = [replace(
                    document_record(fitting_args, local_tokenizer, fitted_source,
                                    record.source_query_index),
                    prompt_id=record.prompt_id, workset_role=record.workset_role)
                    for record in group]
        raise AssertionError("Unreachable calibration state")

    try:
        for group in groups.values():
            replacements.update((record.prompt_id, record) for record in certify_group(group))
        prompts = [replacements[p.prompt_id] for p in prompts]
        fill = [replacements[p.prompt_id] for p in fill]
        batches = None if batches is None else [[replacements[p.prompt_id] for p in batch] for batch in batches]
        candidate = (prompts, fill, batches, prepared_sources)
        records = prompts + fill + [p for batch in (batches or []) for p in batch]
        args.actual_input_peak_tokens = max(p.input_tokens for p in records)
        warmup = [certify_group([record], warmup=True)[0]
                  for record in make_engine_warmup_prompt_records(args, local_tokenizer)]
        verify_input_reference(reference_path, records, prepared_trace(args, candidate))
        binding.update(prepared=candidate, certified=True)
        report.update(outcome="ready", actual_input_peak_tokens=args.actual_input_peak_tokens,
                      selection_input_cap_tokens=args.selection_input_cap_tokens,
                      max_model_len=args.max_model_len)
        return prompts, fill, batches, prepared_sources, warmup
    except BaseException as error:
        report.update(outcome="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["http_calls"] = server.http_calls
        write_json(diagnostics_path, report)


def run_engine_scenario(
    args: argparse.Namespace,
    *,
    engine: Engine,
    scenario: Scenario,
    model_dir: Path,
    output_dir: Path,
    tokenizer: Any,
    input_binding: dict[str, Any],
) -> tuple[list[IterationMetric], list[RequestMetric], dict[str, Any]]:
    tlrc_enabled = scenario == "tlrc"
    scenario_dir = output_dir / args.token_pair_label / scenario
    logs_dir = scenario_dir / "logs"
    tmp_dir = scenario_dir / "tmp"
    l2_path = scenario_dir / "lmcache_l2_fs"
    prepare_clean_dir(scenario_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prepare_clean_dir(l2_path)

    lmcache_proc: ManagedProcess | None = None
    engine_proc: ManagedProcess | None = None
    scenario_manifest: dict[str, Any] | None = None
    owned_processes: list[tuple[str, ManagedProcess | None]] = []
    owned_receivers: list[StoreCompletionReceiver] = []
    store_completion: StoreCompletionReceiver | None = None
    requests_started = False
    completion_confirmed = False
    completion_path = scenario_dir / "store_completion.json"
    progress: dict[str, Any] = {"stage": "startup", "persisted_request_count": 0}
    audit: RuntimeLogAudit | None = None
    measurement_started = False
    validity: dict[str, Any] = {
        "schema_version": 1, "valid": False, "measurement_complete": False,
        "measurement_runtime_error_count": 0, "errors": [],
    }

    try:
        lmcache_proc, engine_proc, startup, store_completion = start_engine_services(
            args, engine=engine, scenario=scenario, model_dir=model_dir,
            scenario_dir=scenario_dir, logs_dir=logs_dir, tmp_dir=tmp_dir, l2_path=l2_path,
            owned_processes=owned_processes, owned_receivers=owned_receivers)
        audit = RuntimeLogAudit({"lmcache": lmcache_proc.log_path, engine: engine_proc.log_path})
        audit.check("premeasurement")
        settle_options = {"process": lmcache_proc,
                          "diagnostics_path": scenario_dir / "storage_status.jsonl"}

        def wait_request_stores(boundary: str) -> float:
            """Native request lifecycle acknowledgment, before controller drain."""
            nonlocal completion_confirmed
            if store_completion is None:
                write_json(completion_path, {
                    "status": "unverified", "engine": engine,
                    "reason": "This engine has no configured native request-store completion notification",
                    "boundary": boundary})
                return 0.0
            started = time.perf_counter()
            try:
                result = store_completion.wait(
                    timeout_s=args.request_timeout_s,
                    processes=[(engine, engine_proc), ("lmcache", lmcache_proc)],
                    boundary=boundary)
                write_json(completion_path, result)
                completion_confirmed = True
            except Exception:
                write_json(completion_path, {**store_completion.summary(),
                                            "status": "unconfirmed", "boundary": boundary})
                raise
            return (time.perf_counter() - started) * 1000.0

        progress["stage"] = "input_tokenization"
        prompts, fill_prompts, prepared_mrc_batches, _sources, engine_warmup_prompts = (
            calibrate_engine_inputs(
                args, engine, tokenizer, input_binding,
                scenario_dir / "input_tokenization.json",
                input_reference_path(args, output_dir),
            )
        )

        workset_records = fill_prompts if args.workload == "long-doc-qa" else [
            record for batch in (prepared_mrc_batches or []) for record in batch]
        workset = source_workset_evidence(args, tokenizer, _sources, records=workset_records)
        workset.update(hot_source_count=args.hot_source_count,
                       hot_source_ids=[source.source_id for source in _sources[:args.hot_source_count]],
                       cold_source_count=(len(_sources) - args.hot_source_count
                                          if args.workload == "long-doc-qa" else None),
                       cold_requests_per_hot=args.cold_requests_per_hot,
                       fill_order="cold_then_hot" if args.workload == "long-doc-qa" else None,
                       chat_schedule=args.mrc_schedule_policy if args.workload == "multi-round-chat" else None,
                       gpu_cache_policy="native_cooperation",
                       request_roles=dict(Counter(record.workset_role for record in
                           (prompts if args.workload == "long-doc-qa" else workset_records))),
                       budget_interpretation="Token pressure proxy; shared subprefixes are not subtracted and hybrid GPU cache bytes are not inferred",
                       selection_policy="fixed_before_measurement; no capacity or codec feedback")
        write_json(scenario_dir / "workset.json", workset)
        progress["stage"] = "engine_warmup"
        requests_started = True
        run_warmup_prompts(
            args=args,
            scenario=scenario,
            engine=engine,
            iteration=0,
            prompts=engine_warmup_prompts,
            base_url=f"http://{args.host}:{args.port}",
            store_completion=store_completion,
        )
        progress["stage"] = "warmup_request_store_completion"
        wait_request_stores("warmup")
        progress["stage"] = "warmup_storage_settle"
        settle_lmcache_storage(args, **settle_options)
        progress["stage"] = "warmup_cache_cleanup"
        warmup_cleanup = clear_lmcache_l1_after_engine_warmup(args, **settle_options)
        engine_warmup_cleanup = clear_vllm_warmup_cache(args) if engine == "vllm" else None
        write_json(scenario_dir / "engine_warmup_cache.json", engine_warmup_cleanup)
        engine_kv_capacity = read_engine_kv_capacity(args, engine)
        write_json(scenario_dir / "engine_kv_capacity.json", engine_kv_capacity)
        # Capacity is evidence for interpretation, never a pass/fail condition.
        validity["gpu_capacity_record"] = "engine_kv_capacity.json"

        all_iter: list[IterationMetric] = []
        all_req: list[RequestMetric] = []
        validate_lmcache_metrics_available(
            engine=engine,
            scenario=scenario,
            phase="baseline",
            iteration=0,
            status=warmup_cleanup.status,
        )
        observed_policy = warmup_cleanup.status.get("storage_manager", {}).get("policy_optimizations")
        startup["observed_policy_optimizations"] = observed_policy
        write_json(scenario_dir / "startup.json", startup)
        if observed_policy is not args.policy_optimizations:
            raise BenchmarkValidityError(
                "LMCache policy_optimizations does not match the requested boolean: "
                f"requested={args.policy_optimizations!r}, observed={observed_policy!r}")
        validate_cold_storage_baseline(warmup_cleanup.status)
        previous_lmcache_status = warmup_cleanup.status
        lookup_metrics_path = scenario_dir / "lookup_metrics.jsonl"
        lookup_baseline_diagnostics: dict[str, Any] = {}
        previous_lmcache_status["benchmark_lookup_counters"] = read_lookup_counters(
            args, fresh_server=True, process=lmcache_proc,
            diagnostics_path=lookup_metrics_path,
            context={"model": args.model_name, "scenario": scenario,
                     "phase": "warmup", "iteration": 0},
            diagnostic_summary=lookup_baseline_diagnostics,
        )
        previous_lmcache_status["benchmark_lookup_diagnostics"] = lookup_baseline_diagnostics
        engine_metrics_path = scenario_dir / "engine_metrics.jsonl"
        previous_engine_cache = read_cache_counters(
            args, engine, len(engine_warmup_prompts), process=engine_proc,
            diagnostics_path=engine_metrics_path,
            context={"scenario": scenario, "phase": "warmup", "iteration": 0})
        expected_engine_requests = (
            len(engine_warmup_prompts) if previous_engine_cache is None
            else previous_engine_cache["completed_requests"])
        continuous_started_at: float | None = None
        continuous_ok_request_count = 0
        mrc_batches = prepared_mrc_batches
        if args.workload == "multi-round-chat" and mrc_batches is None:
            raise ValueError("MRC trace must be prepared before starting serving processes")

        def append_measured_pass(
            *,
            phase: str,
            storage_mode: StorageMode,
            iteration: int,
            pass_prompts: Sequence[PromptRecord],
            settle_after: bool,
            notes: str,
        ) -> None:
            nonlocal previous_lmcache_status, previous_engine_cache, continuous_ok_request_count
            nonlocal expected_engine_requests
            nonlocal completion_confirmed
            completion_confirmed = False
            progress.update(stage="requests", phase=phase, iteration=iteration,
                            pass_requests_persisted=False, pass_request_count=None,
                            foreground_wall_ms=None)
            req_metrics, wall_ms = run_workload_batch(
                args=args,
                scenario=scenario,
                engine=engine,
                phase=phase,
                iteration=iteration,
                prompts=pass_prompts,
                base_url=f"http://{args.host}:{args.port}",
                prepared_mrc_batches=mrc_batches,
                store_completion=store_completion,
            )
            post_request_started = time.perf_counter()
            # Preserve completed foreground observations even when the storage
            # drain or subsequent metrics validation fails. These rows alone do
            # not establish a committed storage window or a successful case.
            progress["stage"] = "persist_requests"
            with (output_dir / "requests.jsonl").open("a", encoding="utf-8") as handle:
                for metric in req_metrics:
                    handle.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")
            all_req.extend(req_metrics)
            progress.update(pass_requests_persisted=True,
                            persisted_request_count=len(all_req),
                            pass_request_count=len(req_metrics), foreground_wall_ms=wall_ms)
            if any(metric.input_validation_error for metric in req_metrics):
                progress["stage"] = "input_validation_failed"
                raise PromptTokenMismatch(
                    "Measured tokenization differs from preflight; requests persisted, "
                    "stopping further passes"
                )
            if any(not metric.ok for metric in req_metrics):
                raise BenchmarkValidityError("A measured request failed; request-store completion is unconfirmed")
            ok_request_count = sum(item.ok for item in req_metrics)
            expected_engine_requests += ok_request_count
            # QA retains its existing per-pass boundary. Continuous chat waits
            # only at its final window, preserving asynchronous inter-pass work.
            request_store_wait_ms = 0.0
            if settle_after:
                progress["stage"] = "request_store_completion"
                request_store_wait_ms = wait_request_stores(f"{phase}:{iteration}")
            progress["stage"] = "storage_settle"
            settle_result = settle_lmcache_storage(args, **settle_options) if settle_after else None
            status = (
                settle_result.status
                if settle_result is not None
                else None
            )
            if storage_mode == "quiescent":
                assert settle_result is not None
                committed_request_count: int | None = ok_request_count
                # Persistence may overlap asynchronous storage work; include
                # that interval in committed throughput rather than hiding it.
                committed_wall_ms: float | None = (
                    wall_ms + (time.perf_counter() - post_request_started) * 1000.0
                )
                storage_metric_scope = "quiescent_pass"
            else:
                continuous_ok_request_count += ok_request_count
                if settle_result is None:
                    committed_request_count = None
                    committed_wall_ms = None
                    storage_metric_scope = "continuous_progress"
                else:
                    assert continuous_started_at is not None
                    committed_request_count = continuous_ok_request_count
                    committed_wall_ms = (
                        time.perf_counter() - continuous_started_at
                    ) * 1000.0
                    storage_metric_scope = "continuous_final"
            progress["stage"] = "metrics"
            if status is not None:
                lookup_diagnostics: dict[str, Any] = {}
                status["benchmark_lookup_counters"] = read_lookup_counters(
                    args, process=lmcache_proc, diagnostics_path=lookup_metrics_path,
                    context={"model": args.model_name, "scenario": scenario,
                             "phase": phase, "iteration": iteration,
                             "scope": storage_metric_scope},
                    minimum_counters=previous_lmcache_status.get("benchmark_lookup_counters"),
                    diagnostic_summary=lookup_diagnostics,
                )
                status["benchmark_lookup_diagnostics"] = lookup_diagnostics
                if lookup_delta(status, previous_lmcache_status) is None:
                    if status["benchmark_lookup_counters"] is None:
                        reason = lookup_diagnostics.get("last_reason", lookup_diagnostics.get("outcome"))
                    else:
                        reason = "previous_snapshot_unavailable"
                    notes += f"; lookup_accounting={reason}; diagnostics={path_for_record(lookup_metrics_path)}"
                validate_lmcache_metrics_available(
                    engine=engine,
                    scenario=scenario,
                    phase=phase,
                    iteration=iteration,
                    status=status,
                )
            # Continuous chat must not gain a metrics-polling barrier between
            # passes. Its final counter delta spans the complete window, just
            # like the LMCache storage counters.
            engine_cache = read_cache_counters(
                args, engine, expected_engine_requests, process=engine_proc,
                diagnostics_path=engine_metrics_path,
                context={"scenario": scenario, "phase": phase, "iteration": iteration,
                         "scope": storage_metric_scope},
                minimum_counters=previous_engine_cache,
            ) if status is not None else None
            progress["stage"] = "record_iteration"
            all_iter.append(
                aggregate_iteration(
                    scenario=scenario,
                    engine=engine,
                    args=args,
                    tlrc_enabled=tlrc_enabled,
                    phase=phase,
                    storage_mode=storage_mode,
                    storage_metric_scope=storage_metric_scope,
                    iteration=iteration,
                    request_metrics=req_metrics,
                    wall_ms=wall_ms,
                    storage_settle_ms=(
                        None if settle_result is None else settle_result.elapsed_ms
                    ),
                    storage_settle_poll_count=(
                        None if settle_result is None else settle_result.poll_count
                    ),
                    committed_request_count=committed_request_count,
                    committed_wall_ms=committed_wall_ms,
                    lmcache_status=status,
                    previous_lmcache_status=previous_lmcache_status,
                    l2_path=l2_path if settle_result is not None else None,
                    engine_pid=engine_proc.pid if settle_result is not None else None,
                    lmcache_pid=(
                        None
                        if settle_result is None or lmcache_proc is None
                        else lmcache_proc.pid
                    ),
                    notes=notes,
                    engine_cache_counters=engine_cache,
                    previous_engine_cache_counters=previous_engine_cache,
                )
            )
            all_iter[-1].request_store_wait_ms = request_store_wait_ms if settle_after else None
            all_iter[-1].request_store_completion = (
                "confirmed" if store_completion is not None and settle_after else
                "deferred" if store_completion is not None else "unverified")
            with (output_dir / "engine_cache_counters.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"scenario": scenario, "phase": phase, "iteration": iteration,
                                         "scope": storage_metric_scope,
                                         "expected_completed_requests": expected_engine_requests,
                                         "current": engine_cache, "previous": previous_engine_cache}) + "\n")
            if status is not None:
                previous_engine_cache = engine_cache
            if status is not None:
                with (output_dir / "telemetry.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"scenario": scenario, "phase": phase, "iteration": iteration,
                                             "recorded_at_unix_ns": time.time_ns(),
                                             "status": status}, ensure_ascii=False) + "\n")
                previous_lmcache_status = status
            if settle_after:
                audit.check("measurement")

        audit.check("premeasurement")
        measurement_started = True
        if args.workload == "long-doc-qa":
            if not fill_prompts:
                raise RuntimeError(
                    "long-doc-qa requires a non-empty measured fill round"
                )
            for iteration in range(1, args.iters + 1):
                is_fill = iteration == 1
                append_measured_pass(
                    phase="fill" if is_fill else "reuse",
                    storage_mode="quiescent",
                    iteration=iteration,
                    pass_prompts=fill_prompts if is_fill else prompts,
                    settle_after=True,
                    notes=(
                        "measured document-prime round; storage is committed before "
                        "the terminal status snapshot"
                        if is_fill
                        else "measured document-query reuse round; storage is "
                        "committed before the terminal status snapshot"
                    ),
                )
        elif args.workload == "multi-round-chat":
            continuous_started_at = time.perf_counter()
            for iteration in range(1, args.iters + 1):
                final_iteration = iteration == args.iters
                append_measured_pass(
                    phase="continuous",
                    storage_mode="continuous",
                    iteration=iteration,
                    pass_prompts=prompts,
                    settle_after=final_iteration,
                    notes=(
                        "continuous MRC progress snapshot; asynchronous storage "
                        "remains eligible to overlap the next pass"
                        if not final_iteration
                        else "final MRC pass followed by one storage drain; committed "
                        "metrics cover the complete continuous window"
                    ),
                )
        else:  # pragma: no cover
            raise ValueError(f"Unsupported workload: {args.workload}")

        audit.check("measurement")
        write_json(scenario_dir / "recovery_coverage.json", build_recovery_coverage(
            scenario=scenario, workload=args.workload,
            requests=[asdict(record) for record in all_req],
            windows=[asdict(record) for record in all_iter], scenario_dir=scenario_dir))
        validity["measurement_complete"] = True
        storage_mode: StorageMode = (
            "quiescent" if args.workload == "long-doc-qa" else "continuous"
        )
        scenario_manifest = {
            "startup": startup,
            "engine_cache_policy": "native_cooperation",
            "policy_optimizations": args.policy_optimizations,
            "input_tokenization": path_for_record(scenario_dir / "input_tokenization.json"),
            "workset": path_for_record(scenario_dir / "workset.json"),
            "recovery_coverage": path_for_record(scenario_dir / "recovery_coverage.json"),
            "request_store_completion": path_for_record(completion_path),
            "actual_input_peak_tokens": args.actual_input_peak_tokens,
            "engine_warmup_cache_cleanup": engine_warmup_cleanup,
            "lmcache_chunk_size": args.lmcache_chunk_size,
            "engine_kv_capacity": engine_kv_capacity,
            "scenario": scenario,
            "engine": engine,
            "workload": args.workload,
            "data_source": args.data_source,
            "tlrc_enabled": tlrc_enabled,
            "token_pair_label": args.token_pair_label,
            "max_input_tokens": args.max_input_tokens,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "storage_mode": storage_mode,
            "measured_pass_count": args.iters,
            "engine_warmup_request_count": len(engine_warmup_prompts),
            "engine_warmup_max_input_tokens": max(
                prompt.input_tokens for prompt in engine_warmup_prompts
            ),
            "engine_warmup_below_lmcache_chunk": True,
            "engine_warmup_l1_cleared": True,
            "fill_prompt_count": len(fill_prompts),
            "lmcache_log": path_for_record(lmcache_proc.log_path)
            if lmcache_proc is not None
            else None,
            "engine_log": path_for_record(engine_proc.log_path),
            "l2_path": path_for_record(l2_path),
            "l2_fs_cleaned": False,
        }
        return all_iter, all_req, scenario_manifest
    except BaseException as error:
        validity["errors"].append({"stage": progress["stage"], "source": "benchmark", "message": str(error)})
        failure = {"scenario": scenario, "engine": engine,
                   "token_pair_label": args.token_pair_label,
                   "recorded_at_unix_ns": time.time_ns(), **progress,
                   "error_type": type(error).__name__, "error": str(error),
                   "cause": None if error.__cause__ is None else repr(error.__cause__),
                   "committed_window_valid": False}
        try:
            write_json(scenario_dir / "failure.json", failure)
        except OSError as write_error:
            print(f"Could not write scenario failure record: {write_error}; original error: {error!r}",
                  file=sys.stderr)
        raise
    finally:
        if audit is not None:
            try:
                audit.scan("measurement" if measurement_started else "premeasurement", final=True)
            except Exception as error:
                validity["errors"].append({"stage": "log_validation", "source": "benchmark", "message": str(error)})
        # The registry also retains handles from partially failed startup attempts.
        owned_processes.extend([("lmcache", lmcache_proc), (engine, engine_proc)])

        def drain_after_engine_exit() -> None:
            if lmcache_proc is None or lmcache_proc.poll() is not None:
                return
            if store_completion is not None and requests_started and not completion_confirmed:
                raise RuntimeError("Request-store receipts were not confirmed; keep LMCache and its files for inspection")
            if store_completion is not None and requests_started:
                final_receipts = store_completion.summary()
                if (final_receipts["error"] is not None or final_receipts["missing"]
                        or final_receipts["unregistered_receipt_requests"]):
                    write_json(completion_path, {**final_receipts, "status": "unconfirmed",
                                                "boundary": "post_engine"})
                    raise RuntimeError("Final request-store receipt accounting is incomplete or ambiguous")
                write_json(completion_path, {**final_receipts, "status": "ready",
                                            "boundary": "post_engine"})
            terminal = settle_lmcache_storage(
                args, process=lmcache_proc,
                diagnostics_path=scenario_dir / "shutdown_storage_status.jsonl")
            # Unregistration is additional lifecycle evidence, never a substitute
            # for the request-store receipts collected while workers were alive.
            registered = terminal.status.get("registered_gpu_ids")
            if engine == "vllm" and registered != []:
                raise RuntimeError(f"Engine exited without confirmed KV unregistration: {registered!r}")

        cleanup = cleanup_engine_scenario(
            owned_processes, scenario_dir=scenario_dir, l2_path=l2_path,
            keep_l2=args.keep_lmcache_l2_fs, compiler_cache=tmp_dir / "compiler_cache",
            before_lmcache_stop=drain_after_engine_exit)
        receiver_errors = []
        live_producer = any(not item["stopped"] for item in cleanup["processes"]
                            if item["name"] != "lmcache")
        for receiver in ([] if live_producer else owned_receivers):
            try:
                receiver.close()
            except Exception as error:
                receiver_errors.append(str(error))
        if live_producer and owned_receivers:
            cleanup["receipt_receiver_status"] = "retained_while_runner_alive; producer tree did not stop"
            write_json(scenario_dir / "cleanup.json", cleanup)
        if receiver_errors:
            cleanup["errors"].extend(f"Store receipt receiver: {error}" for error in receiver_errors)
            cleanup["complete"] = False
            write_json(scenario_dir / "cleanup.json", cleanup)
        if audit is not None:
            try:
                audit.scan("shutdown", final=True)
            except Exception as error:
                validity["shutdown_log_error"] = str(error)
            validity["errors"].extend(e for e in audit.errors if e["stage"] != "shutdown")
            validity["shutdown_errors"] = [e for e in audit.errors if e["stage"] == "shutdown"]
            validity["measurement_runtime_error_count"] = sum(e["stage"] == "measurement" for e in audit.errors)
        validity["cleanup_complete"] = cleanup["complete"]
        validity["valid"] = (validity["measurement_complete"] and cleanup["complete"] and not validity["errors"])
        write_json(scenario_dir / "validity.json", validity)
        if scenario_manifest is not None:
            scenario_manifest["validity"] = validity
            scenario_manifest["cleanup"] = cleanup
            scenario_manifest["l2_fs_cleaned"] = cleanup["l2_status"] == "removed"
            if not cleanup["complete"]:
                scenario_manifest["l2_fs_cleanup_error"] = "; ".join(cleanup["errors"])
            if validity["errors"]:
                failure = {"scenario": scenario, "engine": engine, "stage": "final_validation",
                           "error": validity["errors"][0]["message"], "committed_window_valid": False}
                write_json(scenario_dir / "failure.json", failure)
                raise BenchmarkValidityError(failure["error"])


def add_common_args(
    parser: argparse.ArgumentParser, *, engine: Engine = "vllm",
) -> argparse.ArgumentParser:
    parser.allow_abbrev = False
    parser.set_defaults(engine=engine)
    parser.add_argument("--policy-optimizations", action=argparse.BooleanOptionalAction,
                        default=False, help="Enable optional host/adapter optimizations for both variants")
    context_flag = "--max-model-len" if engine == "vllm" else "--context-length"
    tp_flag = "--tensor-parallel-size" if engine == "vllm" else "--tp-size"
    hidden = {"help": argparse.SUPPRESS}
    if engine == "vllm":
        parser.add_argument("--shutdown-timeout", type=positive_int,
                            default=DEFAULT_VLLM_SHUTDOWN_TIMEOUT_SECONDS,
                            help="Native vLLM graceful shutdown budget in seconds")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--input-tokenization-reference", type=str, default=None,
                        help="Shared immutable input fingerprints for paired serving runs")
    parser.add_argument("--model-dir", type=str, default="model", **hidden)
    parser.add_argument("--dataset-root", type=str, default="dataset", **hidden)
    parser.add_argument("--dataset-repo", type=str, default=None, **hidden)
    parser.add_argument("--dataset-path", type=str, default=None, help="Local dataset file path for ShareGPT/custom JSON/JSONL sources.")
    parser.add_argument("--dataset-config", type=str, default=None, **hidden)
    parser.add_argument("--source-manifest", type=str, default=None,
                        help="Fixed prepared source JSON; required by real-data matrix cases")
    parser.add_argument("--dataset-split", type=str, default=DEFAULT_DATASET_SPLIT, **hidden)
    parser.add_argument(
        "--workload",
        choices=list(DEFAULT_REQUEST_CONCURRENCY),
        default="long-doc-qa",
        help=(
            "Request structure. long-doc-qa asks multiple questions over each "
            "source document; multi-round-chat runs stateful chat sessions."
        ),
    )
    parser.add_argument(
        "--data-source",
        choices=["synthetic", "scbench", "longbench", "sharegpt"],
        default="synthetic",
        help=(
            "Text source for the workload. synthetic is LMCache-style controlled text; "
            "scbench uses SharedContextBench; longbench uses LongBench-v2; "
            "sharegpt uses ShareGPT conversation JSON for multi-round-chat."
        ),
    )
    parser.add_argument("--sample-limit", type=positive_int, default=None,
                        help="Minimum source count when a workset token floor is specified; otherwise exact count")
    parser.add_argument("--workset-min-tokens", type=nonnegative_int, default=0,
                        help="Frozen selection's minimum aggregate reusable input tokens; never a GPU memory limit")
    parser.add_argument("--workset-max-sources", type=positive_int, default=4096,
                        help="Bound offline source selection; fail if the workset target cannot be reached")
    parser.add_argument("--hot-source-count", type=nonnegative_int, default=0,
                        help="QA documents kept hot by repeated requests among the cold round-robin stream")
    parser.add_argument("--cold-requests-per-hot", type=positive_int, default=3)
    parser.add_argument("--row-offset", type=nonnegative_int, default=0, **hidden)
    parser.add_argument("--seed", type=int, default=42, **hidden)
    parser.add_argument("--disable-dataset-shuffle", action="store_true", **hidden)
    parser.add_argument("--prompt-fields", type=str, nargs="*", default=None, **hidden)
    parser.add_argument("--min-input-tokens", type=nonnegative_int, default=0, **hidden)
    parser.add_argument(
        "--token-pairs",
        dest="token_pair_specs",
        type=str,
        nargs="+",
        default=list(DEFAULT_TOKEN_PAIR_SPECS),
        help=(
            "One or more '(max_input_tokens,max_output_tokens)' pairs. "
            "Examples: --token-pairs '(32768,1024),(8192,1024)' or "
            "--token-pairs '(32768,1024)' '(8192,1024)'."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0, **hidden)
    parser.add_argument(
        "--iters",
        type=positive_int,
        default=3,
        help=(
            "Exact number of measured passes. Long-doc-qa uses pass 1 for the "
            "document fill and passes 2..N for quiescent reuse; multi-round-chat "
            "uses all N passes in one continuous storage window. Engine warmup is "
            "fixed, unmeasured, and cleared before pass 1."
        ),
    )
    parser.add_argument("--request-concurrency", type=positive_int, default=None,
                        help="Request limit; defaults to 1 for long-doc-qa and 4 for multi-round-chat")
    parser.add_argument("--request-timeout-s", type=positive_float, default=900.0, **hidden)
    parser.add_argument("--lookup-metrics-timeout-s", type=lookup_metrics_timeout,
                        default=DEFAULT_LOOKUP_METRICS_TIMEOUT_S,
                        help="LMCache lookup counter stabilization budget in seconds (outside timing)")
    parser.add_argument("--no-stream", dest="stream", action="store_false", default=True, **hidden)
    parser.add_argument("--trust-remote-code", action="store_true", **hidden)
    parser.add_argument("--run-id", type=str, default=None, **hidden)
    parser.add_argument("--output-dir", type=str, default=None, **hidden)
    parser.add_argument("--host", type=str, default="127.0.0.1", **hidden)
    parser.add_argument("--port", type=int, default=8000, **hidden)
    parser.add_argument("--served-model-name", type=str, default=None, **hidden)
    parser.add_argument("--cuda-visible-devices", type=str, default=None, **hidden)
    parser.add_argument(context_flag, dest="max_model_len", metavar="TOKENS", type=positive_int, default=None)
    parser.add_argument("--context-window-limit", type=positive_int, default=131072,
                        help="Maximum total prompt+output window; actual server window is sized from prepared inputs")
    parser.add_argument("--longbench-target-tokens", type=positive_int, default=102400,
                        help="Rank original LongBench bodies by distance to this token count")
    parser.add_argument(
        "--chat-template-margin-tokens",
        type=nonnegative_int,
        default=DEFAULT_CHAT_TEMPLATE_MARGIN_TOKENS,
        **hidden,
    )
    parser.add_argument(tp_flag, dest="tensor_parallel_size", metavar="SIZE", type=positive_int, default=None)
    parser.set_defaults(gpu_memory_utilization=None, kv_cache_memory_bytes=None,
                        mem_fraction_static=None, sglang_page_size=32, enforce_eager=False)
    if engine == "vllm":
        parser.add_argument("--gpu-memory-utilization", type=float, default=None)
        parser.add_argument("--kv-cache-memory-bytes", type=positive_int, default=None,
                            help="Explicit vLLM GPU KV budget in bytes; default uses native automatic sizing")
        parser.add_argument("--enforce-eager", action="store_true", **hidden)
    else:
        parser.add_argument("--mem-fraction-static", type=float, default=None)
        parser.add_argument("--page-size", dest="sglang_page_size", metavar="SIZE", type=positive_int, default=32)
    parser.add_argument("--engine-startup-timeout-s", type=positive_float, default=900.0, **hidden)
    parser.add_argument("--server-extra-args", nargs=argparse.REMAINDER, default=[], **hidden)

    parser.add_argument(
        "--ldqa-document-length",
        type=nonnegative_int,
        default=0,
        help=(
            "Synthetic document source size before full-request fitting. "
            "0 uses 10000 synthetic tokens. Real document bodies are always preserved."
        ),
    )
    parser.add_argument(
        "--ldqa-query-per-document",
        type=positive_int,
        default=2,
        help=(
            "Minimum questions per source document. For SCBench rows with multi_turns, "
            "up to --ldqa-max-queries-per-document turns are used when available."
        ),
    )
    parser.add_argument(
        "--ldqa-max-queries-per-document",
        type=nonnegative_int,
        default=0,
        help=(
            "Optional cap on questions per document when the source exposes multiple turns. "
            "0 means no cap beyond the available turns."
        ),
    )
    parser.add_argument(
        "--ldqa-question-token-reserve",
        type=nonnegative_int,
        default=DEFAULT_LDQA_QUESTION_TOKEN_RESERVE,
        help=(
            "Synthetic-only body reserve when --ldqa-document-length is set. "
            "Every complete templated request is also checked against the input cap."
        ),
    )
    parser.add_argument("--ldqa-shuffle-policy", choices=["random", "tile"], default="tile", help="Request ordering: random or tile/round-by-round.")
    parser.add_argument("--scbench-task-filter", nargs="+", default=list(DEFAULT_SCBENCH_TASKS),
                        help="Explicit SCBench tasks; sample quotas are balanced across them")
    parser.add_argument("--scbench-source-ids", nargs="*", default=[],
                        help="Exact source IDs in one SCBench task; pass no values to use shortest-per-task selection")
    parser.add_argument("--scbench-overflow-body-tokens", type=nonnegative_int, default=102400,
                        help="Only over-budget SCBench requests: retain a body prefix up to this many tokens; 0 rejects overflow")
    parser.add_argument(
        "--scbench-samples-per-config",
        type=nonnegative_int,
        default=1,
        help=(
            "Per-task cap for SCBench sampling; default one shortest record per task. "
            "0 removes the cap but still balances the selected tasks."
        ),
    )

    parser.add_argument("--mrc-session-count", type=positive_int, default=None)
    parser.add_argument("--mrc-rounds", type=positive_int, default=3)
    parser.add_argument("--mrc-schedule-policy", choices=["round_robin", "session_burst", "random", "zipf"], default="round_robin", help="Controls chat reuse distance. round_robin matches multi-session serving; session_burst is a locality upper bound.")
    parser.add_argument("--mrc-min-history-turns", type=nonnegative_int, default=1,
                        help="Minimum original history pairs before the last measured ShareGPT rounds; all preceding pairs are retained")
    parser.add_argument("--mrc-shared-prompt-length", type=nonnegative_int, default=2000)
    parser.add_argument("--mrc-chat-history-length", type=nonnegative_int, default=0,
                        help="Synthetic history source size; 0 fills the input budget while reserving all later turns")
    parser.add_argument("--mrc-user-input-length", type=positive_int, default=50)
    parser.add_argument("--sharegpt-min-turns", type=nonnegative_int, default=2, **hidden)

    parser.add_argument("--lmcache-endpoint-args", type=lmcache_endpoint_arguments,
                        default={"host": "127.0.0.1", "port": 6555},
                        help='JSON argv for LMCache RPC --host/--port; engine endpoints use top-level --host/--port')
    parser.add_argument("--lmcache-connect-host", type=str, default="127.0.0.1", **hidden)
    parser.add_argument("--http-host", dest="lmcache_http_host", type=str, default="127.0.0.1", **hidden)
    parser.add_argument("--http-port", dest="lmcache_http_port", type=int, default=8080, **hidden)
    parser.add_argument("--lmcache-startup-timeout-s", type=positive_float, default=180.0, **hidden)
    parser.add_argument("--l1-size-gb", dest="lmcache_l1_size_gb", metavar="GIB", type=positive_float, default=20.0)
    parser.add_argument("--l1-read-ttl-seconds", dest="lmcache_l1_read_ttl_seconds", metavar="SECONDS", type=positive_int,
                        default=DEFAULT_LMCACHE_LOCK_TTL_SECONDS)
    parser.add_argument("--l1-write-ttl-seconds", dest="lmcache_l1_write_ttl_seconds", metavar="SECONDS", type=positive_int,
                        default=DEFAULT_LMCACHE_LOCK_TTL_SECONDS)
    parser.add_argument("--chunk-size", dest="lmcache_chunk_size", metavar="TOKENS_OR_AUTO", type=chunk_size_argument, default="auto",
                        help="Token chunk size, or auto: start at 256 and accept an engine-reported alignment with one pre-measurement restart")
    parser.add_argument("--eviction-policy", dest="lmcache_eviction_policy", choices=["LRU", "IsolatedLRU", "noop"], default="LRU", **hidden)
    parser.add_argument("--eviction-trigger-watermark", dest="lmcache_eviction_trigger_watermark", type=float, default=0.8, **hidden)
    parser.add_argument("--eviction-ratio", dest="lmcache_eviction_ratio", type=float, default=0.2, **hidden)
    parser.add_argument("--max-workers", dest="lmcache_max_workers", type=positive_int, default=1, **hidden)
    parser.add_argument("--max-gpu-workers", dest="lmcache_max_gpu_workers", type=positive_int, default=1, **hidden)
    parser.add_argument("--max-cpu-workers", dest="lmcache_max_cpu_workers", type=positive_int, default=1, **hidden)
    parser.add_argument("--lmcache-mq-timeout-s", type=positive_float, default=300.0, **hidden)
    parser.add_argument("--lmcache-log-level", type=str, default="INFO", **hidden)
    parser.add_argument(
        "--disable-observability",
        dest="disable_lmcache_prometheus_observability",
        action="store_true",
        default=False,
        **hidden,
    )
    parser.add_argument("--keep-lmcache-l2-fs", action="store_true", **hidden)

    parser.add_argument("--algorithm", choices=["ans", "bitcomp", "zstd"], default="ans")
    parser.add_argument("--codec-chunk-size", type=positive_int, default=None)

    return parser


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if type(args.policy_optimizations) is not bool:
        raise ValueError("policy_optimizations must be a boolean")
    if args.request_concurrency is None:
        args.request_concurrency = workload_request_concurrency(args.workload)
    args.lmcache_host = args.lmcache_endpoint_args["host"]
    args.lmcache_mp_port = args.lmcache_endpoint_args["port"]
    args.requested_lmcache_chunk_size = args.lmcache_chunk_size
    args.lmcache_chunk_size = 256 if args.lmcache_chunk_size == "auto" else args.lmcache_chunk_size
    if not float(args.lmcache_l1_size_gb).is_integer():
        raise ValueError("E2E requires an integer GiB CPU L1 budget so --l1-init-size-gb initializes the full cache before measurement")
    for name in ("gpu_memory_utilization", "mem_fraction_static"):
        value = getattr(args, name)
        if value is not None and not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    validate_server_extra_args(args.server_extra_args)
    if args.engine == "vllm":
        validate_store_receipt_topology(args.server_extra_args)
    if args.sample_limit is None:
        tasks = [args.dataset_config] if args.dataset_config else args.scbench_task_filter
        args.sample_limit = ((len(args.scbench_source_ids) if args.scbench_source_ids else len(tasks))
                             if args.data_source == "scbench" else 8)
    if max(args.sample_limit, args.mrc_session_count or 0) > args.workset_max_sources:
        raise ValueError("Minimum source count exceeds workset-max-sources")
    if args.hot_source_count:
        if args.workload != "long-doc-qa" or args.ldqa_shuffle_policy != "tile":
            raise ValueError("Hot/cold interleaving requires long-doc-qa with tile ordering")
        if args.hot_source_count >= args.sample_limit:
            raise ValueError("hot-source-count must be smaller than the minimum source count")
    args.model_dir = resolve_workspace_path(args.model_dir)
    args.dataset_root = resolve_workspace_path(args.dataset_root)
    args.dataset_repo_explicit = args.dataset_repo is not None
    if args.dataset_repo is None:
        if args.data_source == "scbench":
            args.dataset_repo = DEFAULT_SCBENCH_REPO
        elif args.data_source == "longbench":
            args.dataset_repo = DEFAULT_DATASET_REPO
        else:
            args.dataset_repo = DEFAULT_DATASET_REPO
    args.run_id = args.run_id or default_run_id()
    args.served_model_name = args.served_model_name or args.model_name
    args.token_pairs = parse_token_pairs(args.token_pair_specs)
    if any(args.min_input_tokens > pair.max_input_tokens for pair in args.token_pairs):
        raise ValueError("min-input-tokens exceeds the token-pair input cap")
    if any(pair.max_input_tokens + pair.max_tokens + args.chat_template_margin_tokens > args.context_window_limit
           for pair in args.token_pairs):
        raise ValueError("Input/output token pair plus safety margin exceeds context-window-limit")
    if args.ldqa_max_queries_per_document and args.ldqa_max_queries_per_document < args.ldqa_query_per_document:
        raise ValueError("Maximum queries per document is smaller than the requested minimum")
    if len(set(args.scbench_source_ids)) != len(args.scbench_source_ids):
        raise ValueError("SCBench source IDs must be unique")
    if args.data_source == "sharegpt" and args.workload != "multi-round-chat":
        raise ValueError("--data-source sharegpt is intended for --workload multi-round-chat")
    if args.data_source == "scbench" and args.dataset_split == DEFAULT_DATASET_SPLIT:
        args.dataset_split = DEFAULT_SCBENCH_SPLIT
    return args


def run_benchmark(args: argparse.Namespace, *, engine: Engine, scenarios: Sequence[Scenario]) -> int:
    args = normalize_args(args)
    model_dir = resolve_model_dir(args.model_dir, args.model_name)
    output_dir = (
        resolve_workspace_path(args.output_dir)
        if args.output_dir is not None
        else default_output_dir(args.model_name, args.run_id, engine)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("requests.jsonl", "telemetry.jsonl", "engine_cache_counters.jsonl"):
        (output_dir / name).write_text("", encoding="utf-8")

    tokenizer = load_tokenizer_for_counting(model_dir, args.trust_remote_code)

    all_iterations: list[IterationMetric] = []
    all_requests: list[RequestMetric] = []
    scenario_manifests: list[dict[str, Any]] = []
    prompt_sets: list[dict[str, Any]] = []
    started_at = datetime.now().isoformat(timespec="seconds")
    cleanup_failed = False

    for token_pair in args.token_pairs:
        runtime_args = make_token_pair_args(args, token_pair)
        runtime_args.preparation_signature = input_preparation_signature(runtime_args)
        reference = read_input_reference(input_reference_path(runtime_args, output_dir))
        if reference is None:
            source_texts = load_source_texts(runtime_args, tokenizer)
            prompts = load_prompt_records(runtime_args, model_dir, tokenizer, source_texts)
            fill_prompts = (make_ldqa_fill_prompt_records(runtime_args, tokenizer, source_texts)
                            if runtime_args.workload == "long-doc-qa" else [])
            mrc_batches = (build_mrc_batches(runtime_args, tokenizer, source_texts)
                           if runtime_args.workload == "multi-round-chat" else None)
            prepared_records = prompts + fill_prompts + [p for batch in (mrc_batches or []) for p in batch]
            resolve_prepared_length_budget(runtime_args, model_dir, prepared_records)
        else:
            prompts, fill_prompts, mrc_batches, source_texts = load_prepared_trace(reference["trace"], runtime_args)
            runtime_args.selection_input_cap_tokens = runtime_args.max_input_tokens
            runtime_args.prepared_input_peak_tokens = reference["trace"]["local_prepared_peak_tokens"]
            runtime_args.max_model_len = reference["trace"]["max_model_len"]
            resolve_model_length_budget(runtime_args, model_dir)
        input_binding = {"prepared": (prompts, fill_prompts, mrc_batches, source_texts),
                         "certified": reference is not None}
        # Reject undersized frozen inputs before allocating any serving resource.
        source_workset_evidence(runtime_args, tokenizer, source_texts,
                               records=fill_prompts if runtime_args.workload == "long-doc-qa"
                               else [p for batch in (mrc_batches or []) for p in batch])
        prompt_sets.append(
            {
                "workload": runtime_args.workload,
                "data_source": runtime_args.data_source,
                "token_pair_label": runtime_args.token_pair_label,
                "max_input_tokens": runtime_args.max_input_tokens,
                "selection_input_cap_tokens": runtime_args.selection_input_cap_tokens,
                "max_tokens": runtime_args.max_tokens,
                "max_model_len": runtime_args.max_model_len,
                "prompt_count": (
                    sum(len(batch) for batch in (mrc_batches or []))
                    if runtime_args.workload == "multi-round-chat"
                    else len(prompts)
                ),
                "source_count": len(source_texts),
                "sources": [asdict(source) | {"text": ""} for source in source_texts],
                "fill_prompt_count": len(fill_prompts),
                "fill_prompts": [
                    prompt_record_for_manifest(prompt) for prompt in fill_prompts
                ],
                "prompts": [prompt_record_for_manifest(prompt) for prompt in prompts],
                "mrc_prompts": [prompt_record_for_manifest(prompt) for batch in (mrc_batches or []) for prompt in batch],
                "input_preparation_version": 6,
                "length_policy": ("longest complete record; last measured turns" if runtime_args.data_source == "sharegpt" else
                                  "synthetic budget fitting" if runtime_args.data_source == "synthetic" else
                                  "shortest/fixed original record; prefix-crop only overflow" if runtime_args.data_source == "scbench" else
                                  "ranked original document; no crop"),
            }
        )
        for scenario in scenarios:
            print(f"[{engine}] token_pair={runtime_args.token_pair_label} scenario={scenario}")
            iteration_metrics, request_metrics, scenario_manifest = run_engine_scenario(
                runtime_args,
                engine=engine,
                scenario=scenario,
                model_dir=model_dir,
                output_dir=output_dir,
                tokenizer=tokenizer,
                input_binding=input_binding,
            )
            prompts, fill_prompts, mrc_batches, source_texts = input_binding["prepared"]
            prompt_sets[-1].update(
                actual_input_peak_tokens=runtime_args.actual_input_peak_tokens,
                prompts=[prompt_record_for_manifest(p) for p in prompts],
                fill_prompts=[prompt_record_for_manifest(p) for p in fill_prompts],
                mrc_prompts=[prompt_record_for_manifest(p) for b in (mrc_batches or []) for p in b],
                sources=[asdict(source) | {"text": ""} for source in source_texts],
            )
            all_iterations.extend(iteration_metrics)
            all_requests.extend(request_metrics)
            scenario_manifests.append(scenario_manifest)
            cleanup_failed = not scenario_manifest["cleanup"]["complete"]
            prompt_sets[-1]["lmcache_chunk_size"] = runtime_args.lmcache_chunk_size
            for record in prompt_sets[-1]["mrc_prompts"]:
                shared = record.get("previous_request_shared_tokens")
                if shared is not None:
                    record["chunk_aligned_shared_tokens"] = shared // runtime_args.lmcache_chunk_size * runtime_args.lmcache_chunk_size
            if cleanup_failed:
                break
        if cleanup_failed:
            break

    runs_csv = output_dir / f"{engine}_lmcache_tlrc_runs.csv"
    requests_csv = output_dir / f"{engine}_lmcache_tlrc_requests.csv"
    manifest_path = output_dir / f"{engine}_lmcache_tlrc_manifest.json"
    write_csv(runs_csv, [asdict(row) for row in all_iterations])
    write_csv(output_dir / "runs.csv", [asdict(row) for row in all_iterations])
    write_csv(requests_csv, [asdict(row) for row in all_requests])
    manifest = {
        "script": SCRIPT_PATH.name,
        "runtime": runtime_info(),
        "engine": engine,
        "model_name": args.model_name,
        "model_dir": path_for_record(model_dir),
        "dataset_repo": args.dataset_repo,
        "dataset_root": path_for_record(args.dataset_root),
        "run_id": args.run_id,
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": path_for_record(output_dir),
        "runs_csv": path_for_record(runs_csv),
        "requests_csv": path_for_record(requests_csv),
        "token_pairs": [asdict(pair) for pair in args.token_pairs],
        "prompt_sets": prompt_sets,
        "args": {
            key: manifest_arg_value(value)
            for key, value in vars(args).items()
            if key != "server_extra_args"
        },
        "server_extra_args": args.server_extra_args,
        "scenarios": scenario_manifests,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {runs_csv}")
    print(f"Wrote {requests_csv}")
    print(f"Wrote {manifest_path}")
    missing_usage = sum(row.ok and row.output_tokens is None for row in all_requests)
    missing_lookup_rows = ([row for row in all_iterations
                            if (row.storage_mode == "quiescent" or row.storage_metric_scope == "continuous_final")
                            and row.lookup_requested_tokens_delta is None]
                           if not args.disable_lmcache_prometheus_observability else [])
    missing_lookup = len(missing_lookup_rows)
    if missing_usage:
        print(f"Incomplete token accounting: {missing_usage} successful responses omitted completion usage", file=sys.stderr)
    if missing_lookup:
        print(f"Incomplete lookup accounting: {missing_lookup} committed windows lack reliable token counters", file=sys.stderr)
        for row in missing_lookup_rows:
            print(f"  model={args.model_name} scenario={row.scenario} "
                  f"phase={row.phase} iteration={row.iteration}: {row.notes}", file=sys.stderr)
    missing_engine_cache = (sum(row.storage_metric_scope != "continuous_progress"
                               and row.gpu_prefix_queried_tokens_delta is None for row in all_iterations)
                            if engine == "vllm" else 0)
    if missing_engine_cache:
        print(f"Incomplete engine cache accounting: {missing_engine_cache} windows lack fresh GPU/connector counters", file=sys.stderr)
    if cleanup_failed:
        return 70  # Persist measured results, but do not launch another dirty case.
    return 1 if missing_usage or missing_lookup or missing_engine_cache or any(not row.ok for row in all_requests) else 0
