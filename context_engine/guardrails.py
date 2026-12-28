"""Reusable execution safety controls for context-window tasks."""
from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")

class TransientError(RuntimeError):
    pass

class StepLimitExceeded(RuntimeError):
    pass

class BudgetExceeded(ValueError):
    pass

class OutputRejected(ValueError):
    pass


def enforce_budget(requested_tokens: int, max_tokens: int) -> None:
    for value, name in ((requested_tokens, "requested_tokens"), (max_tokens, "max_tokens")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if requested_tokens > max_tokens:
        raise BudgetExceeded(f"BUDGET_REJECTED: {requested_tokens} > {max_tokens}")


def run_steps(max_steps: int, operation: Callable[[int], T]) -> list[T]:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("max_steps must be positive")
    results = []
    for step in range(max_steps):
        results.append(operation(step))
    raise StepLimitExceeded(f"STEP_LIMIT: stopped after max_steps={max_steps}")


def with_timeout(operation: Callable[[], T], timeout_seconds: float) -> T:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    result_queue: queue.Queue = queue.Queue(maxsize=1)
    def worker() -> None:
        try:
            result_queue.put((True, operation()))
        except BaseException as exc:
            result_queue.put((False, exc))
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise TimeoutError(f"TIMEOUT_FIRED: exceeded {timeout_seconds:.3f}s")
    ok, value = result_queue.get_nowait()
    if ok:
        return value
    raise value


def retry_with_backoff(operation: Callable[[], T], max_attempts: int = 3,
                       base_delay: float = 0.05, sleep: Callable[[float], None] = time.sleep,
                       on_retry: Callable[[int, float], None] | None = None) -> T:
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except TransientError:
            if attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            if on_retry:
                on_retry(attempt, delay)
            sleep(delay)
    raise RuntimeError("unreachable retry state")


def validate_model_output(value: object) -> str:
    if not isinstance(value, dict):
        raise OutputRejected("output must be an object")
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise OutputRejected("answer must be non-empty text")
    if len(answer) > 20_000:
        raise OutputRejected("answer exceeds maximum length")
    return answer


def quarantine_output(value: object, reason: str, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    path = directory / "invalid_output_quarantined.json"
    path.write_text(json.dumps({"status": "QUARANTINED", "reason": reason,
                                "sha256": digest, "raw_payload_stored": False}, indent=2), encoding="utf-8")
    return path
