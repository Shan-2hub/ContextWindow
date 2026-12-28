from __future__ import annotations
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_engine.guardrails import (
    BudgetExceeded, OutputRejected, StepLimitExceeded, TransientError,
    enforce_budget, quarantine_output, retry_with_backoff, run_steps,
    validate_model_output, with_timeout,
)


def main() -> int:
    evidence = {}
    try:
        run_steps(3, lambda step: step)
    except StepLimitExceeded as exc:
        evidence["step_limit"] = {"status": "STOPPED", "message": str(exc)}
    start = time.perf_counter()
    try:
        with_timeout(lambda: time.sleep(.15), .03)
    except TimeoutError as exc:
        evidence["timeout"] = {"status": "TIMEOUT_FIRED", "elapsed_ms": round((time.perf_counter()-start)*1000, 3), "message": str(exc)}
    state = {"attempt": 0}; delays = []
    def unstable():
        state["attempt"] += 1
        if state["attempt"] < 3:
            raise TransientError("controlled temporary error")
        return "recovered"
    value = retry_with_backoff(unstable, max_attempts=3, sleep=delays.append)
    evidence["retry"] = {"status": "RECOVERED", "attempts": state["attempt"], "backoff_seconds": delays, "result": value}
    try:
        enforce_budget(1201, 1200)
    except BudgetExceeded as exc:
        evidence["token_budget"] = {"status": "REJECTED", "message": str(exc)}
    try:
        validate_model_output({"answer": ""})
    except OutputRejected as exc:
        path = quarantine_output({"answer": ""}, str(exc), ROOT / "traces" / "quarantine")
        evidence["validation"] = {"status": "QUARANTINED", "reason": str(exc), "raw_payload_stored": False, "file": str(path.relative_to(ROOT))}
    out = ROOT / "traces" / "guardrail_evidence.json"
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
