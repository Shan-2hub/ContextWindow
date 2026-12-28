from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from context_engine.tokenizer import get_encoder
from benchmarks import make_200_turns, simulate_context_run

result = simulate_context_run(make_200_turns(), get_encoder(), summarize=True)
summary = {k: result[k] for k in ("turns_processed", "context_limit", "expected_completion_reserve", "total_evicted", "final_kept_turns", "max_reserved_tokens", "overflow_errors", "elapsed_seconds", "backend")}
print(json.dumps(summary, indent=2))
(ROOT / "traces" / "overflow_test_standalone.json").write_text(json.dumps({**summary, "events": result["events"]}, indent=2), encoding="utf-8")
