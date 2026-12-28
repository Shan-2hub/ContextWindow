from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from context_engine.tokenizer import get_encoder
from benchmarks import make_200_turns, simulate_context_run, recall_quality

turns = make_200_turns(); encoder = get_encoder()
trunc = simulate_context_run(turns, encoder, summarize=False)
summary = simulate_context_run(turns, encoder, summarize=True)
result = {"evaluation": "synthetic exact-match recall over five known facts; not human or LLM judged",
          "truncation_only": recall_quality(trunc["final_messages"]),
          "rolling_summary": recall_quality(summary["final_messages"])}
result["delta_percentage_points"] = round((result["rolling_summary"]["accuracy"] - result["truncation_only"]["accuracy"]) * 100, 2)
print(json.dumps(result, indent=2, ensure_ascii=False))
(ROOT / "traces" / "quality_delta_standalone.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
