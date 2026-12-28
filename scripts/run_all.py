from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_engine.tokenizer import get_encoder
from benchmarks import run_all


def main() -> int:
    encoder = get_encoder("o200k_base", allow_fallback=True)
    result = run_all(encoder)
    from scripts_make_chart import make_chart
    chart = make_chart(result)
    result["chart"] = str(chart.relative_to(ROOT))
    result["api_key_required_for_assessment"] = False
    result["summary_backend"] = "deterministic_local_extractive"
    result["live_llm_calls"] = 0
    (ROOT / "reports" / "run_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "quality_comparison"}, indent=2, ensure_ascii=False))
    print("QUALITY_COMPARISON:", json.dumps(result["quality_comparison"], ensure_ascii=False))
    print("CHART:", chart.relative_to(ROOT))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
