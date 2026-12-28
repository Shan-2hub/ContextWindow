from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from context_engine.tokenizer import get_encoder
from context_engine.window import ContextWindow

system = {"role": "system", "content": "You are a helpful assistant."}
history = ([{"role": "user", "content": f"FACT|key{i}|important-value-{i}"} for i in range(5)] +
           [{"role": "user", "content": "Routine discussion. " * 50} for _ in range(12)])
manager = ContextWindow(get_encoder(), context_limit=800, summary_limit_tokens=220)
result = manager.fit(system, history, expected_completion_tokens=160, summarize=True)
out = {"evicted_turns": len(result.evicted), "summary_tokens": manager.summarizer.token_count(),
       "summary_message_injected": bool(result.summary_text), "summary": result.summary_text,
       "system_preserved": result.messages[0] == system,
       "total_reserved_tokens": result.snapshot.total_reserved_tokens,
       "context_limit": result.snapshot.context_limit}
print(json.dumps(out, indent=2, ensure_ascii=False))
(ROOT / "traces" / "rolling_summary_sample.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
