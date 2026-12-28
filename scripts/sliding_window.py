from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from context_engine.tokenizer import get_encoder
from context_engine.window import ContextWindow

system = {"role": "system", "content": "You are a helpful assistant. Keep the system instruction."}
history = [{"role": "user", "content": f"Turn {i}: " + ("Review this context and retain relevant details. " * 10)} for i in range(1, 31)]
manager = ContextWindow(get_encoder(), context_limit=900)
result = manager.fit(system, history, expected_completion_tokens=180, summarize=False)
out = {"system_preserved": result.messages[0] == system, "history_received": len(history),
       "history_retained": result.snapshot.kept_turns, "evicted": len(result.evicted),
       "total_reserved_tokens": result.snapshot.total_reserved_tokens,
       "context_limit": result.snapshot.context_limit,
       "first_retained": result.messages[1]["content"][:80] if len(result.messages) > 1 else None}
print(json.dumps(out, indent=2))
(ROOT / "traces" / "sliding_window_sample.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
