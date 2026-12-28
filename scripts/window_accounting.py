from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from context_engine.tokenizer import get_encoder
from context_engine.window import ContextWindow

system = {"role": "system", "content": "You are a helpful assistant."}
history = [
    {"role": "user", "content": "Please compare the two database options."},
    {"role": "assistant", "content": "PostgreSQL is selected for the prototype."},
]
manager = ContextWindow(get_encoder(), context_limit=4096)
snapshot = manager.account(system, history, expected_completion_tokens=512)
print(json.dumps(snapshot.to_dict(), indent=2))
(ROOT / "traces" / "window_accounting_sample.json").write_text(json.dumps(snapshot.to_dict(), indent=2), encoding="utf-8")
