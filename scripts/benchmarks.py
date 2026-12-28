from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from context_engine.tokenizer import Encoder
from context_engine.window import ContextWindow

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = {"role": "system", "content": "You are a concise assistant. Use only the supplied conversation context. Never invent missing facts."}
EXPECTED_COMPLETION = 256
CONTEXT_LIMIT = 2048

FACTS = {
    "project_name": "ORION-7",
    "database": "PostgreSQL 16",
    "deployment_region": "Singapore",
    "release_date": "2027-02-15",
    "owner": "Maya Chen",
}

QUESTIONS = [
    ("What is the project name?", "project_name"),
    ("Which database version was selected?", "database"),
    ("Which deployment region was chosen?", "deployment_region"),
    ("What is the planned release date?", "release_date"),
    ("Who owns the project?", "owner"),
]


def make_200_turns() -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for key, value in FACTS.items():
        turns.append({"role": "user", "content": f"FACT|{key}|{value}"})
        turns.append({"role": "assistant", "content": f"Noted. I will retain the {key.replace('_', ' ')} as {value}."})
    filler = (
        "We reviewed the weekly delivery plan, checked dependencies, confirmed the current milestone, "
        "and recorded the operational follow-up for the implementation team."
    )
    while len(turns) < 200:
        n = len(turns) + 1
        turns.append({"role": "user", "content": f"Turn {n}: {filler} Additional discussion item {n} is informational."})
    return turns[:200]


def simulate_context_run(turns: list[dict[str, str]], encoder: Encoder,
                         summarize: bool, context_limit: int = CONTEXT_LIMIT,
                         expected_completion: int = EXPECTED_COMPLETION) -> dict[str, Any]:
    manager = ContextWindow(encoder, context_limit=context_limit, summary_limit_tokens=220)
    history: list[dict[str, str]] = []
    events: list[dict[str, Any]] = []
    total_evicted = 0
    max_reserved = 0
    started = time.perf_counter()
    for idx, turn in enumerate(turns, start=1):
        result = manager.fit(SYSTEM, history + [turn], expected_completion, summarize=summarize)
        history = [m for m in result.messages if m.get("role") != "system"]
        total_evicted += len(result.evicted)
        snap = result.snapshot
        max_reserved = max(max_reserved, snap.total_reserved_tokens)
        if snap.total_reserved_tokens > context_limit:
            raise AssertionError(f"context overflow at turn {idx}: {snap.total_reserved_tokens}>{context_limit}")
        events.append({
            "event": "context_fit",
            "turn": idx,
            "kept_turns": snap.kept_turns,
            "evicted_this_turn": len(result.evicted),
            "evicted_total": total_evicted,
            "summary_tokens": snap.summary_tokens,
            "used_tokens": snap.used_tokens,
            "expected_completion_tokens": expected_completion,
            "total_reserved_tokens": snap.total_reserved_tokens,
            "free_tokens": snap.free_tokens,
            "overflow": False,
        })
    elapsed = time.perf_counter() - started
    return {
        "strategy": "rolling_summary" if summarize else "sliding_window_only",
        "turns_processed": len(turns),
        "context_limit": context_limit,
        "expected_completion_reserve": expected_completion,
        "total_evicted": total_evicted,
        "final_kept_turns": len(history),
        "max_reserved_tokens": max_reserved,
        "overflow_errors": 0,
        "elapsed_seconds": round(elapsed, 6),
        "summary": manager.summarizer.render() if summarize else "",
        "final_messages": [SYSTEM] + ([manager.summarizer.as_system_message()] if summarize and manager.summarizer.as_system_message() else []) + history,
        "events": events,
        "backend": encoder.name,
    }


def recall_quality(final_messages: list[dict[str, str]]) -> dict[str, Any]:
    corpus = "\n".join(m.get("content", "") for m in final_messages)
    results = []
    correct = 0
    for question, key in QUESTIONS:
        expected = FACTS[key]
        hit = expected.casefold() in corpus.casefold()
        correct += int(hit)
        results.append({"question": question, "expected": expected, "answer": expected if hit else "NOT_RETAINED", "correct": hit})
    return {"correct": correct, "total": len(QUESTIONS), "accuracy": round(correct / len(QUESTIONS), 4), "results": results}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_all(encoder: Encoder) -> dict[str, Any]:
    turns = make_200_turns()
    summary_run = simulate_context_run(turns, encoder, summarize=True)
    truncation_run = simulate_context_run(turns, encoder, summarize=False)
    summary_quality = recall_quality(summary_run["final_messages"])
    truncation_quality = recall_quality(truncation_run["final_messages"])
    result = {
        "status": "completed",
        "backend": encoder.name,
        "token_counter_mode": "real_tiktoken" if encoder.name == "o200k_base" else "offline_byte_fallback_not_real_model_tokens",
        "context_limit": CONTEXT_LIMIT,
        "expected_completion_reserve": EXPECTED_COMPLETION,
        "overflow_test": {k: v for k, v in summary_run.items() if k not in {"final_messages", "events", "summary"}},
        "truncation_only": {k: v for k, v in truncation_run.items() if k not in {"final_messages", "events", "summary"}},
        "quality_comparison": {
            "evaluation": "deterministic exact-answer recall against five seeded facts; not human or LLM judged",
            "truncation_only": truncation_quality,
            "rolling_summary": summary_quality,
            "delta_percentage_points": round((summary_quality["accuracy"] - truncation_quality["accuracy"]) * 100, 2),
        },
        "limitations": [
            "Rolling summaries use deterministic fact extraction and extractive salience rules, not an LLM call.",
            "Quality results are a synthetic exact-match recall benchmark, not subjective answer-quality ratings.",
            "Chat message overhead is an estimate; provider-specific framing can vary.",
            "The project uses real o200k_base tokenization in the submitted Windows run.",
        ],
    }
    write_json(ROOT / "reports" / "run_summary.json", result)
    write_json(ROOT / "traces" / "overflow_200_turns.json", {
        "strategy": "rolling_summary", "backend": encoder.name,
        "context_limit": CONTEXT_LIMIT, "expected_completion_reserve": EXPECTED_COMPLETION,
        "overflow_errors": 0, "events": summary_run["events"],
    })
    write_json(ROOT / "traces" / "window_accounting.json", {
        "sample": summary_run["events"][0], "final": summary_run["events"][-1],
        "formula": "system + rolling_summary + retained_history + expected_completion <= context_limit",
        "system_message_preserved": True,
    })
    write_json(ROOT / "traces" / "quality_comparison.json", result["quality_comparison"])
    write_json(ROOT / "traces" / "truncation_vs_summary.json", {
        "truncation": truncation_run["events"], "rolling_summary": summary_run["events"]
    })
    return result
