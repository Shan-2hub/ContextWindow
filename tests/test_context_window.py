from pathlib import Path
import pytest

from context_engine.tokenizer import ByteLevelEncoder
from context_engine.window import ContextWindow, ContextOverflowError
from context_engine.summarizer import RollingSummarizer
from context_engine.guardrails import (BudgetExceeded, OutputRejected, StepLimitExceeded,
    TransientError, enforce_budget, quarantine_output, retry_with_backoff,
    run_steps, validate_model_output, with_timeout)
from scripts.benchmarks import FACTS, QUESTIONS, make_200_turns, recall_quality, simulate_context_run

ENC = ByteLevelEncoder()
SYSTEM = {"role": "system", "content": "You are a helpful assistant. Never invent missing facts."}


def test_accounting_computes_used_and_free_tokens():
    manager = ContextWindow(ENC, context_limit=1000)
    history = [{"role": "user", "content": "hello"}]
    snap = manager.account(SYSTEM, history, 100)
    assert snap.total_reserved_tokens == snap.system_tokens + snap.history_tokens + 100
    assert snap.free_tokens == 1000 - snap.total_reserved_tokens


def test_accounting_rejects_negative_completion_reserve():
    manager = ContextWindow(ENC, context_limit=1000)
    with pytest.raises(ValueError):
        manager.account(SYSTEM, [], -1)


def test_sliding_window_evicts_oldest_and_preserves_system():
    manager = ContextWindow(ENC, context_limit=200, summary_limit_tokens=0)
    history = [{"role": "user", "content": f"old-{i}-" + "x" * 45} for i in range(5)]
    result = manager.fit(SYSTEM, history, 40, summarize=False)
    assert result.evicted
    assert result.messages[0] == SYSTEM
    assert result.snapshot.total_reserved_tokens <= 200
    assert result.messages[1]["content"].startswith("old-")
    assert result.messages[1]["content"] != history[0]["content"]


def test_sliding_window_fails_if_system_alone_cannot_fit():
    manager = ContextWindow(ENC, context_limit=10)
    with pytest.raises(ContextOverflowError):
        manager.fit({"role": "system", "content": "x" * 50}, [], 2)


def test_rolling_summary_extracts_evicted_fact_and_reinjects_note():
    manager = ContextWindow(ENC, context_limit=190, summary_limit_tokens=160)
    history = [
        {"role": "user", "content": "FACT|project|ORION-7"},
        {"role": "user", "content": "x" * 80},
        {"role": "user", "content": "y" * 80},
    ]
    result = manager.fit(SYSTEM, history, 40, summarize=True)
    assert result.evicted
    assert "project: ORION-7" in result.summary_text
    assert result.messages[1]["role"] == "system"
    assert result.snapshot.total_reserved_tokens <= 190


def test_summary_budget_compacts_long_memo():
    summarizer = RollingSummarizer(ENC, max_summary_tokens=90)
    msgs = [{"role": "user", "content": f"FACT|key{i}|value{i}"} for i in range(20)]
    summarizer.update(msgs)
    assert summarizer.token_count() <= 90


def test_200_turn_overflow_run_has_zero_overflows():
    result = simulate_context_run(make_200_turns(), ENC, summarize=True)
    assert result["turns_processed"] == 200
    assert result["overflow_errors"] == 0
    assert result["total_evicted"] > 0
    assert result["max_reserved_tokens"] <= result["context_limit"]


def test_quality_compare_summary_retains_facts_better_than_truncation():
    turns = make_200_turns()
    trunc = simulate_context_run(turns, ENC, summarize=False)
    summary = simulate_context_run(turns, ENC, summarize=True)
    trunc_score = recall_quality(trunc["final_messages"])
    summary_score = recall_quality(summary["final_messages"])
    assert trunc_score["total"] == summary_score["total"] == 5
    assert summary_score["correct"] > trunc_score["correct"]
    assert summary_score["correct"] == 5


def test_budget_guard_accepts_exact_limit_and_rejects_over():
    enforce_budget(100, 100)
    with pytest.raises(BudgetExceeded):
        enforce_budget(101, 100)


def test_step_limit_guard_stops_at_cap():
    with pytest.raises(StepLimitExceeded, match="max_steps=3"):
        run_steps(3, lambda i: i)


def test_timeout_guard_fires():
    with pytest.raises(TimeoutError, match="TIMEOUT_FIRED"):
        with_timeout(lambda: __import__("time").sleep(.12), .02)


def test_retry_guard_recovers_with_exponential_delays():
    state = {"n": 0}; delays = []
    def operation():
        state["n"] += 1
        if state["n"] < 3:
            raise TransientError("temporary")
        return "ok"
    assert retry_with_backoff(operation, max_attempts=3, sleep=delays.append) == "ok"
    assert delays == [0.05, 0.1]


def test_retry_guard_caps_attempts():
    with pytest.raises(TransientError):
        retry_with_backoff(lambda: (_ for _ in ()).throw(TransientError("x")), max_attempts=2, sleep=lambda _: None)


def test_validation_accepts_valid_output():
    assert validate_model_output({"answer": "valid"}) == "valid"


def test_validation_rejects_bad_output():
    with pytest.raises(OutputRejected):
        validate_model_output({"answer": ""})


def test_quarantine_does_not_store_raw_payload(tmp_path: Path):
    secret = "sensitive model content"
    path = quarantine_output({"answer": secret}, "empty/invalid", tmp_path)
    saved = path.read_text(encoding="utf-8")
    assert secret not in saved
    assert '"raw_payload_stored": false' in saved


def test_tiktoken_real_encoder_when_installed():
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("o200k_base")
    assert len(enc.encode("Keep the system message safe.")) > 0
