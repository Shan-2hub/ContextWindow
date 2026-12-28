"""Hard-ceiling conversation context manager with oldest-turn eviction."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .summarizer import RollingSummarizer
from .tokenizer import Encoder, count_tokens

MESSAGE_OVERHEAD_TOKENS = 4


@dataclass
class WindowSnapshot:
    context_limit: int
    system_tokens: int
    summary_tokens: int
    history_tokens: int
    used_tokens: int
    expected_completion_tokens: int
    free_tokens: int
    total_reserved_tokens: int
    kept_turns: int
    evicted_turns: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FitResult:
    messages: list[dict[str, str]]
    evicted: list[dict[str, str]]
    snapshot: WindowSnapshot
    summary_text: str


class ContextOverflowError(ValueError):
    pass


class ContextWindow:
    def __init__(self, encoder: Encoder, context_limit: int = 4096,
                 summary_limit_tokens: int = 220, max_evictions_per_fit: int = 1000):
        if isinstance(context_limit, bool) or not isinstance(context_limit, int) or context_limit <= 0:
            raise ValueError("context_limit must be a positive integer")
        if isinstance(summary_limit_tokens, bool) or not isinstance(summary_limit_tokens, int) or summary_limit_tokens < 0:
            raise ValueError("summary_limit_tokens must be a non-negative integer")
        if isinstance(max_evictions_per_fit, bool) or not isinstance(max_evictions_per_fit, int) or max_evictions_per_fit <= 0:
            raise ValueError("max_evictions_per_fit must be a positive integer")
        self.encoder = encoder
        self.context_limit = context_limit
        self.summarizer = RollingSummarizer(encoder, summary_limit_tokens)
        self.max_evictions_per_fit = max_evictions_per_fit

    def message_tokens(self, message: dict[str, str]) -> int:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
            raise TypeError("each message must contain string role and content fields")
        return count_tokens(message["role"], self.encoder) + count_tokens(message["content"], self.encoder) + MESSAGE_OVERHEAD_TOKENS

    def account(self, system_message: dict[str, str], history: Iterable[dict[str, str]],
                expected_completion_tokens: int, summary_message: dict[str, str] | None = None,
                evicted_turns: int = 0) -> WindowSnapshot:
        if isinstance(expected_completion_tokens, bool) or not isinstance(expected_completion_tokens, int) or expected_completion_tokens < 0:
            raise ValueError("expected_completion_tokens must be a non-negative integer")
        history_list = list(history)
        system_tokens = self.message_tokens(system_message)
        summary_tokens = self.message_tokens(summary_message) if summary_message else 0
        history_tokens = sum(self.message_tokens(m) for m in history_list)
        used = system_tokens + summary_tokens + history_tokens
        total = used + expected_completion_tokens
        return WindowSnapshot(
            context_limit=self.context_limit,
            system_tokens=system_tokens,
            summary_tokens=summary_tokens,
            history_tokens=history_tokens,
            used_tokens=used,
            expected_completion_tokens=expected_completion_tokens,
            free_tokens=max(0, self.context_limit - total),
            total_reserved_tokens=total,
            kept_turns=len(history_list),
            evicted_turns=evicted_turns,
        )

    def fit(self, system_message: dict[str, str], history: list[dict[str, str]],
            expected_completion_tokens: int, summarize: bool = True) -> FitResult:
        if isinstance(expected_completion_tokens, bool) or not isinstance(expected_completion_tokens, int) or expected_completion_tokens < 0:
            raise ValueError("expected_completion_tokens must be a non-negative integer")
        self.message_tokens(system_message)
        if system_message.get("role") != "system":
            raise ValueError("the first message must be a system message")
        if not isinstance(history, list):
            raise TypeError("history must be a list")
        working = [dict(m) for m in history]
        evicted: list[dict[str, str]] = []
        steps = 0
        while True:
            current_summary = self.summarizer.as_system_message() if summarize else None
            fixed = self.message_tokens(system_message) + (self.message_tokens(current_summary) if current_summary else 0) + expected_completion_tokens
            history_tokens = sum(self.message_tokens(m) for m in working)
            if fixed + history_tokens <= self.context_limit:
                messages = [dict(system_message)] + ([current_summary] if current_summary else []) + working
                snapshot = self.account(system_message, working, expected_completion_tokens, current_summary, len(evicted))
                return FitResult(messages, evicted, snapshot, current_summary["content"] if current_summary else "")
            if not working:
                raise ContextOverflowError(
                    f"SYSTEM_OR_SUMMARY_OVERFLOW: fixed={fixed} context_limit={self.context_limit}"
                )
            steps += 1
            if steps > self.max_evictions_per_fit:
                raise ContextOverflowError(f"STEP_LIMIT: max_evictions_per_fit={self.max_evictions_per_fit}")
            oldest = working.pop(0)
            evicted.append(oldest)
            if summarize:
                self.summarizer.update([oldest])

    def append_and_fit(self, system_message: dict[str, str], history: list[dict[str, str]],
                       turn: dict[str, str], expected_completion_tokens: int) -> FitResult:
        return self.fit(system_message, history + [turn], expected_completion_tokens, summarize=True)
