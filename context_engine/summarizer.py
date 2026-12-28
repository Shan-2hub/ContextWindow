"""Compact rolling summarizer for evicted conversation turns.

The assessment benchmark uses explicit FACT|key|value records so recall is
measurable and reproducible. Ordinary turns also contribute short extractive
sentences selected by simple salience rules. This is a deterministic local
summarizer, not an LLM-generated summary.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field

from .tokenizer import Encoder, count_tokens

FACT_RE = re.compile(r"\bFACT\|([A-Za-z0-9_. -]{1,48})\|([^\n|]{1,160})")
SALIENCE = ("decision", "deadline", "project", "database", "owner", "preference", "budget", "important", "must", "remember", "client", "risk", "milestone")


@dataclass
class RollingSummarizer:
    encoder: Encoder
    max_summary_tokens: int = 220
    facts: OrderedDict[str, str] = field(default_factory=OrderedDict)
    salient_sentences: list[str] = field(default_factory=list)
    updates: int = 0

    def update(self, evicted_messages: list[dict[str, str]]) -> None:
        for message in evicted_messages:
            if message.get("role") == "system":
                continue
            content = message.get("content", "")
            for key, value in FACT_RE.findall(content):
                self.facts[key.strip()] = value.strip()
                self.facts.move_to_end(key.strip())
            if not FACT_RE.search(content):
                for sentence in re.split(r"(?<=[.!?])\s+", content.strip()):
                    sentence = " ".join(sentence.split())
                    if sentence and any(word in sentence.lower() for word in SALIENCE):
                        if sentence not in self.salient_sentences:
                            self.salient_sentences.append(sentence)
        self.updates += 1
        self._compact_to_budget()

    def render(self) -> str:
        pieces = [f"{key}: {value}" for key, value in self.facts.items()]
        pieces.extend(self.salient_sentences[-8:])
        return "Conversation memory: " + " | ".join(pieces) if pieces else ""

    def token_count(self) -> int:
        text = self.render()
        return count_tokens(text, self.encoder) if text else 0

    def _compact_to_budget(self) -> None:
        self.salient_sentences = self.salient_sentences[-8:]
        while self.salient_sentences and self.token_count() > self.max_summary_tokens:
            self.salient_sentences.pop(0)
        while self.facts and self.token_count() > self.max_summary_tokens:
            self.facts.popitem(last=False)

    def as_system_message(self) -> dict[str, str] | None:
        text = self.render()
        return {"role": "system", "content": text} if text else None
