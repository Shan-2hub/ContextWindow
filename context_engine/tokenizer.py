"""Token counting adapter. Uses tiktoken in normal installs.

A byte-level fallback exists only so tests and offline packaging checks can run in
restricted environments. The runner records which backend was used. Install the
pinned requirements to obtain the required real o200k_base tokenizer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Encoder(Protocol):
    name: str
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


@dataclass(frozen=True)
class ByteLevelEncoder:
    name: str = "byte-level-dev-fallback"

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="strict")


def get_encoder(name: str = "o200k_base", allow_fallback: bool = True) -> Encoder:
    if name != "o200k_base":
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt for real tiktoken encodings") from exc
        return TiktokenAdapter(tiktoken.get_encoding(name), name)
    try:
        import tiktoken
    except ImportError:
        if allow_fallback:
            return ByteLevelEncoder()
        raise RuntimeError("tiktoken is required; run python -m pip install -r requirements.txt")
    return TiktokenAdapter(tiktoken.get_encoding(name), name)


@dataclass(frozen=True)
class TiktokenAdapter:
    encoding: object
    name: str

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.encoding.encode(text)  # type: ignore[attr-defined]

    def decode(self, tokens: list[int]) -> str:
        return self.encoding.decode(tokens)  # type: ignore[attr-defined]


def count_tokens(text: str, encoder: Encoder) -> int:
    return len(encoder.encode(text))
