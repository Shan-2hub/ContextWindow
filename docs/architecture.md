# Architecture and design decisions

## Context budget formula

Each candidate request is charged for:

`system message + rolling summary system note + retained history + expected completion reserve`

Message usage is estimated as the encoded role plus encoded content plus a fixed four-token per-message framing allowance. The reserve is added before the fit decision; the request is only accepted when `total_reserved_tokens <= context_limit`.

## Eviction flow

1. Keep the system instruction in a protected head slot.
2. Add the incoming conversation turn to retained history.
3. Recalculate local encoding counts, message framing and output reserve.
4. While over limit, evict the oldest history turn.
5. Feed each evicted turn into the rolling summarizer.
6. Rebuild a compact memo and inject it as a second `system` message.
7. Recalculate; fail closed if system + summary + completion cannot fit or the eviction step limit is reached.

## Rolling summary strategy

Structured `FACT|key|value` records are stored as a latest-value memory map for reproducible recall tests. Other turns may contribute short extractive sentences if they contain salient terms such as decision, deadline, project, owner, database, budget or risk. The memo has its own token cap and drops lower-priority extractive notes before removing older facts. It is deliberately deterministic and local; it does not call a hosted LLM.

## Benchmark boundaries

The 200-turn overflow test uses synthetic conversation records and records a structured event after every fit. The quality comparison tests five pre-seeded facts with an exact-match evaluator. This yields a reproducible retention comparison, not a human preference score or an LLM-judged semantic score. The report labels this limitation explicitly.

## Tokenizer behavior

Normal installs use `tiktoken` with `o200k_base`. A byte-level fallback is present only to let offline package checks execute when PyPI cannot be reached. Its output is not reported as model tokens; all run summaries name the backend. Install pinned requirements to use real token counts.

## Guardrails

- Bounded eviction loops and a maximum turn-processing run.
- Per-operation timeout using a daemon worker thread.
- Capped exponential backoff for transient exceptions.
- Explicit token-budget rejection.
- Strict output schema validation and digest-only quarantine.
- Environment-only credential guidance and a source secret scan.
