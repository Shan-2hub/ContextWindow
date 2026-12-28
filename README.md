# Topic 2 — Implement Context Window in Code

A practical Python context manager that keeps system instructions, a rolling conversation memo, retained history and the expected completion reserve inside a hard token ceiling.

## Live deployment

The static results dashboard is deployed at **https://context-window-topic2.vercel.app**. It is an evidence showcase, not a hosted Python context engine or chat API. The Python implementation, scripts and tests remain in this repository and run locally using the commands below.

## Assessment tasks

1. **Window accounting** — compute used/free tokens for system + summary + history + expected completion.
2. **Sliding window** — evict oldest conversation turns while preserving the system instruction.
3. **Rolling summary** — extract durable facts and salient notes into a bounded memo reinjected as a system message.
4. **Overflow benchmark** — process 200 turns and verify zero context-length errors.
5. **Quality comparison** — compare five known-fact recall questions between truncation-only and rolling-summary strategies.

## Latest successful workstation validation

Submitted Windows PowerShell run, 28 Dec 2026, Python 3.11, real `tiktoken` `o200k_base` backend:

| Measurement | Result |
|---|---:|
| Context ceiling / completion reserve | 2,048 / 256 tokens |
| Rolling-summary turns processed | 200 |
| Rolling-summary evictions / final retained turns | 164 / 36 |
| Maximum reserved tokens | 2,048 / 2,048 |
| Overflow errors | 0 |
| Sliding-window-only evictions / retained turns | 159 / 41 |
| Sliding-window-only maximum reserved | 2,042 / 2,048 |
| Rolling-summary runtime | 0.606915 s |
| Sliding-window-only runtime | 0.683660 s |
| Synthetic recall: truncation-only | 0 / 5 |
| Synthetic recall: rolling summary | 5 / 5 |
| Pytest | **17 passed in 0.99 s** |

The recall test is deterministic exact-match evaluation on five seeded synthetic facts; it is not a human or LLM judgement of answer quality.

## Guardrail evidence

- Step limit: stopped after 3 steps.
- Timeout: fired at the configured 30 ms (34.209 ms observed).
- Retry: recovered on attempt 3 with 50 ms and 100 ms backoff.
- Token budget: rejected 1,201 tokens against a 1,200-token limit.
- Output validation: invalid empty answer quarantined; raw payload not stored.
- Secret scan: no hard-coded API keys detected.

## Setup and run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/run_all.py
python scripts/guardrail_evidence.py
python scripts/secret_scan.py
python -m pytest -q
```

Individual tasks:

```powershell
python scripts/window_accounting.py
python scripts/sliding_window.py
python scripts/rolling_summary.py
python scripts/overflow_test.py
python scripts/quality_delta.py
```

## Public dashboard

The lightweight read-only dashboard is in `web_app.py`:

- `/` — assessment results dashboard
- `/healthz` — health check
- `/api/results` — structured run summary
- `/chart` — recall comparison chart

A Render Blueprint is included in `render.yaml`. It installs pinned dependencies, runs tests and evidence generation, and starts the dashboard. The dashboard displays assessment results; it is not a hosted conversational agent API.

## Does this project need an OpenAI API key?

**No.** The required assessment is about context-window mechanics. Token counting uses local `tiktoken`; rolling summaries use deterministic local fact extraction and extractive salience rules. The default workflow makes no OpenAI or other hosted LLM calls and requires no API key. A model-backed summary provider would be an optional future extension and would require a provider key.

## Design notes and limitations

The budget includes an estimated four-token per-message framing allowance; actual provider framing can vary. The summary is deliberately deterministic rather than LLM-generated. Quality is measured with a synthetic exact-match benchmark, not subjective semantic evaluation. Before production use, add durable conversation storage, provider-specific message accounting, monitoring, and (optionally) a separately configured model-backed summarizer.

## 300-word reflection

This implementation treats the context limit as a hard resource boundary rather than assuming that a model will manage history automatically. Each request is accounted for before it is prepared: system instructions, the rolling memo, retained messages, message-framing allowance, and expected completion reserve are all included. The manager returns a context only when the total reserved amount is within the configured ceiling. The system instruction has a protected slot and cannot be removed by sliding-window eviction.

When a request is too large, the manager removes the oldest conversation turn first. Each evicted turn is passed to a rolling summarizer, and its compact memo is injected as a system note. The summarizer keeps structured facts in a latest-value map and selects short salient sentences from ordinary messages. A separate summary-token cap prevents the memo from growing without bound. The 200-turn benchmark records retained tokens, reserved completion, free capacity, evictions, and overflow status after every turn.

The quality comparison uses five known facts inserted early in a synthetic conversation. A deterministic exact-match evaluator checks whether each fact remains available after 200 turns. This makes the experiment reproducible and easy to inspect, but it is not a measure of human-perceived answer quality. A future extension could use a blinded human rubric or an LLM judge with a fixed evaluation prompt, alongside this exact-match test.

Operational safeguards include bounded loops, per-operation timeouts, capped exponential retry for transient errors, explicit budget rejection, strict output validation, digest-only quarantine, and secret scanning. The default implementation needs no API key and makes no paid requests. Local message framing is an estimate; real provider accounting can differ. The project uses the real `o200k_base` tokenizer in the submitted Windows run. Future improvements include optional hosted summarization, provider-specific token accounting, durable storage, and monitoring.
