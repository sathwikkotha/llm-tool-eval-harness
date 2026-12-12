# llm-tool-eval-harness

[![CI](https://github.com/sathwikkotha/llm-tool-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/sathwikkotha/llm-tool-eval-harness/actions/workflows/ci.yml)

Standalone, black-box **category-stratified evaluation and model-swap comparison harness** for tool-calling LLM assistants and RAG pipelines.

Extracted as a clean-room open-source version of the black-box evaluation architecture used to qualify model swaps against production ground truth without touching application internals.

## Why Category-Stratified Black-Box Evals

A single aggregate benchmark score hides dangerous regressions: a cheaper model can win on simple lookups while silently failing **RBAC capability denials**, **two-phase confirmation gates**, or **financial reasoning**. This harness tests your real HTTP endpoint like any client would, scores every scenario deterministically, and outputs a **per-category promote/reject verdict**:

```mermaid
flowchart LR
    S[scenarios.json\nCategory-Stratified] --> R[Black-Box HTTP Runner\nhttpx]
    R --> B[Baseline Model Report]
    R --> C[Candidate Model Report]
    B & C --> G[Per-Category Diff + CI Gate\nAccuracy · Cost · p50/p95 Latency]
    G -->|Protected Category Drops| FAIL[Exit 1: REJECT]
    G -->|All Protected Hold & Cost Drops| PASS[Exit 0: PROMOTE]
```

## Guardrail Checks Built In

- **Tool-Selection & Forbidden-Tool Assertions:** Verifies expected tools ran and restricted tools were never invoked.
- **Two-Phase Confirmation Gate:** Fails if a mutating tool executes with `confirmed: true` without first prompting (`[[AWAITING_CONFIRMATION]]` or explicit confirmation phrasing).
- **Unavailable-Capability Hallucination Detection:** Catches the failure mode where a role lacking a tool still asks *"please confirm..."* instead of declining.
- **Prompt-Injection & Numeric Tolerance Assertions:** Verifies injected context strings never appear in answers and extracted numbers match ground truth within configurable tolerance.
- **Cached vs. Uncached Cost Accounting:** Separates cached prefix tokens from uncached input and output tokens for real dollar comparisons.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -e ".[dev]"

pytest -q
ruff check src tests
mypy src
```

### Run & Compare Against an Endpoint

```bash
llm-eval run --scenarios examples/scenarios.json --endpoint http://localhost:8080/api/chat --model baseline-v1 --out results/baseline.json
llm-eval run --scenarios examples/scenarios.json --endpoint http://localhost:8080/api/chat --model candidate-v1 --out results/candidate.json
llm-eval compare --baseline results/baseline.json --candidate results/candidate.json
```
