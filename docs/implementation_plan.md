# DriftGate — Rust LLM Model Migration & Regression Evaluator

## 1. What We Are Building
**DriftGate** is a fast, zero-dependency **Rust CLI** that answers one high-stakes engineering question before you switch LLM models or versions:

> *"If I move my agent/prompt from Model A to Model B, will accuracy hold up—and what happens to cost and latency?"*

---

## 2. Expected Behavior (User vs. System)

### User Behavior
1. **Configure a migration test** in a single `driftgate.toml` file (baseline model, candidate model, judge model, concurrency, trial count `k`, and pass/fail thresholds).
2. **Provide a trace dataset** (`traces.jsonl`) containing real prompts/inputs, optional JSON Schema, required entities, and a grading rubric.
3. **Run one command** locally or in CI/CD:
   ```bash
   driftgate eval --config driftgate.toml
   ```
4. **Inspect the output:** Read the terminal summary, open the generated HTML/Markdown Migration Readiness Report, and let CI pass (`exit 0`) or block the PR (`exit 1`).

### System Behavior
1. **Ingest & Validate:** Parses `driftgate.toml` and streams `traces.jsonl` with strict `serde` typing.
2. **Concurrent Execution Engine:** Runs Baseline and Candidate models across `k` trials per case using a **Tokio** async worker pool, token-bucket rate limiter, and exponential backoff on HTTP 429/5xx.
3. **Deterministic Verification:** Locally validates JSON Schema (`jsonschema`), required entities/regex, latency (P50/P95), and token cost—zero LLM overhead.
4. **Blind Pairwise Judging:** Sends outputs to a pinned judge model with **randomized A/B ordering** (eliminating position bias) to score reasoning accuracy against each case's rubric.
5. **Statistical Gate & Reporting:** Computes `pass^k` reliability, win/tie/loss rate, and cost/latency deltas; writes a self-contained HTML + Markdown report; exits `0` (**SAFE TO MIGRATE**) or `1` (**HOLD — REGRESSION DETECTED**).

---

## 3. Rust Architecture & Key Crates

```mermaid
flowchart LR
    A["driftgate.toml + traces.jsonl"] --> B["CLI & Config Loader (clap, serde)"]
    B --> C["Tokio Worker Pool + Rate Limiter (reqwest, governor)"]
    C --> D["Deterministic Checks (jsonschema, regex)"]
    C --> E["Blind Pairwise Judge (randomized A/B)"]
    D --> F["Stats & Gate Engine (pass^k, P95, cost)"]
    E --> F
    F --> G["HTML / Markdown Report + CI Exit Code (0/1)"]
```

- **CLI & Config:** `clap` (derive), `toml`, `serde` / `serde_json`
- **Async HTTP & Concurrency:** `tokio`, `reqwest`, `governor` (rate limiting), `indicatif` (live progress bars)
- **Provider Abstraction:** Custom `LlmProvider` trait supporting OpenAI, Anthropic, Gemini, and OpenAI-compatible local endpoints (Ollama/vLLM)
- **Verification & Reporting:** `jsonschema`, `regex`, `tera` (or embedded HTML template) for zero-dependency static HTML reports

---

## 4. Phased Build Plan

- **Phase 1 — Core CLI & Provider Engine**
  - Scaffold Rust workspace, `driftgate eval` CLI, `driftgate.toml` & `traces.jsonl` parser, `LlmProvider` trait (OpenAI + Gemini/Anthropic + a built-in `--mock` provider so anyone can test without API keys).
- **Phase 2 — Concurrency & Deterministic Verifier**
  - Bounded Tokio worker pool, token-bucket rate limiter, retry/backoff, latency/cost tracker, JSON Schema & required-entity checks, and `pass^k` aggregation.
- **Phase 3 — Blind Pairwise Judge & Migration Gate**
  - Randomized A/B judge runner with structured rubric output, threshold gating (`exit 0` / `exit 1`), and terminal summary table.
- **Phase 4 — HTML/Markdown Report & CV Polish**
  - Self-contained HTML Migration Report (like the interactive mock), GitHub Actions workflow example, unit/integration tests using the mock provider, and a recruiter-ready README with benchmarks.
