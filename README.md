<p align="center">
  <img src="assets/driftgate-banner.png" alt="DriftGate — Zero-Dependency Rust CLI for LLM Migration & Regression Gating" width="100%" />
</p>

# DriftGate

**A fast, zero-dependency Rust CLI for LLM model migration and regression gating.**

Before you switch an AI agent or prompt from Model A to Model B (e.g., `openai:gpt-4o` → `google:gemini-2.5-flash`, or `qwen2.5:3b` → `qwen2.5:1.5b`), **DriftGate** replays your real trace dataset across both models, checks hard deterministic contracts, computes local semantic similarity, runs a **temperature-0 blind pairwise judge** with A/B order swapping, and emits a **Migration Readiness Report** plus a strict CI/CD exit code (`0` = safe to migrate, `1` = regression detected).

---

## Demo

<p align="center">
  <img src="assets/driftgate-demo.gif" alt="DriftGate CLI Demo — Safe Migration vs Regression Hold" width="100%" />
</p>

---

## Why DriftGate?

- **Single static Rust binary:** Drops into any CI runner without Python virtualenvs, Node runtimes, or database stacks.
- **Four safeguards against noisy AI evals:**
  1. **Deterministic Rust checks first:** JSON Schema, required fields, and required entities are verified in code (100% repeatable).
  2. **Judge temperature = `0.0`:** Forces consistent, analytical scoring instead of creative drift.
  3. **A/B position-bias cancellation:** Deterministically swaps Response A / Response B presentation order so the judge never knows which model is which.
  4. **Multi-trial consistency (`pass^k`):** Runs every case *k* times concurrently via a bounded **Tokio** worker pool + **governor** token-bucket rate limiter to catch flaky outputs.

---

## Architecture

```mermaid
flowchart LR
    A["driftgate.toml + traces.jsonl"] --> B["CLI & Config Loader (clap, serde)"]
    B --> C["Tokio Worker Pool + Rate Limiter (governor, retries)"]
    C --> D["Deterministic Verifier (jsonschema, entities)"]
    C --> E["Blind Pairwise Judge (T=0, A/B swap)"]
    D --> F["Stats & Gate Engine (pass^k, P50/P95, cost)"]
    E --> F
    F --> G["HTML + Markdown Reports & CI Exit Code (0/1)"]
```

---

## Quick Start

### 0. Download a Prebuilt Binary (macOS, Linux, Windows)
Grab the latest single binary from [GitHub Releases](https://github.com/richypati/driftgate/releases/latest) (no Rust, Python, or Node runtime required).

### 1. Run locally with zero API keys (`mock` provider)
```bash
# Safe migration scenario (exits 0)
cargo run -- eval \
  --config examples/driftgate.toml \
  --report-html reports/pass.html \
  --report-md reports/pass.md

# Regression scenario — catches SLA math bug (exits 1)
cargo run -- eval \
  --config examples/driftgate.toml \
  --candidate mock:candidate-fail \
  --report-html reports/fail.html \
  --report-md reports/fail.md
```

### 2. Run against live LLM providers
Set the API keys for the providers referenced in your config:
```bash
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="AIza..."
# Optional: point openai:* at any OpenAI-compatible server (Ollama, vLLM, OpenRouter)
# export OPENAI_BASE_URL="http://localhost:11434/v1"

driftgate eval \
  --config evals/driftgate.toml \
  --baseline openai:gpt-4o \
  --candidate google:gemini-2.5-flash \
  --judge openai:gpt-4o \
  --trials 3 \
  --report-html reports/migration.html \
  --report-md reports/migration.md
```

---

## CLI Reference & Exit Codes

```text
driftgate eval [OPTIONS]

Options:
  -c, --config <PATH>       Path to driftgate.toml [default: driftgate.toml]
      --baseline <SPEC>     Override baseline model (<provider>:<model>)
      --candidate <SPEC>    Override candidate model (<provider>:<model>)
      --judge <SPEC>        Override judge model (<provider>:<model>)
      --trials <N>          Override trials per test case (computes pass^N)
      --temperature <T>     Override sampling temperature (e.g. 0.0 for deterministic runs)
      --strip-fences        Strip ```json markdown fences before schema validation
      --mock                Force built-in mock providers (no API keys needed)
      --report-html <PATH>  Write self-contained HTML Migration Readiness Report
      --report-md <PATH>    Write GitHub-flavored Markdown report (great for PRs)
```

| Exit Code | Meaning | CI/CD Action |
| :---: | --- | --- |
| `0` | **PASS — Safe to Migrate** | Allow merge / deployment |
| `1` | **FAIL — Regression Detected** | Block merge / hold model upgrade |
| `2` | **Error** (invalid config, missing API key, network failure) | Fail job and alert |

Supported `<provider>:<model>` prefixes: `openai:*`, `google:*` / `gemini:*`, and `mock:*` (`mock:baseline`, `mock:candidate-pass`, `mock:candidate-fail`, `mock:candidate-bad-schema`, `mock:judge`).

---

## Organizing Your Eval Suite

Keep your evaluation assets right next to your application code:

```text
evals/
├── driftgate.toml            # Models, concurrency, rate limits, and gate thresholds
├── schemas/
│   └── output.schema.json    # Strict JSON Schema your app expects
└── traces/
    ├── smoke.jsonl           # 10–15 critical cases (runs fast on every PR)
    ├── regression.jsonl      # Past production bugs (never regress again)
    └── edge_cases.jsonl      # Tricky math, missing fields, long inputs
```

### `driftgate.toml` Example
```toml
[models]
baseline  = "openai:gpt-4o"
candidate = "google:gemini-2.5-flash"
judge     = "openai:gpt-4o"

[execution]
dataset         = "./traces/smoke.jsonl"
trials_per_case = 3
concurrency     = 8
max_rpm         = 60
randomize_ab    = true

[checks]
json_schema     = "./schemas/output.schema.json"
required_fields = ["summary", "risks"]

[gate]
min_deterministic_pass = 0.95
min_pass_k             = 0.90
min_judge_win_or_tie   = 0.85
max_cost_increase_pct  = 0.0
```

### `traces.jsonl` Format (one JSON object per line)
```json
{"id":"case-01-q3-briefing","system_prompt":"Return strict JSON.","input":"Q3 ARR grew 14% to $42M, churn rose to 4.8%.","must_contain":["4.8%","churn"],"rubric":"Must accurately flag churn increase without inventing numbers."}
```

---

## 3-Stage CI/CD Rollout Strategy

1. **Pull Requests (Fast Gate):** Trigger `driftgate eval` only when `prompts/` or model configs change, running `traces/smoke.jsonl` with `--trials 1`.
2. **Nightly / Pre-Release (Deep Gate):** Run the full suite with `--trials 3` and the blind pairwise judge, publishing `--report-md` to `$GITHUB_STEP_SUMMARY` and uploading `--report-html` as a workflow artifact.
3. **Model Upgrades:** Run `driftgate eval --baseline <current> --candidate <new>` against the full suite; only flip production traffic when DriftGate exits `0`.

See [.github/workflows/ci.yml](.github/workflows/ci.yml) for a complete, working GitHub Actions workflow.

---

## AI Agent Integration Playbook

If you are an **AI coding agent** tasked with adding DriftGate to a repository:

1. **Install/Build:** Compile with `cargo build --release` (produces a single binary at `target/release/driftgate`).
2. **Create `evals/`:** Add `evals/driftgate.toml`, an optional JSON Schema in `evals/schemas/`, and at least 5–10 representative test cases in `evals/traces/smoke.jsonl` derived from the target app's real prompts.
3. **Verify offline first:** Run `driftgate eval --config evals/driftgate.toml --mock --report-md reports/check.md` to confirm schema/config wiring without spending API credits.
4. **Wire into CI:** Copy `.github/workflows/ci.yml`, add `OPENAI_API_KEY` / `GEMINI_API_KEY` as GitHub Actions secrets, and gate merges on DriftGate's exit code (`0` vs `1`).

---

## Development & Testing

```bash
# Run all unit and integration tests (offline, uses MockProvider)
cargo test
```
