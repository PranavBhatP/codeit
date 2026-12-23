# codeit — Project Plan

**A self-built agent harness for local-LLM-powered code editing**

---

## Overview

**codeit** is a from-scratch agentic coding assistant harness (no LangChain/AutoGPT-style
frameworks) that lets a locally-hosted LLM autonomously read, search, edit, and verify changes
to a codebase through a bounded action loop. The project measures how reliably small local
models complete bounded code-editing tasks, and how much of that reliability comes from the
*harness* rather than the model.

**Tech stack:** Python 3.12 (core harness), vLLM + Ollama (model serving), Pydantic (action
schema + grammar-constrained decoding), git (edit application/rollback), `tree-sitter`
(code-aware search), optional Go layer (scheduling proxy).

**Timeline:** 8 weeks.

### Hardware budget (drives most design decisions)

Target machine: **RTX 3050 Laptop, 6GB VRAM**. This is the central constraint of the project.

| | weights | usable ctx | notes |
|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct, Q4_K_M (Ollama) | ~4.7GB | ~8–16k | partial CPU offload; slow but works |
| Qwen2.5-Coder-7B-Instruct-AWQ (vLLM) | ~5.2GB | very tight | needs low `--max-model-len`, may not fit |
| Qwen2.5-Coder-3B-Instruct-AWQ (vLLM) | ~2.2GB | 32k+ | the fast path; primary vLLM target |

Rough KV-cache planning math (fp16, GQA): 7B ≈ **57KB/token**, 3B ≈ **36KB/token**. So 16k of
7B context is ~0.9GB — which, on top of 4.7GB of weights, is the whole card.

**Consequence:** the agent cannot hold a repo in context. Context budgeting, retrieval, and
observation truncation are load-bearing components, not Phase 3 polish. Treat the context
window as a managed resource with an explicit accounting layer.

---

## Phase 0 — Scaffold (Days 1–2)

**Goal:** Nothing interesting, done once, correctly.

- `git init`; Python **3.12** venv (vLLM wheels lag new CPython releases — 3.14 will not work).
- `pyproject.toml`, ruff + pytest, `codeit` console entry point.
- **Trace logging first.** A `Trace` object writing newline-delimited JSON per loop step:
  step index, prompt token count, raw completion, parsed action, tool result, wall time,
  tokens/sec. Everything downstream (debugging, eval, writeup) reads these files.

**Exit criteria:** `codeit --version` runs; a stub loop writes a well-formed trace file.

---

## Phase 1 — Model Serving & Action Schema (Weeks 1–2)

**Goal:** A local model that reliably emits schema-valid actions.

- Stand up vLLM and Ollama behind one interface:
  `complete(messages, schema=None) -> Completion` (text + token counts + timing).
  Both speak OpenAI-compatible HTTP; prefer that over Python SDKs to keep the seam thin.
- Define the action schema as Pydantic models: `read_file`, `search`, `edit_file`,
  `run_command`, `done`. One action per turn — easier to trace, and small models handle it
  far better than multi-action batches.
- **Constrain generation rather than parsing it after the fact:** vLLM guided JSON
  (xgrammar backend) and Ollama's schema `format`. Malformed output stops being the common
  case. Keep a tolerant text parser as a documented fallback path — and measure how often
  each path is taken, since Ollama/vLLM constraint support differs and that becomes an
  eval dimension.
- Prompt assembly lives in `prompts/` as versioned templates, not f-strings inline in the loop.

**Exit criteria:** For each of the five action types, the model emits a schema-valid call
that round-trips through the parser, across both backends, logged to a trace.

---

## Phase 2 — File Tools, Edit Application & Minimal Eval (Weeks 3–4)

**Goal:** Actions that do real work, safely — and a way to score them.

- `read_file` (with line-range windowing and a hard output cap) and `search` (grep-based).
- `edit_file` as a **pluggable edit strategy**, applied inside a git-tracked working copy:
  - `search_replace` — exact-match old/new blocks. **Default.**
  - `udiff` — unified diff via git apply.
  - `whole_file` — full rewrite. The dumb baseline; often wins on small models.
  Line numbers and hunk headers are a precision tax a 7B model pays badly, so do not assume
  udiff is the right default. Which format survives contact with a local model is an
  *empirical question this project answers* (Phase 5).
- `run_command` with an explicit, honest threat model: **accident containment, not adversarial
  isolation.** argv lists (no shell), hard timeout, cwd pinned to the working copy, output
  truncated, environment scrubbed, command deny-list. Document what this does *not* stop.
- Rollback via `git stash` / `git checkout` — every task starts from a clean tree and any
  failed edit or failed verification reverts.
- **Minimal eval runner (3 tasks).** Needed now so Phase 3's retry loop has a baseline to
  beat. Each task = git fixture + instruction + verification command.

**Exit criteria:** The agent applies an edit to a real repo with `git diff` showing exactly
the intended change; a failed edit leaves the tree clean; `codeit eval` scores 3 tasks.

---

## Phase 3 — Verification Loop & Retrieval (Weeks 5–6)

**Goal:** Close the loop — the agent checks its own work and retries on failure.

- Run tests/linter after each edit; feed truncated pass/fail output back as an observation.
- Bounded retry with an explicit budget: max iterations, max tokens, max wall time.
  Budget state is visible in the prompt so the model knows it is running out of room.
- **Context manager** (the real work of this phase, given the 6GB budget): token accounting
  per message, observation truncation with head/tail retention, eviction of stale tool
  results, and a running summary of what has already been tried. Measure how often tasks
  fail from context exhaustion versus reasoning failure — this distinction is the most
  interesting number in the project.
- Code-aware retrieval: `tree-sitter` symbol/definition search replacing plain grep.
  Embeddings only if time allows — symbol search is likely to beat them on this task shape.

**Exit criteria:** The agent fails a test, reads the failure, revises its edit, and passes on
a later attempt, with no manual intervention, and the trace shows each step.

---

## Phase 4 — Robustness Pass (Week 7)

**Goal:** Handle the failure modes that actually show up.

- Pre-apply edit validation: reject non-matching search blocks, empty edits, paths outside
  the working copy, and (for Python targets) edits that fail to parse.
- Loop guards: no-progress detection (repeated identical actions), oscillation detection,
  hard caps on every budget.
- Edge cases: multi-file changes, partial application, ambiguous instructions, model asking
  to read a file that does not exist.
- **Failure taxonomy.** Tag every failed trace with a category (bad edit format, context
  exhaustion, wrong file, hallucinated API, gave up early, loop). This table is the
  centerpiece of the writeup — it is the part that shows systems judgment rather than
  prompt luck.

**Exit criteria:** Every catalogued bad-input case produces a clear error and a clean tree.
No hangs, no corrupted state, no partial edits left behind.

---

## Phase 5 — Evaluation & Writeup (Week 8)

**Goal:** A defensible benchmark, not a demo.

- **12–15 self-authored tasks** with deterministic test oracles (type-hint additions, bug
  fixes with a failing test, helper extraction, small refactors, docstring/API changes).
  Self-authored over SWE-bench-lite deliberately: SWE-bench resolve rates for quantized
  7B-class models are near the noise floor, so the results would say nothing about the
  harness. Note the tradeoff — self-authored tasks are not comparable to published numbers.
- Two eval sweeps:
  - **Model/backend:** 3B-AWQ/vLLM vs. 7B-Q4/Ollama vs. (if it fits) 7B-AWQ/vLLM.
    Quantization confounds model-size comparisons — control for it or state it.
  - **Harness ablation** (hold the model fixed, vary the harness): edit format ×
    {search_replace, udiff, whole_file}, retrieval × {grep, tree-sitter}, retry budget ×
    {1, 3, 6}, constrained decoding × {on, off}. Cheaper than the model sweep and more
    informative — it isolates the contribution of *your* work.
- Report: success rate (pass@1), iterations-to-success, tokens per task, latency and
  tokens/sec per backend, failure taxonomy breakdown.
- Writeup: architecture, results tables, and design decisions compared against Aider
  (edit formats, repo map) and OpenHands (sandboxing, event stream) — including where
  codeit deliberately diverges and why.

**Exit criteria:** `codeit eval --sweep` reproduces every table in the README from trace
files on disk.

---

## Deliverables Checklist

- [x] CLI (`codeit` / `codeit chat`, `codeit edit "<instruction>"`, `codeit eval`, `codeit eval --sweep`, `codeit eval --report-from`)
- [x] Interactive inline workbench (`prompt_toolkit` + `RichLoopUI`, live Ollama/vLLM model discovery, `@file` & `/` completions, persistent multi-chat sessions, read-only two-stage `/ask`, checkpoint-safe `/undo`, active-model traced commits)
- [x] Action schema + constrained decoding + fallback parser
- [x] Tools: read / search / edit / run / done
- [x] Pluggable edit strategies (search_replace / udiff / whole_file) + pre-apply AST validation
- [x] Context manager with token accounting, head/tail truncation, and stale-turn eviction
- [x] Verification + bounded retry loop + loop guards
- [x] Self-contained trace logging (JSONL) for every run
- [x] 15-task benchmark suite + eval runner + OFAT ablation & resumable model sweep support
- [x] Deterministic trace-backed failure taxonomy table
- [x] README with architecture + design-decision writeup + reproducible benchmark commands
- [ ] (Stretch) Go scheduling proxy in front of vLLM

---

## Architecture

`codeit` keeps the entire agent loop, context budgeting, edit validation, and trace logging in plain Python 3.12 with zero agent frameworks:

```text
CLI (codeit / codeit chat / codeit edit / codeit eval --sweep)
  ├─► ui/interactive.py (inline prompt_toolkit shell, @file & / completions, menus, diff review)
  │     ├─► llm/discovery.py    (live Ollama /api/tags + /api/ps & vLLM /v1/models + VRAM warnings)
  │     ├─► harness/config.py   (saved user preferences + per-repo verify defaults)
  │     ├─► harness/session.py  (persistent multi-chat SessionStore + Turn-0 [Session History])
  │     └─► harness/commit.py   (active-model commit_msg_v1 generator + CommitEvent tracing)
  └─► harness/loop.py (bounded multi-turn loop + two-stage read-only /ask + checkpoint rollback)
        ├─► harness/budget.py   (steps, retries, derived total tokens, cold-start auto-probed ctx)
        ├─► harness/router.py   (task routing incl. edit-vetoed `ask`, context-aware edit strategy)
        ├─► harness/context.py  (server-calibrated token est., pinned repo map, watermarked compaction)
        ├─► harness/guards.py   (thought-free fingerprinting, identical/oscillation/thrash halts)
        ├─► llm/{ollama,vllm}.py (OpenAI-compatible SSE streaming + JSON Schema constrained decoding)
        ├─► actions/{schema,parse}.py (Pydantic discriminated union + read-only schema + fallback)
        ├─► tools/dispatch.py
        │     ├─► workspace.py   (index-neutral git tree checkpoints, session-scoped commit & stash)
        │     ├─► repo_map.py    (compact Turn-0 [Repo] snapshot + append-only [Repo delta] diffs)
        │     ├─► read.py        (1-indexed windowing, 8KB cap, missing-file path hints)
        │     ├─► retrieval.py   (hybrid tree-sitter definitions + [References] + filename grep fallback)
        │     ├─► edits/         (resilient search_replace | udiff | guarded whole_file + ast.parse)
        │     └─► run.py         (accident containment: no shell, argv, cwd pin, scrubbed env, deny-list)
        ├─► harness/verify.py   (done-gated verification, full pytest -vv diffs, max_steps safety net)
        └─► harness/trace.py    (JSONL: Header, Step*, End, optional EvalOutcome / CommitEvent)
              └─► eval/{runner,sweep,taxonomy,report}.py (reproducible tables strictly from traces)
```

---

## Design Decisions: `codeit` vs. Aider & OpenHands

| Dimension | Aider / OpenHands | `codeit` | Why `codeit` diverges |
|---|---|---|---|
| **Edit formats** | **Aider** selects a model-specific edit format per frontier model (search/replace, udiff, whole-file). | Exposes `search_replace`, `udiff`, and `whole_file` behind one `EditStrategy` protocol and parameterizes the JSON Schema per strategy. | For quantized 3B–7B models, edit-format reliability is an *empirical question*, not a settled assumption — keeping all three intact makes edit format a clean Phase 5 ablation axis. |
| **Codebase retrieval** | **Aider** builds an in-memory `tree-sitter` symbol + reference graph, runs PageRank seeded by chat context, and injects a token-capped repo map into the prompt every turn. | Compact 3-tier `[Repo]` snapshot pinned at Turn 0 (`repo_map.py`, capped at `min(600, 15% ctx)` tokens) + 1-line append-only `[Repo delta]` after mutating steps + hybrid `tree-sitter` definitions & `[References]` search (`retrieval.py`). | Re-rendering a repo map at the front of the prompt every turn busts KV-cache prefix hits on 6GB VRAM. Pinning the initial compact snapshot at Turn 0, appending structural deltas at the tail (0 tokens on non-mutating turns), and refreshing the Turn-0 snapshot only on compaction epochs keeps discovery at 0 turns while sustaining **>85% KV-cache hit rates**. |
| **Execution safety** | **OpenHands** isolates tool execution inside Docker containers. | Honest **accident containment** (`shell=False`, `argv` lists, pinned `cwd`, scrubbed env, 30s timeout, command deny-list) + clean-tree git rollback. | Docker isolation adds container startup latency and operational overhead disproportionate to running local `pytest` on trusted benchmark repos. The threat model is explicitly documented as stopping a confused 3B–7B model from accidental damage, *not* defending against adversarial code. |
| **Observability & eval** | **OpenHands** maintains a typed event stream across runtime and agent processes. | Flat newline-delimited JSON (`traces/*.jsonl`) flushed per step, with an `EvalOutcome` record appended on eval runs. | One self-contained file per run makes debugging (`jq`), crash recovery (truncated last line tolerated), deterministic failure-taxonomy classification (`eval/taxonomy.py`), and offline table regeneration (`--report-from`) trivial with zero database or external manifest. |
| **Action grammar** | Free-form tool calls or markdown code blocks parsed post-hoc. | One Pydantic-discriminated JSON action per turn, enforced via vLLM `guided_json` / Ollama `format`, with a measured fallback parser. | Small models degrade sharply on multi-action batches and malformed JSON; constraining decoding eliminates most format errors while logging `parse_path` lets the ablation measure the exact gain. |

---

## Benchmark Suite & Reproducing Results

`codeit` evaluates on **15 self-authored Python tasks** (`src/codeit/eval/tasks/`) with deterministic `pytest` oracles across five categories:
- **Bug fixes (5):** `fix_empty_input`, `fix_off_by_one`, `fix_parser_bug`, `fix_mutable_default`, `fix_sort_tiebreak`
- **Type hints (3):** `add_type_hints_vec`, `add_type_hints_cache`, `add_type_hints_flags`
- **Helper extraction (2):** `extract_normalize_helper`, `extract_money_validator`
- **Multi-file refactors (3):** `refactor_rename_multi_file`, `refactor_to_dataclass`, `refactor_dispatch_ops`
- **API & docstrings (2):** `api_add_backoff_param`, `api_structured_result`

**Methodological notes:**
- **Why self-authored over SWE-bench-lite:** Quantized 3B–7B models sit near the noise floor on SWE-bench-lite, hiding harness-level differences. Self-authored tasks cleanly separate edit-format, retrieval, retry, and grammar effects — at the tradeoff of not being directly comparable to published SWE-bench leaderboards.
- **OFAT ablation:** `--sweep ablation` holds the baseline (`search_replace`, `tree_sitter`, `max_edit_retries=3`, `constrain=True`) fixed and varies one axis at a time (7 unique configs × 15 tasks = 105 runs instead of 540 in a full Cartesian grid).
- **Quantization confounding:** Comparing 3B-AWQ (vLLM) against 7B-Q4_K_M (Ollama) changes model size, quantization scheme, and serving engine simultaneously; treat model-sweep numbers as end-to-end 6GB-card serving-point comparisons rather than pure parameter-scaling curves.

### Running the Sweeps & Regenerating Tables

All benchmark tables are generated exclusively from `.jsonl` trace files on disk (never hand-assembled):

```bash
# 1. Harness ablation sweep (7 OFAT configs x 15 tasks) on one local server
codeit eval --sweep ablation --backend ollama --sweep-dir traces/sweep-ablation --resume

# 2. Model/backend sweep on a single 6GB GPU (run one server at a time into the same dir)
codeit eval --sweep models --backend vllm --sweep-dir traces/sweep-models --resume
# ...stop vLLM, start Ollama...
codeit eval --sweep models --backend ollama --sweep-dir traces/sweep-models --resume

# 3. Reproduce every Markdown table (Model Comparison, 4 Ablations, Categories, Failure Taxonomy)
#    purely from trace files on disk — zero LLM calls:
codeit eval --report-from traces/sweep-ablation
codeit eval --report-from traces/sweep-models
```

> **Optional server-side 6GB VRAM speedups:** When serving locally, you can pair `codeit`'s
> prefix-stable epoch compaction and streaming TTFT telemetry with server flags such as
> `OLLAMA_KV_CACHE_TYPE=q8_0` (halves KV-cache VRAM on 7B) or vLLM's
> `--enable-prefix-caching` + `--speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4}'`
> (lossless prompt-lookup speedup for `whole_file` edits).

### Harness Ablation Results (`ollama / qwen2.5-coder:3b`, RTX 3050 6GB)

Generated directly from `traces/sweep-ablation/` (105 runs, ~16 min wall time) via `codeit eval --report-from traces/sweep-ablation`:

#### Ablation: Edit Format

| edit_strategy | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| search_replace | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| udiff | 0/15 (0.0%) | - | 5877 | 10.78 | 50.1 | 0.0% |
| whole_file | 8/15 (53.3%) | 4.25 | 4471 | 10.66 | 51.5 | 9.5% |

#### Ablation: Retrieval Mode

| retrieval | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| tree_sitter | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| grep | 3/15 (20.0%) | 3.67 | 6142 | 8.84 | 51.7 | 1.2% |

#### Ablation: Retry Budget

| max_edit_retries | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| 1 | 2/15 (13.3%) | 3.50 | 2894 | 5.19 | 51.5 | 1.8% |
| 3 | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| 6 | 3/15 (20.0%) | 3.33 | 6051 | 8.41 | 51.4 | 1.2% |

#### Ablation: Constrained Decoding

| constrain | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| on | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| off | 3/15 (20.0%) | 4.00 | 5393 | 8.55 | 53.7 | 92.6% |

#### Pass Rate by Task Category (All 105 Runs)

| category | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| api_docstring | 1/14 (7.1%) | 2.00 | 5427 | 10.06 | 51.8 | 14.7% |
| bug_fix | 17/35 (48.6%) | 3.65 | 3681 | 5.82 | 50.0 | 14.6% |
| helper_extract | 2/14 (14.3%) | 5.00 | 4703 | 7.01 | 51.0 | 23.9% |
| refactor | 2/21 (9.5%) | 5.50 | 6960 | 9.06 | 51.7 | 14.7% |
| type_hints | 0/21 (0.0%) | - | 6403 | 14.12 | 51.9 | 14.9% |

#### Failure Taxonomy (83 Failed Runs Across All 105)

| category | count | share |
|---|---|---|
| bad_edit_format | 36 | 43.4% |
| loop | 25 | 30.1% |
| hallucinated_api | 10 | 12.0% |
| wrong_logic | 6 | 7.2% |
| runtime_error | 4 | 4.8% |
| gave_up_early | 2 | 2.4% |

#### Key Findings
- **Edit format dominates on 3B models:** `whole_file` jumped `pass@1` from **20.0% → 53.3% (8/15)** while using **25% fewer tokens/task** (`4,471` vs. `5,924`) than `search_replace` because it eliminated failed match retries and hit **zero `loop` failures**. `udiff` scored **0/15** (8 `bad_edit_format` + 7 `loop`), confirming that hunk headers and line numbers are a precision tax a 3B model cannot pay.
- **Format/loop failures outweigh reasoning failures 10-to-1:** `bad_edit_format` (43.4%) + `loop` (30.1%) accounted for **73.5%** of all failures, whereas pure logic failures (`wrong_logic`) were only **7.2%**.
- **Constrained decoding vs. tolerant fallback:** Turning grammar constraints off pushed `fallback%` from **1.2% → 92.6%**, yet `actions/parse.py`'s fallback parser recovered enough markdown-fenced/prose responses to match `pass@1` (3/15) at ~10% higher throughput (`53.7` vs. `48.6` tok/s).
- **Retry budget saturates at 3:** Moving `1 → 3` improved `pass@1` (13.3% → 20.0%), while `3 → 6` added 0% because stuck `search_replace` runs hit `LoopGuard` instead of self-correcting.
- **Zero context exhaustion:** `ContextManager` held the 3,500-token ceiling with **0 `context_exhausted`** failures across all 105 runs.
- **Why `type_hints` scored 0/21:** Under `search_replace`, the 3B model repeatedly failed multi-line exact matches; under `whole_file`, `max_tokens=512` occasionally truncated longer rewritten files mid-JSON.

### Router & Hardening Sweep Results (`ollama / qwen2.5-coder:7b`, RTX 3050 6GB)

Generated directly from `traces/sweep-router-20261219-171035/` (30 runs = 15 `direct` + 15 `routed`) via `codeit eval --report-from traces/sweep-router-20261219-171035`, measuring the full post-Phase 8 harness (task routing, compact `[Repo]` map + live deltas, full-read & symbol-preservation `whole_file` guards, `done`-gated verification with full `pytest -vv` diffs, hybrid definitions+references `search`, and derived `max_total_tokens`):

#### Ablation: Router Mode

| mode | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| direct | 4/15 (26.7%) | 5.50 | 7234 | 14.97 | 23.7 | 0.0% |
| routed | 11/15 (73.3%) | 5.73 | 7762 | 18.72 | 23.1 | 0.0% |

#### Pass Rate by Task Category (All 30 Runs)

| category | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| api_docstring | 2/4 (50.0%) | 6.50 | 7269 | 20.31 | 23.6 | 0.0% |
| bug_fix | 7/10 (70.0%) | 5.00 | 5581 | 11.55 | 23.5 | 0.0% |
| helper_extract | 2/4 (50.0%) | 7.00 | 8693 | 18.46 | 23.2 | 0.0% |
| refactor | 1/6 (16.7%) | 11.00 | 10735 | 20.12 | 23.6 | 0.0% |
| type_hints | 3/6 (50.0%) | 4.00 | 6811 | 19.00 | 23.0 | 0.0% |

#### Failure Taxonomy (15 Failed Runs Across All 30)

| category | count | share |
|---|---|---|
| bad_edit_format | 5 | 33.3% |
| loop | 5 | 33.3% |
| wrong_logic | 3 | 20.0% |
| hallucinated_api | 2 | 13.3% |

#### Inference Telemetry

| backend / model | mean_ttft_s | decode_tok/s | cached_tok% | prefix_invalidations |
|---|---|---|---|---|
| ollama / qwen2.5-coder:7b | 0.208 | 25.3 | 85.8% | 0 |

#### Key Findings
- **Task routing + harness hardening reached 73.3% pass@1 (11/15) on a local 7B model:** `routed` beat `direct` by **+46.6 pp** (`73.3%` vs. `26.7%`), solving **100%** of `api_docstring` (2/2) and `helper_extract` (2/2), **80%** of `bug_fix` (4/5), **67%** of `type_hints` (2/3), and multi-file `refactor_rename_multi_file` — all with **0.0% fallback** parses.
- **Targeted bottleneck fixes moved `routed` from 53.3% → 73.3% (+20 pp) in one pass:**
  - Full `pytest -vv --tb=short --no-header` diffs unlocked `add_type_hints_flags` (4 steps) by surfacing `typing.List[str] != list[str]` instead of `... use -vv to show`.
  - Distinguishing `def`-to-`lambda` rewrites in `validate_python_symbol_preservation()` unlocked `extract_normalize_helper` (5 steps).
  - Hybrid `search_symbols()` (`[References]` call sites) + `refactor` `min_steps=10` unlocked multi-file `refactor_rename_multi_file`.
- **KV-cache efficiency stayed at 85.8% with 0 prefix invalidations:** Pinned Turn-0 `[Repo]` maps + append-only `[Repo delta]` + watermarked compaction kept warm TTFT at **0.208s** across all 30 runs.

### On the stretch goal

The original plan proposed a Go/gRPC layer for parallel multi-agent task splitting. On a
single 6GB GPU, parallel agents contend for the same weights and KV cache, so there is no
speedup to demonstrate — the result would be a negative one for uninteresting reasons.

A better target for the same amount of Go, on a bottleneck this project will have already
measured: a **scheduling proxy in front of vLLM** — prefix-cache-aware routing (agent loops
share long system-prompt prefixes, so routing by prefix is a real win), admission control
under VRAM pressure, request queueing with per-task budgets, and metrics. Same systems
depth, aimed at a bottleneck the traces prove exists.

---

## Interactive Workbench (`codeit` / `codeit chat`)

Running bare `codeit` in a terminal (or `codeit chat --repo <path>`) launches an inline, Claude-Code/Aider-style workbench built on `prompt_toolkit` and `RichLoopUI`. Everything stays in normal terminal scrollback so diffs and answers remain copy-pasteable over SSH/tmux.

```bash
# Start interactive mode in the current git repository
codeit

# Target another repo or resume the latest saved chat for that repo
codeit chat --repo /path/to/repo
codeit chat --repo /path/to/repo --resume
```

**Core interactive features:**
- **Live model discovery & cold-start auto-context:** `/model` probes Ollama (`/api/tags` + `/api/ps`) and vLLM (`/v1/models`), badges VRAM-loaded models, warns above the 6GB VRAM budget, and preloads cold Ollama models with a zero-token `/api/generate` call so Turn 0 immediately sees the true server-allocated context window.
- **Inline completions:** Type `/` for the slash-command dropdown or `@` anywhere in a prompt to tab-complete repository file paths (automatically stripped of `@` on valid repo paths before reaching the model).
- **Checkpoint-safe multi-turn editing:** Before each edit turn, `Workspace.create_checkpoint()` snapshots the working tree via a temporary `GIT_INDEX_FILE` + `git write-tree` (never touching `.git/index` or `git stash`). If Turn 2 fails or is cancelled with `Ctrl-C`, rollback restores only Turn 2 while keeping Turn 1's accepted edits intact.
- **Post-task diff review & active-model commits:** After each successful edit turn, review the colored diff and choose **Commit**, **Keep uncommitted & continue chatting**, **View full diff**, or **Revert**. Commit messages are drafted by the **currently loaded model** (`prompts/commit_msg_v1.txt`, avoiding 6GB VRAM model swaps), include every pending uncommitted turn's instruction + cumulative diff, trace a `CommitEvent` record, and stage strictly session-modified files so stray untracked files are never swept into commits.
- **Persistent multi-chat sessions & per-chat `/verify`:** Chats persist atomically under `~/.local/state/codeit/sessions/` (outside target repos) with per-session verification commands and a dirty-tree switch guard (`Commit / Stash session files / Keep dirty / Cancel`).
- **Two-stage read-only `/ask` + router auto-routing:** Read-only Q&A separates constrained `read_file`/`search` gathering (Stage 1) from live-streamed unconstrained Markdown synthesis (Stage 2) on the same KV-cached prefix. In `routed` mode, pure questions (*"explain main.py"*, *"why does X fail?"*) auto-route to `ask` (with an edit-verb veto to prevent false positives), while explicit `/ask <question>` guarantees read-only execution unconditionally.

| Command | Action |
|---|---|
| `/ask <question>` | Force read-only two-stage Q&A (live-streamed Markdown answer, zero edits) |
| `/model` | Pick backend (`ollama` / `vllm`), configure server URLs, and select from live models |
| `/settings` | Interactive menu for mode, router backend, edit strategy, retrieval, verify, budgets |
| `/verify [cmd \| off]` | Set or disable verification for the current chat session |
| `/diff` · `/commit` · `/undo` | Inspect session diff, commit pending session files, or revert the last kept turn |
| `/sessions` · `/new` · `/rename` · `/history` | Switch, create, rename, delete, or inspect persistent multi-chat sessions |
| `/trace` · `/repo [path]` · `/help` · `/exit` | View last-run telemetry, switch target repo, show help, or exit |

---

## Scripting Guide

`codeit` is designed to be easy to automate from both shell scripts and Python.

### 1. Shell & Batch Automation

Use `--plain` whenever stdout is captured or piped so Rich spinners and ANSI colors are suppressed and raw paths/Markdown are emitted cleanly:

```bash
# Single edit in a clean git repo (prints the trace path on stdout)
TRACE_PATH=$(.venv/bin/codeit edit \
  --repo /path/to/repo \
  --mode routed \
  --verify "pytest -q" \
  --plain \
  "Fix the off-by-one bug in paginate.py")

# Run a targeted subset of benchmark tasks and save a Markdown report
.venv/bin/codeit eval \
  --tasks fix_empty_input,add_type_hints_vec \
  --mode routed \
  --plain > report.md

# Resumable overnight sweep + offline report regeneration
.venv/bin/codeit eval --sweep ablation --backend ollama --sweep-dir traces/my-sweep --resume --plain
.venv/bin/codeit eval --report-from traces/my-sweep --plain > ablation.md
```

**Key flags for scripts:**
- `--mode {direct,routed}` + `--router-backend {heuristic,llm}`: opt into task-specific prompt/preset routing.
- `--edit-strategy {search_replace,udiff,whole_file}`: override the edit format (e.g. `whole_file` for small files on 3B models, `search_replace` for larger files).
- `--verify-on {done,edit}`: when to run `--verify` (`done` [default] verifies once edits finish and the model emits `done`; `edit` verifies eagerly after every `edit_file`).
- `--max-steps`, `--max-edit-retries`, `--max-total-tokens` (optional hard cap; defaults to `max_steps × 0.75 × max_context_tokens`), `--max-wall-time`, `--max-context-tokens`: enforce hard resource bounds per run.
- `--no-stream` / `--no-adaptive-max-tokens`: toggle Phase 7 optimizations for controlled comparisons.
- `--plain`: disable Rich UI and emit raw pipe-friendly output.

### 2. Python API

You can drive the loop, backends, eval runner, and trace analyzer directly from Python:

```python
from pathlib import Path
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Step, read_trace
from codeit.eval import classify_trace_file, format_sweep_report, run_eval
from codeit.llm import OllamaBackend

backend = OllamaBackend(model="qwen2.5-coder:3b")
try:
    trace_path = run_model_loop(
        "Fix average() in stats.py so it returns 0.0 on an empty list.",
        Path("traces"),
        backend,
        repo_dir=Path("/path/to/clean-repo"),
        mode="routed",
        verify_argv=["pytest", "-q"],
        budget=BudgetConfig(max_steps=8, max_edit_retries=3),
    )
finally:
    backend.close()

records = read_trace(trace_path)
end = next(r for r in reversed(records) if isinstance(r, End))
steps = [r for r in records if isinstance(r, Step)]
print(f"status={end.status}, steps={len(steps)}")
```

### 3. Inspecting Traces with `jq`

Every run writes a self-contained JSONL file (`Header`, `Step*`, `End`, and `EvalOutcome` on eval runs):

```bash
# View run config and final status
jq 'select(.type == "header" or .type == "end" or .type == "eval")' traces/<run>.jsonl

# Summarize per-step action, TTFT, decode tok/s, and prefix cache hits
jq -c 'select(.type == "step") | {step, action: .parsed_action.action, ok: .tool_result.ok, ttft_s, decode_tok_s, cached_tokens, guard_event}' traces/<run>.jsonl
```

---

## Repo Structure

```
src/codeit/
├── harness/          # loop, budgets, router, context, guards, sessions, commit, config, trace
├── llm/              # vLLM + Ollama OpenAI-compat clients + live model discovery
├── actions/          # Pydantic action schema (edit + read-only) + parser/fallback
├── tools/            # workspace checkpoints, repo_map, read, retrieval, search, run
│   └── edits/        # pluggable edit strategies + AST/symbol validation
├── ui/               # typed EventSink, RichLoopUI, RichEvalUI, inline interactive shell
├── prompts/          # versioned prompt templates (system, router, routes, ask, commit_msg)
├── eval/
│   ├── tasks/        # 15 benchmark fixtures (git repos + oracles)
│   ├── runner.py
│   ├── sweep.py
│   ├── taxonomy.py
│   └── report.py
└── cli.py
tests/                # offline harness unit tests (150+ tests, no live server required)
traces/               # JSONL run logs (gitignored; interactive traces default to ~/.local/state/codeit/traces)
```
