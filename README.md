# codeit

A from-scratch, zero-framework agentic coding harness for local LLMs. `codeit` lets locally hosted models (Ollama or vLLM) read, search, edit, and verify code inside git repositories through a bounded, traced action loop. It supports any OpenAI-compatible local or remote model and is specifically engineered and benchmarked for running small 3B to 7B models on constrained 6GB VRAM hardware.

## Features

- **Zero agent frameworks:** Built directly on Python 3.12, `httpx`, `pydantic`, `tree-sitter`, `prompt_toolkit`, and `rich`.
- **Grammar-constrained actions:** Emits one Pydantic discriminated-union JSON action per turn via vLLM `guided_json` or Ollama `response_format`, with a measured fallback parser and a read-only schema for `/ask`.
- **KV-cache-aware context management:** Pins a compact 3-tier `tree-sitter` repo map at Turn 0, appends 1-line structural deltas after edits, calibrates token estimates online via EMA, and compacts turns in batches (90% to 60% watermarks) to preserve prompt prefixes.
- **Pluggable edit strategies with AST validation:** Supports `search_replace` (with whitespace-tolerant fallback and closest-line hints), `whole_file` (with full-read checks, line-gutter stripping, and top-level symbol preservation), and `udiff` (`git apply --check`), all validated with `ast.parse` and per-file byte snapshots.
- **Upfront task routing:** Classifies tasks once before Turn 0 (`heuristic` or constrained `llm`) to select specialist prompts, context-aware edit strategies, step floors, and read-only `/ask` execution without invalidating the KV prefix.
- **Index-neutral git checkpoints:** Uses a temporary `GIT_INDEX_FILE` and `git write-tree` for per-turn rollback and session-scoped commits without modifying `.git/index` or `git stash`.
- **Interactive terminal workbench:** Inline `prompt_toolkit` shell with `@file` and `/` completions, live Ollama/vLLM model discovery, two-stage streamed `/ask`, persistent multi-chat sessions, and active-model commit drafting.
- **Reproducible evaluation suite:** 15 self-authored Python tasks with deterministic `pytest` oracles, JSONL per-step tracing, OFAT ablation sweeps, and an 8-category failure taxonomy generated directly from trace files on disk.

## Quick Start

### Prerequisites

- Python 3.12 (`uv` recommended)
- Git
- A running local or remote [Ollama](https://ollama.com/) or [vLLM](https://docs.vllm.ai/) server

### Installation

```bash
git clone <repo-url>
cd codeit-agentic-harness-project

# Install with uv (creates .venv with Python 3.12)
uv sync

# Or with pip inside a Python 3.12 virtualenv
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Basic Usage

```bash
# Start the interactive workbench in the current git repository
codeit

# Run a single headless edit with automated pytest verification
codeit edit --repo /path/to/repo --mode routed --verify "pytest -q" \
  "Fix the off-by-one bug in paginate.py"

# Run the 15-task benchmark suite
codeit eval --mode routed
```

## Architecture

### System Overview

```mermaid
flowchart LR
    User(["CLI & Interactive Shell"]) --> Harness

    subgraph Harness["Core Agent Harness (Python 3.12)"]
        direction TB
        Route["Turn-0 Router & Budgets"]
        Loop["Bounded Loop & Loop Guards"]
        Ctx["KV-Aware Context Manager"]
        Route --> Loop
        Loop <--> Ctx
    end

    Harness <-->|"SSE Stream + JSON Schema"| LLM["Local LLM Serving (Ollama / vLLM)"]
    Harness <-->|"Read / Search / Edit / Run"| Tools["Tools & Git Workspace (AST, tree-sitter, Checkpoints)"]
    Harness -->|"Append-Only JSONL"| Eval["Traces & Offline Eval (OFAT, Taxonomy)"]
```

### Multi-Turn Execution Flow

```mermaid
flowchart TD
    Start(["User Prompt / Eval Task"]) --> Setup["Turn-0 Setup: Probe Ctx + Route + Repo Map"]
    Setup --> Ctx["Build Prompt: Append-Only / Compact at 90%"]
    Ctx --> LLM["Stream Constrained JSON Action"]
    LLM --> Act{"Action Type"}

    Act -->|read / search / run| Tool["Run Tool & Cap Output"]
    Act -->|edit_file| Edit["Validate AST/Symbols & Apply"]
    Act -->|done| Verify{"Verify Code (pytest -vv)"}

    Tool --> Guard["Loop Guard & Budget Check"]
    Edit --> Guard

    Verify -->|Pass| Done(["Success: Review Diff / Commit"])
    Verify -->|Fail| Guard

    Guard -->|Continue| Ctx
    Guard -->|Halt / Exhausted| Rollback(["Rollback to Git Checkpoint"])
```

### Core Subsystems

- **LLM Wire Layer (`llm/`):** Thin `OpenAICompatBackend` over `/v1/chat/completions` with SSE streaming to separate prefill latency (`ttft_s`) from pure decode throughput (`decode_tok_s`) and capture `cached_tokens`. Probes actual allocated server context (`vLLM /v1/models` `max_model_len`, or Ollama `/api/ps` with a cold-start zero-token `/api/generate` preload instead of trusting theoretical training maxes).
- **Action Protocol (`actions/`):** Discriminated union over `read_file`, `search`, `edit_file`, `run_command`, and `done`. The JSON Schema is parameterized per edit strategy and narrows to `ReadOnlyAction` during `/ask`. Every step records its `parse_path` (`constrained`, `unconstrained`, `fallback`, or `failed`).
- **Context & Budgets (`harness/context.py`, `harness/budget.py`):** Enforces explicit caps on steps, failed verification retries, cumulative tokens, wall time, and per-turn context. Keeps messages strictly append-only until 90% of `max_context_tokens`, then evicts oldest turns down to 60% in one batch and refreshes the Turn-0 repo map. Truncates long observations with 40% head / 60% tail retention so `pytest` assertion errors at the bottom are preserved.
- **Code Retrieval & Repo Map (`tools/repo_map.py`, `tools/retrieval.py`):** Generates a 3-tier repo summary (directory symbols, keyword-ranked paths, or directory counts) capped at `min(600 tokens, 15% ctx)`. `search` combines `tree-sitter` Python definitions with non-definition `[References]` call sites and falls back to plain grep for non-Python text.
- **Loop Guards & Verification (`harness/guards.py`, `harness/verify.py`):** Fingerprints actions without `thought` to detect repeated identical calls (one-shot nudge + `temperature=0.25` recovery before halting), period-2/3 oscillations, and consecutive edit/parse failures. Verification defaults to `done`-gated execution (upgrading `pytest -q` to `-vv --tb=short --no-header`) with a `max_steps` auto-verify safety net.
- **Execution Safety (`tools/run.py`):** Implements accident containment rather than an adversarial security sandbox: `shell=False`, `argv` lists, pinned `cwd`, 30s timeout, 8KB output cap, allowlisted environment scrubbing (`PYTHONDONTWRITEBYTECODE=1` avoids stale bytecode on fast edit loops), and a binary/git deny-list. For OS-level isolation, run `codeit` inside the bundled Docker/Podman container.
- **Observability & Prompts (`harness/trace.py`, `prompts/`, `ui/events.py`):** All prompts live in `src/codeit/prompts/` as versioned text templates (`system_v1` to `v3`, `route_*_v1`, `ask_v1`, `ask_answer_v1`, `commit_msg_v1`) so every run attributes outcomes to an exact prompt version. Core harness code emits typed `UIEvent` objects to an `EventSink` protocol with zero terminal imports, and flushes a self-contained JSONL trace (`Header`, `Step*`, `End`, plus optional `EvalOutcome` or `CommitEvent`) per step.

## Hardware Budget (6GB VRAM & Remote Scaling)

`codeit` targets constrained consumer GPUs such as an RTX 3050 Laptop (6GB VRAM) while scaling automatically when pointed at larger local or remote GPUs.

| Model / Serving Point | Weights | Usable Context | Notes |
|---|---|---|---|
| Qwen2.5-Coder-3B-Instruct-AWQ (vLLM, 6GB) | ~2.2GB | 32k+ | Fast path on 6GB VRAM |
| Qwen2.5-Coder-7B-Instruct Q4_K_M (Ollama, 6GB) | ~4.7GB | ~8k to 16k | Partial CPU offload if context grows too large |
| Qwen2.5-Coder-7B-Instruct-AWQ (vLLM, 6GB) | ~5.2GB | Very tight | Requires low `--max-model-len` |
| Qwen2.5-Coder-14B-Instruct Q4_K_M (Ollama, Colab L4 24GB) | ~9.0GB | 8k to 16k | Served remotely via `cloudflare-tunnel/codeit_proxy.ipynb` |

With GQA fp16 KV cache, 7B consumes roughly 57KB/token (~0.9GB at 16k) and 3B consumes roughly 36KB/token. Useful server-side flags on 6GB cards include `OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_FLASH_ATTENTION=1` (halves KV-cache VRAM), or vLLM's `--enable-prefix-caching` and n-gram prompt-lookup speculative decoding.

## Benchmarks & Reproducibility

`codeit` includes 15 self-authored Python tasks (`src/codeit/eval/tasks/`) with deterministic `pytest` oracles across five categories: bug fixes (5), type hints (3), helper extraction (2), multi-file refactors (3), and API/docstring changes (2).

- **Why self-authored tasks:** Quantized 3B to 7B models sit near the noise floor on SWE-bench-lite, hiding harness-level effects. Self-authored tasks isolate edit format, retrieval, retry, grammar, and routing deltas cleanly (at the tradeoff of not being comparable to SWE-bench leaderboards).
- **OFAT ablation:** `--sweep ablation` holds the baseline (`search_replace`, `tree_sitter`, `max_edit_retries=3`, `constrain=True`) fixed and varies one axis at a time (7 configs x 15 tasks = 105 runs instead of 540 in a full Cartesian grid).
- **Quantization confounding:** Comparing 3B-AWQ (vLLM) and 7B-Q4_K_M (Ollama) varies model size, quantization, and engine simultaneously; treat cross-model comparisons as end-to-end 6GB serving points.

### Reproducing the Sweeps

All tables below are generated strictly from `.jsonl` trace files on disk (zero LLM calls needed for `--report-from`):

```bash
# 1. Harness ablation sweep (7 OFAT configs x 15 tasks)
codeit eval --sweep ablation --backend ollama --sweep-dir traces/sweep-ablation --resume

# 2. Router comparison sweep (direct vs routed)
codeit eval --sweep router --backend ollama --sweep-dir traces/sweep-router --resume

# 3. Multi-model sweep on a single 6GB GPU (run one server at a time into the same dir)
codeit eval --sweep models --backend vllm --sweep-dir traces/sweep-models --resume
codeit eval --sweep models --backend ollama --sweep-dir traces/sweep-models --resume

# 4. Regenerate all Markdown tables offline from trace files
codeit eval --report-from traces/sweep-ablation
codeit eval --report-from traces/sweep-router-20261219-171035
codeit eval --report-from traces/colab_scaling
```

### Cross-Scale Summary (3B vs 7B vs 14B)

Compiled directly from `traces/sweep-ablation/`, `traces/sweep-router-20261219-171035/`, and `traces/colab_scaling/`:

| Model / Hardware | Mode & Edit Strategy | pass@1 | tok/task | wall_s | mean_ttft_s | cached_tok% |
|---|---|---|---|---|---|---|
| `qwen2.5-coder:3b` (RTX 3050 6GB) | direct (`search_replace`) | 3/15 (20.0%) | 5924 | 9.52 | - | - |
| `qwen2.5-coder:3b` (RTX 3050 6GB) | direct (`whole_file`) | 8/15 (53.3%) | 4471 | 10.66 | - | - |
| `qwen2.5-coder:7b` (RTX 3050 6GB) | direct (`search_replace`) | 4/15 (26.7%) | 7234 | 14.97 | 0.208 | 85.8% |
| `qwen2.5-coder:7b` (RTX 3050 6GB) | routed (specialist + guards) | 11/15 (73.3%) | 7762 | 18.72 | 0.208 | 85.8% |
| `qwen2.5-coder:14b` (Colab L4 24GB) | direct (`search_replace`) | 11/15 (73.3%) | 7221 | 34.81 | 0.583 | 87.7% |

On `direct` mode (`search_replace`), scaling from 7B to 14B lifts `pass@1` from 26.7% to 73.3%. Applying `codeit`'s routed harness (upfront task routing, context-aware `whole_file` + AST guards, `pytest -vv` diffs, and hybrid symbol/reference search) lets the local 7B model on 6GB VRAM match the 14B `direct` score (11/15, 73.3%) in nearly half the wall time (18.72s vs 34.81s).

### Harness Ablation (`ollama / qwen2.5-coder:3b`, RTX 3050 6GB, 105 runs)

#### Edit Format

| edit_strategy | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| search_replace | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| udiff | 0/15 (0.0%) | - | 5877 | 10.78 | 50.1 | 0.0% |
| whole_file | 8/15 (53.3%) | 4.25 | 4471 | 10.66 | 51.5 | 9.5% |

#### Retrieval Mode

| retrieval | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| tree_sitter | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| grep | 3/15 (20.0%) | 3.67 | 6142 | 8.84 | 51.7 | 1.2% |

#### Retry Budget

| max_edit_retries | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| 1 | 2/15 (13.3%) | 3.50 | 2894 | 5.19 | 51.5 | 1.8% |
| 3 | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| 6 | 3/15 (20.0%) | 3.33 | 6051 | 8.41 | 51.4 | 1.2% |

#### Constrained Decoding

| constrain | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| on | 3/15 (20.0%) | 3.67 | 5924 | 9.52 | 48.6 | 1.2% |
| off | 3/15 (20.0%) | 4.00 | 5393 | 8.55 | 53.7 | 92.6% |

#### Failure Taxonomy (83 Failed Runs Across 105)

| category | count | share |
|---|---|---|
| bad_edit_format | 36 | 43.4% |
| loop | 25 | 30.1% |
| hallucinated_api | 10 | 12.0% |
| wrong_logic | 6 | 7.2% |
| runtime_error | 4 | 4.8% |
| gave_up_early | 2 | 2.4% |

Key findings from the 3B sweep:
- `whole_file` lifted `pass@1` from 20.0% to 53.3% (8/15) while using 25% fewer total tokens/task (`4,471` vs `5,924`) because it eliminated failed match retries. `udiff` scored 0/15 due to hunk header and line-number errors.
- Format and loop failures (`bad_edit_format` 43.4% + `loop` 30.1% = 73.5%) outnumbered logic failures (`wrong_logic` 7.2%) by 10 to 1.
- Disabling constrained decoding pushed fallback parses from 1.2% to 92.6% at ~10% higher throughput (`53.7` vs `48.6` tok/s).
- `ContextManager` held the 3,500-token ceiling with zero `context_exhausted` failures across all 105 runs.

### Router & Hardening Sweep (`ollama / qwen2.5-coder:7b`, RTX 3050 6GB, 30 runs)

Evaluates upfront task routing, pinned `[Repo]` maps + live deltas, full-read and symbol-preservation `whole_file` guards, `done`-gated verification with full `pytest -vv` diffs, and hybrid definitions+references `search`.

#### Router Mode

| mode | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| direct | 4/15 (26.7%) | 5.50 | 7234 | 14.97 | 23.7 | 0.0% |
| routed | 11/15 (73.3%) | 5.73 | 7762 | 18.72 | 23.1 | 0.0% |

#### Inference & KV-Cache Telemetry

| backend / model | mean_ttft_s | decode_tok/s | cached_tok% | prefix_invalidations |
|---|---|---|---|---|
| ollama / qwen2.5-coder:7b | 0.208 | 25.3 | 85.8% | 0 |

Key findings from the 7B sweep:
- `routed` beat `direct` by +46.6 pp (73.3% vs 26.7%) with 0.0% fallback parses, solving 100% of `api_docstring` (2/2) and `helper_extract` (2/2), 80% of `bug_fix` (4/5), 67% of `type_hints` (2/3), and multi-file `refactor_rename_multi_file`.
- Pinned Turn-0 repo maps, append-only structural deltas, and watermarked epoch compaction sustained an 85.8% KV-cache hit rate with 0 prefix invalidations and 0.208s mean TTFT.

### 14B Scaling Run (`ollama / qwen2.5-coder:14b`, Colab L4 24GB, 15 runs)

Generated directly from `traces/colab_scaling/` via `codeit eval --report-from traces/colab_scaling`. All 15 tasks ran in `direct` mode (`search_replace`, `max_steps=8`, `max_context_tokens=3500`, `constrain=True`) against Ollama serving `qwen2.5-coder:14b` on a Google Colab L4 GPU over a Cloudflare tunnel.

#### Model Summary

| backend / model | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| ollama / qwen2.5-coder:14b | 11/15 (73.3%) | 6.45 | 7221 | 34.81 | 21.0 | 12.2% |

#### Pass Rate by Task Category

| category | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |
|---|---|---|---|---|---|---|
| api_docstring | 2/2 (100.0%) | 7.50 | 8148 | 42.06 | 21.0 | 13.3% |
| bug_fix | 4/5 (80.0%) | 4.00 | 3360 | 22.00 | 20.7 | 15.0% |
| helper_extract | 1/2 (50.0%) | 9.00 | 9584 | 39.36 | 21.8 | 6.2% |
| refactor | 1/3 (33.3%) | 9.00 | 10093 | 43.74 | 21.0 | 12.0% |
| type_hints | 3/3 (100.0%) | 7.33 | 8591 | 39.35 | 20.8 | 13.6% |

#### Failure Taxonomy (4 Failed Runs)

| category | count | share |
|---|---|---|
| loop | 2 | 50.0% |
| hallucinated_api | 1 | 25.0% |
| wrong_logic | 1 | 25.0% |

#### Inference & KV-Cache Telemetry

| backend / model | mean_ttft_s | decode_tok/s | cached_tok% | prefix_invalidations |
|---|---|---|---|---|
| ollama / qwen2.5-coder:14b | 0.583 | 25.3 | 87.7% | 0 |

Key findings from the 14B scaling run:
- `bad_edit_format` dropped to 0 even under `search_replace` (`direct` mode), confirming that exact-match edit reliability improves sharply between 7B and 14B.
- `14b direct` solved 100% of `type_hints` (3/3) and `api_docstring` (2/2) and 80% of `bug_fix` (4/5). Two of the four failures were multi-file refactors (`refactor_dispatch_ops`, `refactor_to_dataclass`) that ran out of `max_steps=8`, and the other two hit `LoopGuard` (`extract_money_validator`, `fix_parser_bug`).
- Prefix caching remained effective over the remote tunnel at 87.7% cached prompt tokens with 0 prefix invalidations, with higher TTFT (0.583s vs 0.208s locally) reflecting tunnel network latency plus larger-model prefill.

## Design Decisions (`codeit` vs. Aider & OpenHands)

| Dimension | Aider / OpenHands | `codeit` | Rationale |
|---|---|---|---|
| Edit formats | Aider selects a fixed format per frontier model | Pluggable `search_replace`, `udiff`, `whole_file` behind one protocol + context-aware auto-selection | Small-model edit reliability is empirical; `whole_file` wins on small files while `search_replace` handles large files (>25% context). |
| Repo discovery | Aider injects a PageRank `tree-sitter` repo map every turn | Compact 3-tier `[Repo]` pinned at Turn 0 + 1-line tail `[Repo delta]` | Re-rendering the repo map at the front of the prompt every turn busts KV prefix caches on 6GB VRAM. |
| Execution safety | OpenHands runs tools inside Docker containers | Accident containment in `run_command` + optional session-level Docker/Podman wrapper | Avoids per-command container overhead on trusted local repos while providing full OS isolation when needed. |
| Observability | OpenHands multi-process typed event stream | Flat per-run JSONL (`traces/*.jsonl`) with `EvalOutcome` appended | Self-contained trace files make `jq` inspection, crash recovery, and offline table generation trivial with no database. |
| Action grammar | Free-form tool calls or markdown code blocks | Single Pydantic-discriminated JSON action enforced via constrained decoding | Small models degrade on multi-action batches; schema constraints eliminate most formatting failures. |

## Interactive Workbench

Run `codeit` in a git repository (or `codeit chat --repo <path> --resume`) to open the inline `prompt_toolkit` shell. All output stays in normal terminal scrollback so diffs and answers remain copy-pasteable over SSH or tmux.

- Type `/` for slash-command completion or `@` anywhere in a prompt to tab-complete repo file paths.
- After each edit turn, inspect the colored diff and choose **Commit** (drafted by the currently loaded model to avoid 6GB VRAM model swaps, staging strictly session-modified files), **Keep uncommitted**, **View full diff**, or **Revert** (restores only the current turn's git checkpoint).
- Persistent chat sessions live under `~/.local/state/codeit/sessions/` (outside target repos) with per-session `/verify` settings and dirty-tree switch guards.

| Command | Action |
|---|---|
| `/ask <question>` | Force two-stage read-only Q&A (streamed Markdown answer, zero edits) |
| `/model` | Select backend (`ollama` / `vllm`), configure URLs, and pick from live models |
| `/settings` | Configure mode, router backend, edit strategy, retrieval, verify, and budgets |
| `/verify [cmd \| off]` | Set or disable verification for the current session |
| `/diff`, `/commit`, `/undo` | Inspect session diff, commit session files, or revert the last kept turn |
| `/sessions`, `/new`, `/rename`, `/history` | Manage persistent multi-chat sessions |
| `/trace`, `/repo [path]`, `/help`, `/exit` | View last-run telemetry, switch target repo, show help, or exit |

## Scripting & Python API

### Shell Automation

Pass `--plain` when capturing or piping stdout to disable Rich spinners and ANSI escape codes:

```bash
# Single edit returning the JSONL trace path
TRACE_PATH=$(codeit edit \
  --repo /path/to/repo \
  --mode routed \
  --verify "pytest -q" \
  --plain \
  "Fix the off-by-one bug in paginate.py")

# Targeted eval subset exported to Markdown
codeit eval --tasks fix_empty_input,add_type_hints_vec --mode routed --plain > report.md

# Inspect trace steps with jq
jq -c 'select(.type == "step") | {step, action: .parsed_action.action, ok: .tool_result.ok, ttft_s, decode_tok_s, cached_tokens}' "$TRACE_PATH"
```

Common CLI flags: `--mode {direct,routed}`, `--router-backend {heuristic,llm}`, `--edit-strategy {search_replace,udiff,whole_file}`, `--verify-on {done,edit}`, `--max-steps`, `--max-edit-retries`, `--max-total-tokens`, `--max-wall-time`, `--max-context-tokens`, `--no-constrain`, `--no-stream`, `--no-adaptive-max-tokens`, and `--plain`.

### Python API

```python
from pathlib import Path
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Step, read_trace
from codeit.llm import OllamaBackend

backend = OllamaBackend(model="qwen2.5-coder:7b")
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

## Docker & Podman

`codeit` includes a multi-stage `Dockerfile`, `compose.yaml`, and a `scripts/codeit-docker` wrapper supporting both Docker and rootless Podman. The image bundles Python 3.12, `git`, `pytest`, `ruff`, and all 15 eval fixtures, connecting to Ollama/vLLM on the host or over a remote tunnel (see `cloudflare-tunnel/codeit_proxy.ipynb` for Colab L4 serving).

```bash
# Build the harness image
docker build -t codeit:local .

# Launch interactive mode against the current repository (connects to host Ollama)
./scripts/codeit-docker

# Point at a remote Ollama/vLLM endpoint (e.g. Cloudflare tunnel)
CODEIT_OLLAMA_URL="https://<tunnel>.trycloudflare.com" ./scripts/codeit-docker

# Run headless edit or eval commands (auto-disables TTY when piped)
./scripts/codeit-docker edit --verify "pytest -q" --plain "Fix paginate.py"
./scripts/codeit-docker eval --tasks fix_empty_input --plain
```

`scripts/codeit-docker` automatically maps host UID/GID (`--userns=keep-id` on Podman, `--user uid:gid` on Docker), disables SELinux container relabeling (`--security-opt label=disable`) on enforcing hosts, mounts `$PWD` at `/workspace/<repo-name>` to keep multi-repo sessions isolated in the persistent `codeit-state` volume, and forwards host git identity for `/commit`.

## Remote GPU Serving (Colab + Cloudflare Tunnel)

To run larger models (such as `qwen2.5-coder:14b`) without local VRAM limits, open `cloudflare-tunnel/codeit_proxy.ipynb` on a Google Colab GPU runtime (for example, NVIDIA L4 24GB). The notebook starts Ollama with `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, and an 8k to 16k context window, then exposes it over a temporary `trycloudflare.com` URL:

```bash
export CODEIT_OLLAMA_URL="https://<your-tunnel>.trycloudflare.com"
export CODEIT_OLLAMA_MODEL="qwen2.5-coder:14b"

codeit
# Or run an eval sweep against the remote endpoint
codeit eval --sweep models --backend ollama --model qwen2.5-coder:14b --sweep-dir traces/colab_scaling
```

## Configuration & Environment Variables

Interactive preferences and per-repo `/verify` defaults persist atomically at `$XDG_CONFIG_HOME/codeit/config.json` (default: `~/.config/codeit/config.json`). Chat sessions persist under `$XDG_STATE_HOME/codeit/sessions/` (default: `~/.local/state/codeit/sessions/`).

| Variable | Purpose | Default |
|---|---|---|
| `CODEIT_OLLAMA_URL` | Ollama server base URL | `http://127.0.0.1:11434` |
| `CODEIT_OLLAMA_MODEL` | Default Ollama model ID | `qwen2.5-coder:3b` |
| `CODEIT_VLLM_URL` | vLLM server base URL | `http://127.0.0.1:8000` |
| `CODEIT_VLLM_MODEL` | Default vLLM model ID | `Qwen/Qwen2.5-Coder-3B-Instruct-AWQ` |
| `CODEIT_TRACE_DIR` | Output directory for batch `edit`/`eval` JSONL traces | `./traces` |
| `XDG_CONFIG_HOME` | Base directory for saved user config | `~/.config` |
| `XDG_STATE_HOME` | Base directory for chat sessions and interactive traces | `~/.local/state` |

## Repository Structure

```text
src/codeit/
├── harness/          # loop, budgets, router, context, guards, sessions, commit, config, trace
├── llm/              # OpenAI-compat SSE clients (Ollama, vLLM) and live model discovery
├── actions/          # Pydantic discriminated action schemas and fallback parser
├── tools/            # workspace checkpoints, repo_map, read, retrieval, search, run
│   └── edits/        # search_replace, udiff, whole_file, AST and symbol validation
├── ui/               # EventSink protocol, RichLoopUI, RichEvalUI, interactive shell
├── prompts/          # versioned prompt templates (system, router, routes, ask, commit)
├── eval/             # 15 git task fixtures, runner, OFAT sweep, failure taxonomy, reports
└── cli.py
cloudflare-tunnel/
└── codeit_proxy.ipynb # Colab L4 + Ollama + cloudflared remote serving notebook
scripts/codeit-docker  # Docker/Podman wrapper script
Dockerfile             # multi-stage Python 3.12-slim harness image
compose.yaml           # harness-only Compose definition
tests/                 # 159 offline unit tests + 10 @pytest.mark.live tests
```

## Development

Unit tests run completely offline without a live LLM server (using `httpx.MockTransport` and stub backends):

```bash
pytest -m "not live"          # offline unit tests (default)
pytest -m live                # live integration tests (requires running Ollama/vLLM)
ruff check . && ruff format . # lint and format
```
