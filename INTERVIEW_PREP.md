# `codeit` — Technical Interview Prep Guide (SDE & AI Developer)

> **How to use this doc:**
> - **[Part 1 — Quick Revision Sheet](#part-1-quick-revision-sheet-5-min-pre-interview-scan):** Read right before an interview. High-level diagrams, headline numbers, 1-line concepts, tradeoffs, and war-story triggers.
> - **[Part 2 — In-Depth Guide](#part-2-in-depth-guide-one-time-deep-read):** Read once to master the internals, math, design decisions, STAR stories, and likely interview Q&As.

---

# Part 1: Quick Revision Sheet (5-Min Pre-Interview Scan)

## 1. 30-Second Pitch
- **Problem:** Frontier coding agents assume 128k+ context and strong models. On a **6GB VRAM** laptop GPU (RTX 3050), quantized 3B–7B models have tiny usable context and fail constantly on edit formatting, JSON syntax, and infinite loops.
- **Solution:** Built **`codeit`** from scratch in Python 3.12 (`~10.9K` LOC, **zero agent frameworks**) — implementing the bounded loop, Pydantic grammar-constrained action protocol, KV-cache-aware context manager, AST-validated edit strategies, `tree-sitter` retrieval, index-neutral git checkpoints, interactive terminal UX, and a 15-task trace-backed eval suite.
- **Impact:** Harness engineering alone lifted local **7B `pass@1` from 26.7% → 73.3%** and **3B `pass@1` from 20.0% → 53.3%**, while sustaining an **85.8% KV-cache hit rate** and **0.208s mean TTFT** with **159 offline unit tests**.

---

## 2. High-Level System Architecture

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

---

## 3. High-Level Agent Loop Flowchart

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

---

## 4. Numbers to Memorize

| Metric | Result | Why It Matters |
|---|---|---|
| **7B Router + Hardening Sweep** (30 runs) | **26.7% → 73.3% `pass@1`** (`4/15 → 11/15`), **0.0%** fallback | Proves **+46.6 pp** gain comes purely from the harness, not a bigger model. |
| **3B Edit Format Ablation** (105 runs, OFAT) | `udiff` **0%** · `search_replace` **20.0%** · `whole_file` **53.3%** | `whole_file` beat `search_replace` by **+33.3 pp** using **25% fewer tokens/task**. |
| **3B Failure Taxonomy** (83 failures) | `bad_edit_format` **43.4%** + `loop` **30.1%** vs `wrong_logic` **7.2%** | Harness/format errors outnumber pure reasoning errors **10-to-1** on 3B. |
| **Constrained Decoding Ablation** (3B) | Fallback parses: **92.6% (off) → 1.2% (on)** | Grammar decoding eliminates malformed JSON at ~10% decode-speed cost. |
| **KV-Cache & Latency Telemetry** (7B) | **85.8% cached tokens**, **0** prefix invalidations, **0.208s** TTFT | Prefix-stable compaction + Turn-0 repo map keep warm prefill near-instant. |
| **Reliability & Testing** | **0** `context_exhausted` in 105 runs · **159** offline unit tests | Deterministic offline CI via `httpx.MockTransport` + stub backends. |

---

## 5. Core Concepts at a Glance

- **6GB VRAM Budget:** 7B Q4 weights (~4.7GB) + GQA fp16 KV cache (~57 KB/tok → ~0.9GB at 16k) fills the card. Context must be actively budgeted, not dumped.
- **Watermarked Epoch Compaction:** Stay strictly append-only until **90%** context, then batch-evict oldest turns down to **60%** + refresh repo map. One cold prefill instead of invalidating the KV cache every turn.
- **Grammar-Constrained Decoding:** Pydantic discriminated union (`Field(discriminator="action")`, no default) compiled to JSON Schema for vLLM (`guided_json`) and Ollama (`response_format`). Schema dynamically shrinks to `ReadOnlyAction` for `/ask`.
- **Pluggable Edit Strategies + AST Guards:** `search_replace` (unique match + whitespace-tolerant regex + closest-line hints), `whole_file` (full-read check + `ast.parse` + symbol-preservation guard + adaptive `max_tokens`), and `udiff` (`git apply --check`).
- **Turn-0 Repo Map + Append-Only Deltas:** 3-tier `tree-sitter` repo summary pinned at Turn 0; 1-line `[Repo delta]` appended at tail only after edits (0 tokens on read turns, 0 cache invalidations).
- **Index-Neutral Git Checkpoints:** Temporary `GIT_INDEX_FILE` + `git write-tree` snapshots tracked & untracked files invisibly without touching `.git/index` or `git stash`.
- **Loop Guards & Deferred Verify:** Thought-free action fingerprinting catches repeats (nudge + recovery temp `0.25`) and period-2/3 oscillations. Verification runs on `done` (not every edit) so multi-file edits don't fail mid-way.
- **Honest Threat Model + Containers:** `run_command` is *accident containment* (`shell=False`, `argv`, scrubbed env, deny-list, 30s timeout), not a sandbox. Whole-session OS isolation lives in the multi-stage Docker/Podman wrapper.

---

## 6. Top 5 Tradeoffs (1-Liners)

| Decision | `codeit` Choice | Why |
|---|---|---|
| **No Frameworks** | Plain Python + `httpx` + `pydantic` | Full control over KV-prefix stability, SSE TTFT telemetry, and per-strategy JSON schemas. |
| **One Action / Turn** | Single discriminated JSON object | 3B–7B models break on multi-action batches; single actions make tracing and rollback atomic. |
| **Edit Strategy** | Context-aware `whole_file` vs `search_replace` | `whole_file` dominates small files on 3B–7B; auto-falls back to `search_replace` above 25% context. |
| **Repo Map** | Pinned Turn-0 map + tail deltas (vs Aider per-turn) | Re-rendering the map at the front of the prompt every turn busts KV prefix caches on 6GB VRAM. |
| **Eval Suite** | 15 self-authored tasks + OFAT sweep (vs SWE-bench) | 3B–7B sits at the noise floor on SWE-bench; OFAT cuts 540 runs → 105 (~16 min) while isolating harness gains. |

---

## 7. Top 5 War Stories (Memory Triggers)

1. **`udiff` 0/15 Tax:** Line numbers & hunk headers killed 3B (`0/15`). Switching to `whole_file` jumped `20% → 53.3%` at **25% fewer tokens**.
2. **Silent `whole_file` Deletion:** Small models rewrote only 1 function and wiped the rest of the file → fixed with full-read interval tracking + `ast.parse` top-level symbol preservation + adaptive `max_tokens`.
3. **53.3% → 73.3% Jump on 7B:** Three trace-driven fixes in one pass: upgrade `pytest -q` to `-vv` (diffs were hidden!), distinguish `def` → `lambda` rewrites, and add `[References]` call sites to `tree-sitter` search.
4. **Ollama's 32k Context Trap:** `/api/show` reports theoretical 32k training max even when runtime allocates `4096` → fixed via `/api/ps` probing + zero-token `/api/generate` cold-start preload.
5. **Stale `.pyc` 1-Second Race:** Fast 1-char bug fixes (`a * b` → `a + b`) within the same second kept identical file size + mtime, making `pytest` run stale bytecode → fixed with `PYTHONDONTWRITEBYTECODE=1`.

---
---

# Part 2: In-Depth Guide (One-Time Deep Read)

Use this section to deeply understand *how* and *why* each subsystem works so you can handle follow-up whiteboard and deep-dive questions effortlessly.

## 1. Key Sub-Flows

### 1.1 Two-Stage Read-Only `/ask` Pipeline (KV-Cache Reuse)
Separates constrained tool gathering (Stage 1) from unconstrained streamed Markdown synthesis (Stage 2) on the **exact same KV-cached prefix** — avoiding ugly JSON-escaped answers without re-prefilling the conversation.

```mermaid
sequenceDiagram
    actor User
    participant Loop as Harness Loop
    participant LLM as Ollama / vLLM (KV Cache)
    participant Tools as Read / tree-sitter

    User->>Loop: "/ask How does compaction work?"
    loop Stage 1: Constrained Gathering (ReadOnlyAction, temp=0.0)
        Loop->>LLM: Messages + JSON Schema (no edit/run tools)
        LLM-->>Loop: {"action": "search" / "read_file"}
        Loop->>Tools: Execute read-only tool
        Tools-->>Loop: Append output (prefix stays immutable)
    end
    LLM-->>Loop: {"action": "done"}
    Note over Loop,LLM: Stage 2: Append answer prompt to SAME KV-cached prefix
    Loop->>LLM: schema=None, temp=0.2, stream=True
    LLM-->>User: Live-streamed Markdown answer
```

### 1.2 Watermarked Epoch Compaction State Machine
Instead of mutating a rolling summary at the front of the prompt every turn (which destroys KV-cache prefix hits), compaction triggers in batches only when crossing the 90% watermark.

```mermaid
stateDiagram-v2
    [*] --> AppendOnly: Pin Turn 0 (System + Task + Repo Map)
    AppendOnly --> AppendOnly: tokens <= 90% (KV Cache HIT every turn)
    AppendOnly --> CompactBatch: tokens > 90% and turns > 1
    CompactBatch --> AppendOnly: Evict to 60% & refresh Turn-0 Repo Map (1 cold prefill)
    AppendOnly --> Exhausted: 1 turn > 100% max_context
    CompactBatch --> Exhausted: Still > 100% after compaction
    Exhausted --> [*]: Trace context_exhausted & Rollback
```

---

## 2. AI & LLM Systems Deep Dive

### 2.1 GPU Memory & KV-Cache Math (6GB VRAM Constraint)
- **VRAM Equation:** $\text{VRAM} \approx \text{Weights} + \text{KV Cache} + \text{Activations / CUDA Overhead}$.
- **Quantized Model Footprints:**
  - `Qwen2.5-Coder-7B` (`Q4_K_M`, ~4.5 bpp): **~4.7 GB** weights.
  - `Qwen2.5-Coder-3B` (`AWQ`, 4-bit): **~2.2 GB** weights.
- **Per-Token KV Cache (GQA, fp16):**
  $$\text{Bytes/token} = 2 \text{ (K,V)} \times L_{\text{layers}} \times H_{\text{kv}} \times D_{\text{head}} \times 2\text{ B}$$
  - **7B** (`28` layers, `4` KV heads, `128` head dim): **~57 KB/tok** → 16k context ≈ **0.93 GB**. Combined with 4.7 GB weights + runtime, 16k fp16 fills all 6GB and risks CPU layer spilling.
  - **3B:** **~36 KB/tok** → easily supports 32k+ context on vLLM.
- **How `codeit` stays under budget:** Safe default `max_context_tokens = 3,500` (fits inside Ollama's default `4096` `num_ctx` with ~500 tokens for completion), hard observation caps (`8KB` read, `4KB` context), and server-side `OLLAMA_KV_CACHE_TYPE=q8_0` + `OLLAMA_FLASH_ATTENTION=1` (halves KV VRAM).

### 2.2 Prefill vs. Decode, SSE Streaming & Prefix Caching (`llm/base.py`, `llm/stream.py`)
- **Prefill (TTFT):** Processes all prompt tokens in parallel (**compute-bound**). Prefix caching skips recomputing K/V tensors for the shared leading tokens across turns.
- **Decode (`decode_tok_s`):** Generates output tokens sequentially (**memory-bandwidth-bound**).
- **Why stream SSE even in headless evals:**
  - Blocking HTTP (`stream=False`) only gives overall `completion_tokens / wall_time_s`, hiding whether time went to prefill or decode.
  - Streaming (`stream=True`, `stream_options: {"include_usage": true}`) records `ttft_s` at the first content delta, separates pure decode throughput via $\frac{\max(1, \text{completion\_tokens} - 1)}{\text{wall\_time\_s} - \text{ttft\_s}}$, and logs `usage.prompt_tokens_details.cached_tokens`.

### 2.3 Context Management & Online EMA Token Calibration (`harness/context.py`)
- **Watermarked Epoch Compaction (`90% → 60%`):** Keeps messages strictly append-only until `high_water` (90%), then pops oldest turns in one batch down to `low_water` (60%), replacing them with 1-line turn summaries and refreshing the Turn-0 repo map (since the prefix is already invalidated once). Records `prefix_invalidated: bool` per step.
- **Zero-Dependency Token Calibration:** Starts at `3.5 chars/token` + `4` framing tokens/message, then nudges `chars_per_token` after every LLM call via an EMA clamped to `[2.0, 6.0]`:
  $$\text{cpt} \leftarrow 0.5 \cdot \text{cpt} + 0.5 \cdot \text{clamp}\!\left(\frac{\text{sent\_chars}}{\text{server\_prompt\_tokens}}, 2.0, 6.0\right)$$
  Avoids bundling heavy model-specific tokenizers (`tiktoken` / `transformers`).
- **40/60 Head/Tail Truncation (`truncate_head_tail`):** Keeps 40% head + 60% tail on long tool outputs because `pytest` prints its critical `FAILED` summary and `AssertionError` at the **bottom**.

### 2.4 Grammar-Constrained Decoding & Discriminated Schemas (`actions/schema.py`, `actions/parse.py`)
- **Mechanism:** Serving engines compile JSON Schema into a finite-state machine (**xgrammar** in vLLM, **GBNF** in llama.cpp/Ollama) and mask illegal token logits to $-\infty$ at each decode step.
- **Four Subtle Pydantic Details:**
  1. **Discriminated union (`Field(discriminator="action")`):** Lets the grammar collapse immediately to one branch after `"action": "edit_file"` instead of carrying an ambiguous untagged `anyOf`.
  2. **No default on `action`:** In Pydantic v2, defaults omit a field from JSON Schema `required`, letting constrained decoders skip the discriminator tag.
  3. **In-schema `thought`:** Putting `thought: str | None` *inside* the JSON preserves Chain-of-Thought scratchpad space without fighting JSON-only grammar constraints.
  4. **Dynamic schema shrinking:** Parameterizes the schema by `edit_strategy` (only exposing fields for the active format) and `read_only=True` (`ReadOnlyAction` strips `edit_file` and `run_command` at the **grammar level**, not just the prompt).
- **Thin Backend Seam:** Both `OllamaBackend` and `VllmBackend` inherit from `OpenAICompatBackend` (`/v1/chat/completions`) and override only `_apply_schema()` (`response_format: json_schema` vs `guided_json`).
- **Measured Fallback Parser:** Attempts strict Pydantic validation first, then extracts markdown fences / outermost `{...}` spans, logging `parse_path` (`constrained` | `unconstrained` | `fallback` | `failed`) so ablations can quantify grammar impact.

### 2.5 Cold-Start Context Probing (`llm/ollama.py`, `llm/vllm.py`, `harness/budget.py`)
- **The Ollama Trap:** `POST /api/show` exposes `model_info["*.context_length"]` (the theoretical training max, e.g. `32768`), even though Ollama defaults to allocating only `OLLAMA_CONTEXT_LENGTH=4096` at runtime!
- **3-Tier Runtime Probe:**
  1. Query `GET /api/ps` for live loaded `context_length`.
  2. Check `POST /api/show` `parameters` for an explicit Modelfile `num_ctx`.
  3. On cold start (`allow_warmup=True`), send Ollama's official zero-token preload (`POST /api/generate` with `prompt: ""`) and re-read `/api/ps`. Costs zero net wall time (the load would have happened on Step 0 TTFT anyway) and gives Turn 0 the exact runtime context minus completion headroom.
- **vLLM:** Reads `max_model_len` directly from `GET /v1/models`.

### 2.6 Upfront Task Routing & Adaptive Output Sizing (`harness/router.py`, `harness/budget.py`)
- **Why route once before Turn 0:** Changing the system prompt mid-loop invalidates the KV cache. Routing upfront locks in the specialist prompt (`route_bug_fix_v1`, `route_type_hints_v1`, `route_refactor_v1`, `ask_v1`, etc.), `edit_strategy`, `retrieval`, `max_tokens`, and optional `min_steps` (e.g., `10` for multi-file `refactor`).
- **Heuristic vs. LLM Router:**
  - `heuristic` (default, 0ms): weighted regexes + an **edit-verb veto (`_EDIT_INTENT_VETO_RE`)** so polite edit prompts (*"Can you fix...?"*) never auto-route to read-only `ask`, plus ambiguity tie-breaking to `general`.
  - `llm`: single constrained-JSON call (`max_tokens=128`) on the same model, gating `ask` at higher confidence (`>= 0.70` vs `0.55`).
- **Context-Aware Edit Strategy Selection:** Picks `whole_file` only if the target file fits within **`25%` of `max_context_tokens`** AND `1.4x file_tokens + 192 <= max_tokens_cap`; otherwise falls back to `search_replace`.
- **Adaptive `max_tokens`:** Under `whole_file`, dynamically scales `turn_max_tokens = clamp(1.6 * last_read_tokens + 192, base, 1536)` to prevent mid-JSON truncation on larger files while keeping `search_replace`/`udiff` compact.

---

## 3. Software Engineering & Systems Deep Dive

### 3.1 Pluggable Edit Strategies & Pre-Apply Validation (`tools/edits/*`)
All edit formats implement the `EditStrategy` Protocol:
- **`search_replace`:**
  - Requires unique match (`count == 1`).
  - **Whitespace-tolerant fallback:** Tokenizes `old_string` so adjacent word tokens require `[ \t]+` (`return a` never matches `returna`) while punctuation allows `[ \t]*` (`a = 1` matches `a=1`), preserving original indentation via `_adjust_replacement_indent()`.
  - **Self-correction hints:** On 0 matches, `difflib.SequenceMatcher` returns the 3 closest lines + line numbers.
- **`whole_file`:**
  - Strips copied `1: `, `2: ` line-number gutters from `read_file` only when every line matches strictly sequential numbering from 1.
  - **Full-read guard (`loop.py`):** Tracks `(start, end)` intervals of successful `read_file` calls; rejects `whole_file` overwrites on existing files unless lines `1..EOF` were read.
  - **Symbol preservation (`validate.py`):** Compares `ast.parse` top-level `def`/`async def`/`class` sets before and after; specifically distinguishes `def foo` → `foo = lambda` rewrites from accidental deletions (bypassed when prompt asks to rename/remove/refactor).
- **`udiff`:** Validates all paths stay inside workspace, runs `git apply --check -`, applies, and runs post-apply `ast.parse` on all modified `.py` files.
- **Why `ast.parse` + Per-File Byte Snapshots:** `ast.parse` matches the exact CPython 3.12 runtime grammar (plus helpful hints for JSON `\n` escaping errors or unquoted line-1 docstrings). Per-file byte snapshots (`snapshot_files` / `restore_snapshot`) roll back only the failed edit without wiping valid edits from earlier turns.

### 3.2 Zero-Turn Repo Map & Hybrid `tree-sitter` Search (`tools/repo_map.py`, `tools/retrieval.py`)
- **3-Tier Repo Map Degradation** (capped at `min(2100 chars, 15% ctx)`):
  - **Tier 1:** Directory-grouped files + line counts + top-level `tree-sitter` functions/classes (max 8/file).
  - **Tier 2:** Keyword-ranked file paths matched against instruction terms + line counts.
  - **Tier 3 (>40 files):** Root files + top-level directory file counts.
- **Append-Only Structural Deltas:** After `edit_file`/`run_command`, diffs snapshots and appends a 1-line `[Repo delta: +new.py | ~mod.py (+foo, -bar)]` only if files or top-level symbols changed.
- **Hybrid Symbol + Reference Search:** Ranks AST definitions (`exact=3 > substring=2 > sig/doc=1`) and appends up to 15 word-boundary **`[References]`** (imports & call sites) so multi-file refactors find definitions and callers in one turn. Falls back to `grep` when no Python symbol matches.

### 3.3 Index-Neutral Git Checkpoints & Atomic Persistence (`tools/workspace.py`, `harness/session.py`, `harness/commit.py`)
- **Checkpoints without `git stash`:** `create_checkpoint()` uses a temporary `GIT_INDEX_FILE` + `git add -A` + `git write-tree` to record an immutable tree SHA (tracked + untracked files) without touching `.git/index` or user stashes. `restore_checkpoint()` deletes only newly added files (preserving `.gitignored` files and in-repo trace dirs) and runs `git read-tree` + `git checkout-index -a -f` via a temporary index.
- **Session-Scoped Commits:** `git add -A -- <session_paths>` + `git commit --only -- <session_paths>` prevents stray user files from leaking into agent commits.
- **Active-Model Commit Drafting:** Drafts commit messages using the **currently loaded model** (`commit_msg_v1.txt`, `max_tokens=160`) to avoid a 6GB VRAM model-swap penalty, logging a `CommitEvent` to the trace.
- **Atomic XDG Session Store:** Persists sessions outside target repos (`$XDG_STATE_HOME/codeit/sessions/`) using `.json.tmp` + `Path.replace()` (atomic POSIX rename) and strict basename validation.

### 3.4 Loop Guards, Recovery & Deferred Verification (`harness/guards.py`, `harness/verify.py`)
- **Thought-Free Fingerprinting:** Canonicalizes `(action, args_json)` by stripping `thought`, dropping `None`s, and normalizing paths (`./a.py` → `a.py`), while preserving code whitespace verbatim.
- **Graduated Response:**
  - Identical action repeated `2x`: emit `[Loop guard]` nudge + switch next turn to **recovery sampling** (`temperature=0.25, frequency_penalty=0.25`) to break greedy decoding loops.
  - Identical action `3x`, period-2/3 oscillation (`2x`), `3x` consecutive edit failures, or `3x` consecutive parse errors (with malformed text truncated to 160 chars): **halt & rollback**.
- **Deferred Verification (`verify_on="done"`):** Avoids premature failures between multi-file edits, gates `done` on passing verification, upgrades `pytest -q` to `-vv --tb=short --no-header` for full assertion diffs, and runs an **auto-verify safety net** if the final edit lands on `max_steps`.

### 3.5 Honest Threat Model & Containerization (`tools/run.py`, `Dockerfile`, `scripts/codeit-docker`)
- **Accident Containment (not a sandbox):** `shell=False`, `argv` list, pinned `cwd`, 30s timeout, `8KB` output cap, allowlisted env scrubbing (strips API keys/creds), `PYTHONDONTWRITEBYTECODE=1`, denied destructive/network/shell binaries (`rm`, `sudo`, `curl`, `bash`, ...) and denied git subcommands (`push`, `reset`, `clean`, `rebase`, ...). Does *not* stop malicious code executed inside allowed `python`/`pytest`.
- **Container Wrapper (`Dockerfile` + `scripts/codeit-docker`):**
  - Multi-stage `uv:0.12` → `python:3.12-slim` build (lean runtime, non-root UID `1000`, `ca-certificates` for HTTPS Colab Cloudflare tunnels).
  - Auto-detects Docker vs Podman (`--user $(id -u):$(id -g)` vs `--userns=keep-id`) so host files are never owned by `root`.
  - Uses `--security-opt label=disable` on SELinux-enforcing hosts instead of `:z` (avoids relabeling host files and works on FUSE/shared mounts).
  - Mounts `$PWD` at `/workspace/<repo-name>` so multi-repo sessions stay isolated in the shared `/state` volume.

### 3.6 Observability, Decoupled UI & Deterministic Eval (`trace.py`, `ui/events.py`, `eval/*`)
- **Self-Contained JSONL Traces:** Exclusive create (`mode="x"`), flushed per step, crash-tolerant reader (drops truncated last line only), discriminated union (`Header | Step | End | EvalOutcome | CommitEvent`). `--report-from <dir>` regenerates every Markdown table offline with zero drift.
- **Decoupled `EventSink` Protocol:** `harness/` and `eval/` emit frozen dataclasses (`RunStarted`, `StepCompleted`, `TokenDelta`, etc.) with zero `rich` imports — keeping traces ANSI-free and tests silent.
- **OFAT Ablation & 8-Class Taxonomy:** One-Factor-At-A-Time reduces a 36-config Cartesian grid (`540` runs) to 7 configs (`105` runs, ~16 min) with `--resume` support for sequential single-GPU model sweeps. `classify_trace()` deterministically assigns one category by strict precedence: `context_exhausted` → `loop` → `runtime_error` → `gave_up_early` → `bad_edit_format` → `wrong_file` → `hallucinated_api` → `wrong_logic`.

---

## 4. Design Decisions Matrix (`codeit` vs. Aider & OpenHands)

| Dimension | Aider / OpenHands | `codeit` | Why `codeit` Diverges |
|---|---|---|---|
| **Edit Formats** | Aider picks one preset per frontier model | All 3 (`search_replace`, `udiff`, `whole_file`) behind `EditStrategy` + context-aware auto-select | On 3B–7B, edit reliability is empirical (`whole_file` 53.3% vs `udiff` 0% on 3B); keeping all 3 makes it an ablation axis. |
| **Repo Map** | Aider runs PageRank on `tree-sitter` graph & injects every turn | Turn-0 pinned 3-tier `[Repo]` + 1-line tail `[Repo delta]` | Per-turn front injection busts KV prefix caches on 6GB VRAM; pin + tail deltas sustain **85.8% cache hits**. |
| **Execution Safety** | OpenHands runs tools inside Docker containers | Honest accident containment in `run_command` + optional session-level Docker/Podman | Per-command container startup overhead is disproportionate for trusted local repos; session containerization gives OS isolation when needed. |
| **Observability** | OpenHands typed multi-process event stream | Flat per-run JSONL (`traces/*.jsonl`) + `EvalOutcome` | Single self-contained file makes `jq` debugging, crash recovery, and offline table regeneration trivial with zero DB. |
| **Action Grammar** | Free-form tool calls / markdown blocks | Single Pydantic discriminated JSON via constrained decoding + measured fallback | Small models break on multi-action batches; grammar cuts 3B fallback parses from **92.6% → 1.2%**. |

---

## 5. Engineering Challenges & STAR War Stories

1. **The `udiff` Precision Tax (20% → 53.3% on 3B)**
   - **Problem:** Expected `udiff` or `search_replace` to win on tokens; instead 3B scored `0/15` on `udiff` and `20%` on `search_replace`.
   - **Action:** Ran a 105-run OFAT sweep + deterministic failure taxonomy (`eval/taxonomy.py`).
   - **Outcome:** Found `bad_edit_format` (43.4%) + `loop` (30.1%) were **73.5%** of failures vs `7.2%` `wrong_logic`. `whole_file` jumped `pass@1` to **53.3%** with **25% fewer total tokens/task** (`4,471` vs `5,924`) by eliminating retry loops.

2. **Hardening `whole_file` Against Silent Deletion & Truncation**
   - **Problem:** Under `whole_file`, small models occasionally truncated mid-JSON at `max_tokens=512`, echoed `1: ` line gutters, or overwrote a file with only the modified function (wiping untouched code).
   - **Action:** Added adaptive `max_tokens` (`1.6x last_read_tokens + 192`), 1..EOF full-read interval tracking, sequential gutter stripping, and `ast.parse` top-level symbol-preservation validation.
   - **Outcome:** Eliminated silent file corruption; `type_hints` & `helper_extract` jumped from `0%` (3B) to `67%` & `100%` (routed 7B).

3. **Trace-Driven Bottleneck Pass (+20 pp on Routed 7B: 53.3% → 73.3%)**
   - **Problem:** Routed 7B plateaued at `53.3%` (`8/15`).
   - **Action:** Audited failing JSONL traces and fixed three exact bottlenecks: (1) upgraded `pytest -q` → `-vv --tb=short --no-header` so diffs like `typing.List[str] != list[str]` weren't hidden behind `... use -vv to show`; (2) distinguished `def` → `lambda` rewrites in symbol-preservation errors; (3) added `[References]` call sites to `tree-sitter` search + `min_steps=10` for `refactor`.
   - **Outcome:** Routed 7B jumped to **73.3% (11/15)** vs **26.7% (4/15)** direct, with **0.0% fallback** parses.

4. **Ollama's 32k `model_info` Trap on Cold Starts**
   - **Problem:** Querying `/api/show` `model_info.context_length` returned `32768` even when Ollama allocated `4096` at runtime, risking silent prompt truncation or CPU offloading.
   - **Action:** Built a 3-tier runtime probe (`/api/ps` → Modelfile `num_ctx` → zero-token `/api/generate` cold-start preload then re-read `/api/ps`).
   - **Outcome:** Accurate Turn-0 context limits across local 6GB Ollama, Colab 16k Ollama, and vLLM `/v1/models` with zero net startup penalty.

5. **Stale `.pyc` Bytecode Race Condition**
   - **Problem:** Rapid 1-character bug fixes (`a * b` → `a + b`) re-tested within the same filesystem timestamp second kept identical file size + mtime, causing Python to execute stale `.pyc` bytecode and fail `pytest` on a valid fix.
   - **Action:** Set `PYTHONDONTWRITEBYTECODE=1` in `_scrub_env()` (`tools/run.py`) and `Dockerfile`.
   - **Outcome:** 100% deterministic test re-imports and zero `__pycache__` noise in `git status`.

6. **Sustaining KV-Cache Hits Across Multi-Turn Edits**
   - **Problem:** Updating a rolling summary or repo map at the front of the prompt every turn busted KV-cache prefix hits on 6GB VRAM.
   - **Action:** Pinned Turn-0 `[Repo]` + `[Session History]`, appended 1-line `[Repo delta]` at the tail only on mutating steps, and implemented watermarked epoch compaction (`90% → 60%`).
   - **Outcome:** **85.8% cached prompt tokens**, **0 prefix invalidations**, and **0.208s mean TTFT** across all 30 runs.

---

## 6. Likely Interview Questions & Crisp Model Answers

**Q1. Why build from scratch instead of using LangChain / LangGraph?**
> Frameworks obscure the exact systems levers needed on a 6GB local GPU: append-only KV-prefix stability, split TTFT/decode SSE telemetry, per-strategy JSON Schema generation, online EMA token calibration, and exact per-step trace schemas. Building on `httpx` + `pydantic` kept the LLM client to ~280 lines with zero hidden prompt mutations.

**Q2. Why did `whole_file` use 25% FEWER tokens than `search_replace` on 3B?**
> Per single turn, `whole_file` outputs more tokens. Per *task*, `search_replace` on 3B repeatedly failed exact matches and looped (`5,924` tok/task, `20%` pass@1), whereas `whole_file` landed edits cleanly on the first try (`4,471` tok/task, `53.3%` pass@1). For large files (>25% of context), `router.py` automatically switches back to `search_replace`.

**Q3. How do you test an LLM agent harness reliably in CI without a GPU?**
> Dependency injection via Protocols: `OpenAICompatBackend` takes an injected `httpx.Client` (tested with `httpx.MockTransport` for SSE chunks, TTFT math, errors, and `/api/ps` preloads), `run_model_loop` takes any `Backend` Protocol, `BudgetTracker` takes an injectable monotonic `clock`, and `@pytest.mark.live` is excluded by default. All **159** unit tests run offline in `<1s`.

**Q4. How does your rollback avoid clobbering `git stash` or Turn-1 edits in interactive mode?**
> Before each turn, `Workspace.create_checkpoint()` runs `git add -A` + `git write-tree` using a temporary `GIT_INDEX_FILE`. That captures an immutable tree SHA of tracked and untracked files without touching `.git/index` or `git stash`. If Turn 2 fails or is `Ctrl-C`'d, `restore_checkpoint()` reverts strictly back to Turn 1's state.

**Q5. Why didn't you use vector embeddings / RAG for code retrieval?**
> For bounded code editing, exact AST symbol definitions + word-boundary `[References]` via `tree-sitter` beat semantic embeddings on precision (avoiding similarly named false matches), consume **0 VRAM** (no embedding model competing for 6GB VRAM), and require zero vector index maintenance after edits.

**Q6. What are the honest limitations of your security model and benchmark?**
> Two explicit ones: (1) `run_command` is accident containment, not an adversarial sandbox (allowed `python`/`pytest` can still execute untrusted code — use the Docker/Podman wrapper or microVMs for untrusted repos). (2) The 15-task benchmark is self-authored to isolate harness ablations cleanly on 3B–7B models, so pass rates are not directly comparable to SWE-bench leaderboards; and comparing 3B-AWQ/vLLM vs 7B-Q4/Ollama confounds model size, quantization, and serving engine.

**Q7. How would you scale `codeit` to 100 concurrent developers on a GPU cluster?**
> Put a **Go scheduling proxy** in front of a vLLM worker pool: (1) **prefix-cache-aware consistent-hash routing** by `session_id`/repo prefix hash so turns hit warm paged KV caches (>85% hit rate); (2) **VRAM admission control** polling vLLM KV-cache pressure with per-task priority queues to prevent preemption thrashing; and (3) decoupled stateless inference + ephemeral sandboxed tool containers (gVisor/Firecracker) streaming `UIEvent`s over gRPC/SSE.

---

## 7. Live Code-Walkthrough Map

| Concept | File & Key Symbol |
|---|---|
| Multi-turn loop, full-read guard, `/ask` 2-stage, rollback | `src/codeit/harness/loop.py` (`run_model_loop`, `_synthesize_ask_answer`) |
| Watermarked compaction, EMA calibration, head/tail truncation | `src/codeit/harness/context.py` (`ContextManager`, `truncate_head_tail`) |
| Discriminated-union schema & fallback parse tracking | `src/codeit/actions/schema.py`, `src/codeit/actions/parse.py` |
| SSE streaming, TTFT & decode tok/s | `src/codeit/llm/stream.py`, `src/codeit/llm/base.py` |
| Cold-start Ollama `/api/ps` preload & context probing | `src/codeit/llm/ollama.py`, `src/codeit/harness/budget.py` |
| Turn-0 router, edit-verb veto & context-aware strategy pick | `src/codeit/harness/router.py` (`resolve_route`, `select_edit_strategy_for_context`) |
| Thought-free fingerprinting & loop/oscillation detection | `src/codeit/harness/guards.py` (`action_fingerprint`, `LoopGuard`) |
| Resilient edits, `ast.parse` & symbol preservation | `src/codeit/tools/edits/search_replace.py`, `whole_file.py`, `validate.py` |
| 3-tier repo map, tail deltas & hybrid `tree-sitter` search | `src/codeit/tools/repo_map.py`, `src/codeit/tools/retrieval.py` |
| `GIT_INDEX_FILE` checkpoints & session-scoped commits | `src/codeit/tools/workspace.py` (`create_checkpoint`, `stage_and_commit`) |
| Accident containment & `.pyc` fix | `src/codeit/tools/run.py` (`_scrub_env`, `run_command`) |
| JSONL traces, OFAT sweeps & 8-class failure taxonomy | `src/codeit/harness/trace.py`, `src/codeit/eval/sweep.py`, `taxonomy.py` |
| Multi-stage Docker/Podman/SELinux packaging | `Dockerfile`, `scripts/codeit-docker` |
