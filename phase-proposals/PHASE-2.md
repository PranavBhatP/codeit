# PHASE-2 — File Tools, Edit Application & Minimal Eval

## Goal

**Actions that do real work, safely — and a way to score them.**

Turn Phase 1's five validated actions (`read_file`, `search`, `edit_file`, `run_command`, `done`)
into real, bounded tool execution inside a git-tracked working copy, with clean rollback on failed
edits and a 3-task eval baseline for Phase 3 to beat.

**Exit criteria (from `README.md`):**
1. The agent applies an edit to a real repo with `git diff` showing exactly the intended change.
2. A failed edit leaves the working tree clean.
3. `codeit eval` scores 3 benchmark tasks.

---

## Module & File Layout

- **`src/codeit/tools/`**
  - `workspace.py` — repo root validation, path containment (rejects `..`, escaping symlinks, and
    `.git/` internals), and git helpers (`is_git_repo`, `is_clean`, `head_sha`, `diff`, `revert`).
  - `read.py` — `read_file` with 1-indexed line windowing (explicitly validating `start >= 1`,
    `end >= start`, empty files, and out-of-bounds ranges so Python slicing never silently wraps
    or returns blank output) and an 8 KB hard character cap.
  - `search.py` — pure-Python grep walk (regex with literal fallback) skipping `.git`, `.venv`,
    `__pycache__`, etc., capped at 50 matches and 8 KB.
  - `run.py` — `run_command` with accident-containment guards: `shell=False`, `argv` list, pinned
    `cwd`, 30s timeout, 8 KB combined stdout/stderr cap, scrubbed `env` (preserving `.venv/bin` on
    `PATH`), and a deny-list of destructive binaries, shells, network tools, and mutating `git`
    subcommands.
  - `dispatch.py` — routes any validated `Action` to its tool and returns `ToolResult(ok, output)`
    as data (never raising on tool errors).
- **`src/codeit/tools/edits/`** (Strategy pattern via `EditStrategy` `Protocol`)
  - `base.py` — `EditStrategy` protocol (`name`, `action_model`, `prompt_spec`, `apply()`).
  - `search_replace.py` — exact-match `old_string` → `new_string` (**default**). Rejects empty,
    missing, or ambiguous (>1) matches without touching disk.
  - `udiff.py` — unified diff applied via `git apply --check` then `git apply`. Validates diff
    headers stay within the workspace before applying.
  - `whole_file.py` — full file rewrite (`path`, `content`). Rejects empty `content`; can also
    create new files.
- **`src/codeit/actions/schema.py` & `parse.py`**
  - Parameterized by `edit_strategy: Literal["search_replace", "udiff", "whole_file"]` so
    `action_json_schema()` and `parse_action()` expose only the `edit_file` fields for the active
    strategy.
- **`src/codeit/prompts/system_v2.txt` & `prompts/__init__.py`**
  - Versioned Phase 2 system prompt with `{edit_file_spec}` rendered from the active strategy.
- **`src/codeit/harness/loop.py`**
  - Multi-turn execution loop when `repo_dir` is provided (bounded by `max_steps=8`), enforcing a
    clean git tree at start and logging every step to JSONL. Keeps Phase 1's single-turn emit-only
    path when `repo_dir=None`.
- **`src/codeit/eval/`**
  - `tasks/` — 3 self-contained Python fixtures with intentional bugs and failing `pytest` suites:
    - `fix_empty_input` (`stats.py`: `ZeroDivisionError` on `average([])`)
    - `fix_off_by_one` (`paginate.py`: `start = page * page_size` instead of `(page - 1) * page_size`)
    - `fix_parser_bug` (`kv.py`: `line.split("=")` instead of `line.split("=", 1)`)
  - `runner.py` — copies each fixture into a temporary directory, initializes a fresh git repo,
    runs `run_model_loop()`, and scores against `verify_argv` (`["pytest", "-q"]`).
  - `report.py` — reads the JSONL trace files on disk and formats the summary table.
- **`src/codeit/cli.py`**
  - Adds `--repo`, `--edit-strategy`, and `--max-steps` to `codeit edit`.
  - Adds `codeit eval` (`--backend`, `--model`, `--edit-strategy`, `--trace-dir`, `--max-steps`,
    `--tasks-dir`).

---

## Key Design Decisions & Tradeoffs

1. **Strategy-specific `EditFile` schema over one union-of-optionals model.**
   Under constrained decoding, a 3B model should only see the fields valid for the active strategy
   (`old_string`/`new_string`, `diff`, or `content`). Parameterizing `action_json_schema()` keeps
   the grammar tight and prevents cross-strategy field confusion.
2. **Three edit strategies (`search_replace`, `udiff`, `whole_file`) as an ablation axis.**
   They span the precision vs. output-token spectrum: `whole_file` (lowest precision, highest
   tokens), `search_replace` (content-addressed default), and `udiff` (strict line/hunk addressing
   via `git apply`). Additional formats (e.g. line-range or AST/symbol edits) can plug into
   `EditStrategy` later without changing the loop.
3. **Clean working tree required before `codeit edit` starts.**
   Prevents rollback (`git checkout -- .` / `git clean -fd`) from destroying uncommitted user
   work, keeps `git diff` cleanly attributable to the agent, and makes runs reproducible from a
   known `head_sha`.
4. **Eval fixtures stored as plain tracked files, initialized as fresh git repos in temp dirs.**
   Avoids nested `.git/` / submodule issues in the outer repository and guarantees `eval/tasks/`
   fixtures are never mutated in place.
5. **`run_command` is accident containment, not a security sandbox.**
   Blocks destructive binaries, shells, and mutating git subcommands, strips secrets from `env`,
   and caps runtime and output. It explicitly does *not* stop arbitrary code executed inside an
   allowed interpreter (e.g. `python -c ...`).
6. **Scope boundary with Phase 3.**
   Phase 2 appends capped tool observations directly to `messages` until `done` or `max_steps`.
   Automatic post-edit test/lint verification, token-budget eviction/summarization, and
   `tree-sitter` symbol retrieval stay in Phase 3.

---

## Verification & Baseline Results

- **Unit tests & lint:** `pytest` (50 passed, 10 `@pytest.mark.live` deselected), `ruff check .`
  clean. Covers path containment, output caps, `run_command` guards, all 3 edit strategies
  (valid diffs + clean tree on failure), dirty-tree refusal, `max_steps` exhaustion, and the eval
  runner/report.
- **Live baseline (`codeit eval --backend ollama`, `qwen2.5-coder:3b`, `search_replace`):**
  - `fix_off_by_one`: **PASS** (4 steps: `read_file` → `edit_file` → `run_command(["pytest", "-q"])` → `done`)
  - `fix_empty_input`: **FAIL** (2 steps: `read_file` → premature `done` without editing)
  - `fix_parser_bug`: **FAIL** (3 steps: `read_file` → wrong `edit_file` → `done` without running `pytest`)
  - **Score: `1/3 (33.3%)`** with `9/9` steps on `parse_path: "constrained"`. Both failures exited
    early without running tests — directly motivating Phase 3's verification & retry loop.
