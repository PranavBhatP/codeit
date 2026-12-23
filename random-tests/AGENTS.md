# AGENTS.md — writing ad-hoc tests in `random-tests/`

Guidance for AI coding agents creating manual test scenarios under `random-tests/`.

---

## Purpose

`random-tests/` holds standalone, disposable git repositories (`test-1/`, `test-2/`, …) used to
manually test `codeit edit` against live local LLMs (Ollama / vLLM) in realistic, unseen
scenarios.

- It is **not** the automated benchmark suite (`src/codeit/eval/tasks/`).
- It is **not** the harness unit test suite (`tests/`).
- **Never** run `ruff check .` or `pytest` blindly expecting `random-tests/` to pass — fixtures
  here intentionally contain bugs (and occasionally syntax errors like `test-1`).

---

## Rules for Creating a New `test-<N>`

1. **Sequential directory naming:** Check existing folders (`ls random-tests/`) and create the
   next `test-<N>/` directory.
2. **Standalone clean git repository (mandatory):** `codeit edit` refuses dirty trees and
   depends on git for diffs and rollback. Always initialize and commit inside the test folder:
   ```bash
   git -C random-tests/test-<N> init -q
   git -C random-tests/test-<N> add -A
   git -C random-tests/test-<N> -c user.name=codeit-test -c user.email=test@codeit.local commit -q -m "initial fixture"
   git -C random-tests/test-<N> status --short   # must print nothing
   ```
   Never run outer-repo git commands from inside a `test-<N>/` directory.
3. **No `pytest` files by default:** Omit `test_*.py` unless the user explicitly asks for unit
   tests. A major goal of `random-tests/` is observing how `codeit` behaves on repos without a
   pre-written test oracle.
4. **Stdlib-only Python 3.12:** Do not require third-party packages inside `test-<N>/` so
   verification commands like `python -c ...` always work out of the box.
5. **Respect the 6GB VRAM budget:** Keep normal fixtures compact (1–5 files, ~15–120 lines per
   file) unless you are *intentionally* testing `search_replace` auto-selection on large files
   (>25% of `max_context_tokens`).
6. **Make each test unique:** Pick a task shape not already covered below (update the catalog
   table when adding a new test).
7. **Always hand back ready-to-run commands:** Give the user the exact `.venv/bin/codeit edit`
   command to run against `random-tests/test-<N>` and `git -C random-tests/test-<N> diff` to
   inspect the result.

---

## Existing Test Catalog

| Folder | Shape | Files | What it tests |
|---|---|---|---|
| `test-1` | Single-file `SyntaxError` | `main.py` | Pre-apply `ast.parse` guard & simple syntax fix |
| `test-2` | Multi-bug class fix | `inventory.py`, `summary.py` | State accumulation + `ValueError` guard on docstring-heavy class |
| `test-3` | Flat multi-file rename | `metrics.py`, `dashboard.py`, `alerts.py` | Cross-file symbol rename across 3 top-level modules |
| `test-4` | Nested package refactor | `app/{core,billing,reports}/*.py` | `search` caller discovery across nested dirs + rename + `KeyError` fix |
| `test-5` | New file creation | *(initially empty)* | `create_file` routing + creating Python modules from scratch |
| `test-6` | Log parser + real data file | `logparse/{parser,report}.py`, `sample.log` | Non-Python data file in repo, string parsing (`"42ms"`), malformed/blank lines, empty-input safety |
| `test-7` | Low-context self-verified CLI script | `expenses.py`, `expenses.csv` | No `--verify` & no filenames in prompt; model must discover files, run script via `run_command`, fix `int()` crash + cancelled-row filtering, and verify stdout itself |
| `test-8` | Interactive multi-turn task store | `tasks.py`, `main.py` | Multi-turn `codeit chat` workflow: Turn 1 bug fix (`complete()` index bug) → Keep uncommitted → Turn 2 follow-up feature (`pending_only` filter / blank-title validation) → review + LLM commit → `/undo` |
| `test-9` | Multi-file bug fix + missing module creation | `invoice/{__init__,pricing,formatter}.py`, `main.py` | Moderate single-task multi-file repair: create missing `invoice/currency.py` (`round_money`, `format_money`) + fix `qty`/discount bugs in `invoice/pricing.py` + fix tax base & total formatting in `invoice/formatter.py` |
| `test-10` | Complex multi-module DAG scheduler repair + caching | `dagrun/{__init__,models,graph,executor,report}.py`, `run_pipeline.py` | Hard 14B/32B test: create missing `dagrun/cache.py` (`ResultCache`), fix reversed Kahn's topo sort + deterministic tie-breaking + cycle/unknown-dep errors in `graph.py`, fix retry off-by-one + transitive failure skip propagation + cache integration in `executor.py`, and fix skipped count in `report.py` |
