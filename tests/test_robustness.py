"""Phase 4 robustness tests: pre-apply edit validation, rollback, and edge cases."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.actions import (
    EditFileSearchReplace,
    EditFileUdiff,
    EditFileWholeFile,
    ReadFile,
    RunCommand,
    Search,
)
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Step, read_trace
from codeit.llm import OllamaBackend
from codeit.tools import Workspace, dispatch_action, get_edit_strategy


def _make_repo(tmp_path: Path, files: dict[str, str]) -> Workspace:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@local",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        cwd=tmp_path,
        check=True,
    )
    return Workspace(tmp_path)


def _scripted_backend(responses: list[str | int]) -> OllamaBackend:
    """Responses may be JSON strings or HTTP error status codes (e.g. 500)."""
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(it)
        if isinstance(item, int):
            return httpx.Response(item, text="backend error")
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "mock-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": item},
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            },
        )

    return OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_search_replace_rejects_noop_and_python_syntax_error(tmp_path: Path) -> None:
    ws = _make_repo(tmp_path, {"calc.py": "def add(a, b):\n    return a - b\n"})
    strat = get_edit_strategy("search_replace")

    noop = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="calc.py",
            old_string="return a - b",
            new_string="return a - b",
        ),
        edit_strategy=strat,
    )
    assert not noop.ok
    assert "no-op" in noop.output
    assert ws.is_clean()

    bad_syntax = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="calc.py",
            old_string="return a - b",
            new_string="return a + (b",
        ),
        edit_strategy=strat,
    )
    assert not bad_syntax.ok
    assert "syntax error" in bad_syntax.output.lower()
    assert "return a + (b" in bad_syntax.output
    assert "file was not modified" in bad_syntax.output
    assert ws.is_clean()


def test_whole_file_rejects_whitespace_noop_and_syntax_error_without_stray_dirs(
    tmp_path: Path,
) -> None:
    ws = _make_repo(tmp_path, {"calc.py": "x = 1\n"})
    strat = get_edit_strategy("whole_file")

    ws_only = dispatch_action(
        ws,
        EditFileWholeFile(action="edit_file", path="calc.py", content="   \n\t\n"),
        edit_strategy=strat,
    )
    assert not ws_only.ok
    assert "empty" in ws_only.output.lower()
    assert ws.is_clean()

    noop = dispatch_action(
        ws,
        EditFileWholeFile(action="edit_file", path="calc.py", content="x = 1\n"),
        edit_strategy=strat,
    )
    assert not noop.ok
    assert "no-op" in noop.output
    assert ws.is_clean()

    # Syntax error on a new nested path must NOT leave behind stray empty directories.
    bad_new = dispatch_action(
        ws,
        EditFileWholeFile(action="edit_file", path="nested/pkg/broken.py", content="def f(:\n"),
        edit_strategy=strat,
    )
    assert not bad_new.ok
    assert "syntax error" in bad_new.output.lower()
    assert not (tmp_path / "nested").exists()
    assert ws.is_clean()

    # Copied sequential `read_file` line-number prefixes (`1: `, `2: `) are stripped cleanly.
    numbered = dispatch_action(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="calc.py",
            content="1: def f() -> int:\n2:     return 42\n",
        ),
        edit_strategy=strat,
    )
    assert numbered.ok
    assert "stripped line-number prefixes" in numbered.output
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "def f() -> int:\n    return 42\n"


def test_udiff_rejects_empty_diff_git_escape_and_rolls_back_multi_file_syntax_error(
    tmp_path: Path,
) -> None:
    ws = _make_repo(
        tmp_path,
        {
            "a.py": "A = 1\n",
            "b.py": "B = 1\n",
            "c.py": "C = 1\n",
        },
    )
    strat = get_edit_strategy("udiff")

    # Header-only diff with no hunks/changes.
    header_only = dispatch_action(
        ws,
        EditFileUdiff(action="edit_file", diff="--- a/a.py\n+++ b/a.py\n"),
        edit_strategy=strat,
    )
    assert not header_only.ok
    assert ws.is_clean()

    # Path escape in `diff --git` header.
    git_escape = dispatch_action(
        ws,
        EditFileUdiff(
            action="edit_file",
            diff=(
                "diff --git a/../evil.py b/../evil.py\n"
                "--- a/../evil.py\n+++ b/../evil.py\n@@ -1 +1 @@\n-a\n+b\n"
            ),
        ),
        edit_strategy=strat,
    )
    assert not git_escape.ok
    assert ws.is_clean()

    # First apply a valid edit to c.py on an earlier turn.
    assert dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="c.py", old_string="C = 1", new_string="C = 99"
        ),
        edit_strategy=get_edit_strategy("search_replace"),
    ).ok

    # Multi-file udiff where a.py is valid Python but b.py introduces a SyntaxError:
    # both a.py and b.py must roll back, while earlier valid edit to c.py stays intact!
    partial_bad = (
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-A = 1\n+A = 2\n"
        "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-B = 1\n+def broken(:\n"
    )
    res = dispatch_action(
        ws, EditFileUdiff(action="edit_file", diff=partial_bad), edit_strategy=strat
    )
    assert not res.ok
    assert "syntax error" in res.output.lower()
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "A = 1\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "B = 1\n"
    assert (tmp_path / "c.py").read_text(encoding="utf-8") == "C = 99\n"


def test_multi_file_edit_across_turns_survives_rejected_edit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(
        repo,
        {
            "a.py": "VAL = 1\n",
            "b.py": "from a import VAL\n\ndef double() -> int:\n    return VAL * 1\n",
            "test_ab.py": "from b import double\n\ndef test_double():\n    assert double() == 4\n",
        },
    )

    backend = _scripted_backend(
        [
            # Turn 1: valid edit to a.py (tests still fail until b.py is updated).
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "a.py",
                    "old_string": "VAL = 1",
                    "new_string": "VAL = 2",
                }
            ),
            # Turn 2: syntax-broken edit to b.py -> rejected; must NOT revert a.py!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "b.py",
                    "old_string": "return VAL * 1",
                    "new_string": "return VAL * (2",
                }
            ),
            # Turn 3: valid edit to b.py -> combined with a.py, tests now pass!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "b.py",
                    "old_string": "return VAL * 1",
                    "new_string": "return VAL * 2",
                }
            ),
            json.dumps({"action": "done", "summary": "updated a.py and b.py"}),
        ]
    )
    trace_path = run_model_loop(
        "Update a.py and b.py so double() returns 4",
        traces,
        backend,
        repo_dir=repo,
        verify_argv=["pytest", "-q"],
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"
    assert not steps[1].tool_result.ok  # syntax-rejected turn
    # Multi-file task auto-defers verification until `done` (step 3).
    assert steps[2].verify_result is None
    assert steps[3].verify_result is not None and steps[3].verify_result.ok
    assert (repo / "a.py").read_text(encoding="utf-8") == "VAL = 2\n"
    assert "return VAL * 2" in (repo / "b.py").read_text(encoding="utf-8")


def test_failed_run_reverts_partial_edits_leaving_clean_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    ws = _make_repo(repo, {"mod.py": "x = 1\n"})

    # Partial edit on turn 1, then backend HTTP 500 on turn 2 -> run fails -> tree reverted!
    backend = _scripted_backend(
        [
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "mod.py",
                    "old_string": "x = 1",
                    "new_string": "x = 999",
                }
            ),
            500,
        ]
    )
    trace_path = run_model_loop(
        "Change x",
        traces,
        backend,
        repo_dir=repo,
        budget=BudgetConfig(max_steps=4),
    )
    backend.close()

    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    assert ws.is_clean()
    assert (repo / "mod.py").read_text(encoding="utf-8") == "x = 1\n"


def test_dirty_repo_refused_without_reverting_user_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})
    (repo / "mod.py").write_text("x = 42  # uncommitted user work\n", encoding="utf-8")

    backend = _scripted_backend([])
    trace_path = run_model_loop("Change x", traces, backend, repo_dir=repo)
    backend.close()

    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    # Must NOT have wiped the user's uncommitted changes.
    assert (repo / "mod.py").read_text(encoding="utf-8") == "x = 42  # uncommitted user work\n"


def test_empty_instruction_and_tool_edge_cases(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    ws = _make_repo(repo, {"src/stats.py": "def avg(xs): return 0\n"})

    # Empty instruction fails cleanly without touching the backend or repo.
    backend = _scripted_backend([])
    trace_path = run_model_loop("   ", traces, backend, repo_dir=repo)
    backend.close()
    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    assert "instruction" in (end.error or "").lower()
    assert ws.is_clean()

    # Missing file suggests existing file with same basename.
    missing = dispatch_action(ws, ReadFile(action="read_file", path="stats.py"))
    assert not missing.ok
    assert "file not found" in missing.output
    assert "src/stats.py" in missing.output

    # Whitespace-only grep query is rejected cleanly.
    blank_search = dispatch_action(ws, Search(action="search", query="   "), retrieval="grep")
    assert not blank_search.ok
    assert "empty" in blank_search.output.lower()

    # Running pytest in a repo with no test files includes the exit_code=5 hint.
    no_tests = dispatch_action(ws, RunCommand(action="run_command", argv=["pytest", "-q"]))
    assert not no_tests.ok
    assert "exit_code=5" in no_tests.output
    assert "no test files exist" in no_tests.output
