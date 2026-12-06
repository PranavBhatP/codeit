from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.eval import discover_tasks, format_report, run_eval
from codeit.eval.runner import _init_temp_repo, _run_verify
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, EvalOutcome, Step, read_trace
from codeit.llm import OllamaBackend


def _scripted_backend(responses: list[str]) -> OllamaBackend:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        content = next(it)
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "mock-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
            },
        )

    return OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _init_repo(path: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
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
        cwd=path,
        check=True,
    )


def test_discover_all_fifteen_tasks_and_all_fail_initially(tmp_path: Path) -> None:
    tasks = discover_tasks()
    assert len(tasks) == 15
    ids = {t.id for t in tasks}
    assert {"fix_empty_input", "fix_off_by_one", "fix_parser_bug"} <= ids
    categories = {t.category for t in tasks}
    assert categories == {
        "bug_fix",
        "type_hints",
        "helper_extract",
        "refactor",
        "api_docstring",
    }
    for task in tasks:
        dest = tmp_path / task.id
        dest.mkdir()
        _init_temp_repo(task.fixture_dir, dest)
        code, _ = _run_verify(dest, task.verify_argv)
        assert code != 0, f"fixture {task.id} should fail before any edit"


def test_multi_turn_loop_edits_repo_and_traces_steps(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_repo(repo, {"mod.py": "def f():\n    return 1\n"})

    backend = _scripted_backend(
        [
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "mod.py",
                    "old_string": "return 1",
                    "new_string": "return 2",
                }
            ),
            json.dumps({"action": "done", "summary": "changed return value to 2"}),
        ]
    )
    trace_path = run_model_loop("change f() to return 2", traces, backend, repo_dir=repo)
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 3
    assert all(s.tool_result is not None and s.tool_result.ok for s in steps)
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"
    assert (repo / "mod.py").read_text(encoding="utf-8") == "def f():\n    return 2\n"


def test_loop_refuses_dirty_working_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_repo(repo, {"mod.py": "x = 1\n"})
    (repo / "mod.py").write_text("x = 999\n", encoding="utf-8")

    backend = _scripted_backend([])
    trace_path = run_model_loop("edit", traces, backend, repo_dir=repo)
    backend.close()

    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    assert "not clean" in (end.error or "")


def test_loop_hits_max_steps_budget_exhausted(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_repo(repo, {"mod.py": "x = 1\n"})

    backend = _scripted_backend(
        [
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps({"action": "read_file", "path": "mod.py"}),
        ]
    )
    trace_path = run_model_loop("loop", traces, backend, repo_dir=repo, max_steps=2)
    backend.close()

    records = read_trace(trace_path)
    assert len([r for r in records if isinstance(r, Step)]) == 2
    assert isinstance(records[-1], End)
    assert records[-1].status == "budget_exhausted"


def test_eval_runner_and_trace_backed_report(tmp_path: Path) -> None:
    # Scripted responses for the 3 tasks in sorted order:
    # 1. fix_empty_input (PASS)
    # 2. fix_off_by_one (PASS)
    # 3. fix_parser_bug (FAIL — emits done without editing)
    backend = _scripted_backend(
        [
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "stats.py",
                    "old_string": "return sum(values) / len(values)",
                    "new_string": "return sum(values) / len(values) if values else 0.0",
                }
            ),
            json.dumps({"action": "done", "summary": "fixed average"}),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "paginate.py",
                    "old_string": "start = page * page_size",
                    "new_string": "start = (page - 1) * page_size",
                }
            ),
            json.dumps({"action": "done", "summary": "fixed paginate"}),
            json.dumps({"action": "done", "summary": "gave up"}),
        ]
    )
    results = run_eval(
        backend=backend,
        trace_dir=tmp_path,
        task_ids=["fix_empty_input", "fix_off_by_one", "fix_parser_bug"],
        enable_verify_loop=False,
    )
    backend.close()

    assert len(results) == 3
    by_id = {r.task_id: r for r in results}
    assert by_id["fix_empty_input"].passed is True
    assert by_id["fix_off_by_one"].passed is True
    assert by_id["fix_parser_bug"].passed is False

    # Every eval trace file on disk must end with an EvalOutcome record.
    for res in results:
        recs = read_trace(res.trace_path)
        assert isinstance(recs[-1], EvalOutcome)
        assert recs[-1].task_id == res.task_id
        assert recs[-1].passed == res.passed

    report = format_report(results)
    assert "Score: 2/3 (66.7%)" in report
    assert "fix_empty_input" in report
    assert "fix_off_by_one" in report
    assert "fix_parser_bug" in report
