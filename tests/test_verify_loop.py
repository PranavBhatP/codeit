from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Step, read_trace
from codeit.llm import OllamaBackend


def _scripted_backend(
    responses: list[str], *, capture_messages: list | None = None
) -> OllamaBackend:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if capture_messages is not None:
            capture_messages.append(json.loads(request.content)["messages"])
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
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            },
        )

    return OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _init_buggy_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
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
        cwd=repo,
        check=True,
    )


def test_verify_loop_fails_then_revises_and_passes(tmp_path: Path) -> None:
    """Phase 3 exit criterion: fail a test, read failure, revise edit, pass, traced."""
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_buggy_repo(repo)
    seen_messages: list = []

    backend = _scripted_backend(
        [
            # Attempt 1: wrong edit (a * b instead of a + b) -> auto-verify fails!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "old_string": "return a - b",
                    "new_string": "return a * b",
                }
            ),
            # Attempt 2: reads verification failure, revises to a + b -> auto-verify passes!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "old_string": "return a * b",
                    "new_string": "return a + b",
                }
            ),
            json.dumps({"action": "done", "summary": "fixed add()"}),
        ],
        capture_messages=seen_messages,
    )
    trace_path = run_model_loop(
        "Fix add() in calc.py",
        traces,
        backend,
        repo_dir=repo,
        verify_argv=["pytest", "-q"],
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 3
    assert steps[0].verify_result is not None and not steps[0].verify_result.ok
    assert steps[1].verify_result is not None and steps[1].verify_result.ok
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"

    # Model actually received the verification failure and budget line before attempt 2.
    second_turn_msgs = seen_messages[1]
    assert any("Verification (FAILED)" in m["content"] for m in second_turn_msgs)
    assert any("[Budget:" in m["content"] for m in second_turn_msgs)


def test_done_gate_rejects_premature_done_until_tests_pass(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_buggy_repo(repo)

    backend = _scripted_backend(
        [
            # Premature done without editing -> rejected by done gate!
            json.dumps({"action": "done", "summary": "all good"}),
            # Actually fixes the bug -> auto-verify passes.
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "old_string": "return a - b",
                    "new_string": "return a + b",
                }
            ),
            json.dumps({"action": "done", "summary": "now fixed"}),
        ]
    )
    trace_path = run_model_loop(
        "Fix add() in calc.py",
        traces,
        backend,
        repo_dir=repo,
        verify_argv=["pytest", "-q"],
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 3
    assert steps[0].tool_result is not None and not steps[0].tool_result.ok
    assert steps[0].verify_result is not None and not steps[0].verify_result.ok
    assert steps[1].verify_result is not None and steps[1].verify_result.ok
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"


def test_context_exhausted_ends_with_distinct_status(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_buggy_repo(repo)

    backend = _scripted_backend([])
    trace_path = run_model_loop(
        "Fix add()",
        traces,
        backend,
        repo_dir=repo,
        budget=BudgetConfig(max_context_tokens=10),
    )
    backend.close()

    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "context_exhausted"
