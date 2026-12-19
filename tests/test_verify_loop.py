from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.cli import build_parser
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Header, Step, read_trace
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
        verify_on="edit",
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
    assert "have not edited any files yet" in steps[0].tool_result.output
    assert steps[0].verify_result is not None and not steps[0].verify_result.ok
    # Blanket default verifies on done (step 2), not eagerly on edit (step 1).
    assert steps[1].verify_result is None
    assert steps[2].verify_result is not None and steps[2].verify_result.ok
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


def _init_multi_file_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "a.py").write_text("VALUE = 1\n")
    (repo / "b.py").write_text("from a import VALUE\n\ndef doubled() -> int:\n    return VALUE\n")
    (repo / "test_ab.py").write_text(
        "from b import doubled\n\ndef test_doubled():\n    assert doubled() == 4\n"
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


def test_whole_file_read_before_edit_guard_blocks_blind_overwrite_allows_new_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_buggy_repo(repo)

    backend = _scripted_backend(
        [
            # Blind whole_file edit on existing calc.py without reading it -> must be rejected!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                }
            ),
            # Creating a brand-new file without reading it -> allowed!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "notes.py",
                    "content": "NOTE = 1\n",
                }
            ),
            # Re-editing the newly created file -> also allowed (recorded as read on creation).
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "notes.py",
                    "content": "NOTE = 2\n",
                }
            ),
            # Read calc.py first, then whole_file overwrite -> allowed and passes!
            json.dumps({"action": "read_file", "path": "calc.py"}),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                }
            ),
            json.dumps({"action": "done", "summary": "fixed"}),
        ]
    )
    trace_path = run_model_loop(
        "Fix add() in calc.py",
        traces,
        backend,
        repo_dir=repo,
        edit_strategy="whole_file",
        verify_argv=["pytest", "-q"],
        verify_on="done",
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert steps[0].tool_result is not None and not steps[0].tool_result.ok
    assert "read_file" in steps[0].tool_result.output
    assert steps[1].tool_result is not None and steps[1].tool_result.ok
    assert steps[2].tool_result is not None and steps[2].tool_result.ok
    assert steps[4].tool_result is not None and steps[4].tool_result.ok
    assert isinstance(records[-1], End) and records[-1].status == "ok"


def test_blanket_deferred_verification_default(tmp_path: Path) -> None:
    # CLI default for --verify-on is blanket `done`.
    assert build_parser().parse_args(["edit", "Fix"]).verify_on == "done"

    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_multi_file_repo(repo)
    seen_messages: list = []

    backend = _scripted_backend(
        [
            # Edit File 1 (a.py) -> verification deferred (even without naming files in prompt).
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "a.py",
                    "old_string": "VALUE = 1",
                    "new_string": "VALUE = 2",
                }
            ),
            # Edit File 2 (b.py) with a bug first -> still deferred.
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "b.py",
                    "old_string": "return VALUE",
                    "new_string": "return VALUE * 3",
                }
            ),
            # Emit done -> triggers verification -> FAILS and rejects done.
            json.dumps({"action": "done", "summary": "first try"}),
            # Fix File 2 -> deferred until done.
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "b.py",
                    "old_string": "return VALUE * 3",
                    "new_string": "return VALUE * 2",
                }
            ),
            # Emit done -> triggers verification -> PASSES!
            json.dumps({"action": "done", "summary": "fixed both"}),
        ],
        capture_messages=seen_messages,
    )
    trace_path = run_model_loop(
        "Make doubled() return 4",
        traces,
        backend,
        repo_dir=repo,
        verify_argv=["pytest", "-q"],
    )
    backend.close()

    records = read_trace(trace_path)
    hdr = records[0]
    assert isinstance(hdr, Header) and hdr.config["verify_mode"] == "done"
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 5
    # File 1 & File 2 edits did NOT trigger premature verification.
    assert steps[0].verify_result is None
    assert steps[1].verify_result is None
    # First done triggered verification and failed.
    assert steps[2].verify_result is not None and not steps[2].verify_result.ok
    # Fix edit deferred again; second done verified and passed.
    assert steps[3].verify_result is None
    assert steps[4].verify_result is not None and steps[4].verify_result.ok
    assert isinstance(records[-1], End) and records[-1].status == "ok"
    assert any("deferred" in m["content"].lower() for m in seen_messages[1])


def test_deferred_verification_auto_verifies_on_max_steps_exhaustion(tmp_path: Path) -> None:
    """If the final edit lands on max_steps with no turn left for done, verify before reverting."""
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_multi_file_repo(repo)

    backend = _scripted_backend(
        [
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "a.py",
                    "old_string": "VALUE = 1",
                    "new_string": "VALUE = 2",
                }
            ),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "b.py",
                    "old_string": "return VALUE",
                    "new_string": "return VALUE * 2",
                }
            ),
        ]
    )
    trace_path = run_model_loop(
        "Make doubled() return 4",
        traces,
        backend,
        repo_dir=repo,
        verify_argv=["pytest", "-q"],
        budget=BudgetConfig(max_steps=2),
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 3  # 2 edit steps + 1 traced auto-verify step at max_steps
    assert steps[-1].verify_result is not None and steps[-1].verify_result.ok
    assert isinstance(records[-1], End) and records[-1].status == "ok"
    # Edits must NOT have been reverted!
    assert "VALUE = 2" in (repo / "a.py").read_text()
    assert "return VALUE * 2" in (repo / "b.py").read_text()


def test_whole_file_rejects_partial_read_and_softens_no_verify_hint(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _init_buggy_repo(repo)
    seen_messages: list = []

    backend = _scripted_backend(
        [
            # Partial read starting at line 2 -> misses line 1 (`def add(...)`).
            json.dumps({"action": "read_file", "path": "calc.py", "start_line": 2}),
            # Attempting whole_file after only a partial read must be rejected!
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                }
            ),
            # Reading line 1..1 completes full coverage (1..2) -> edit now allowed!
            json.dumps({"action": "read_file", "path": "calc.py", "start_line": 1, "end_line": 1}),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                }
            ),
            json.dumps({"action": "done", "summary": "fixed"}),
        ],
        capture_messages=seen_messages,
    )
    trace_path = run_model_loop(
        "Fix add() in calc.py",
        traces,
        backend,
        repo_dir=repo,
        edit_strategy="whole_file",
        verify_argv=None,
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert steps[1].tool_result is not None and not steps[1].tool_result.ok
    assert "partially read" in steps[1].tool_result.output
    assert steps[3].tool_result is not None and steps[3].tool_result.ok
    assert isinstance(records[-1], End) and records[-1].status == "ok"

    # Observation after edit with verify_argv=None invites self-verification via run_command.
    last_obs = seen_messages[-1][-1]["content"]
    assert "run_command" in last_obs
    assert "emit done now" not in last_obs


def test_verify_enhances_pytest_for_full_assertion_diffs(tmp_path: Path) -> None:
    from codeit.harness.verify import _enhance_verify_argv, run_verification
    from codeit.tools import Workspace

    assert _enhance_verify_argv(["pytest", "-q"]) == ["pytest", "-vv", "--tb=short", "--no-header"]
    assert _enhance_verify_argv(["python", "-m", "pytest", "-q"]) == [
        "python",
        "-m",
        "pytest",
        "-vv",
        "--tb=short",
        "--no-header",
    ]
    # Explicit verbosity flags and non-pytest commands remain untouched.
    assert _enhance_verify_argv(["pytest", "-v"]) == ["pytest", "-v"]
    assert _enhance_verify_argv(["python", "-c", "assert True"]) == [
        "python",
        "-c",
        "assert True",
    ]

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_types.py").write_text(
        "from typing import List\n\n"
        "def test_diff():\n"
        '    assert {"argv": List[str], "return": dict[str, str]} == '
        '{"argv": list[str], "return": dict[str, str]}\n'
    )
    res = run_verification(Workspace(repo), ["pytest", "-q"])
    assert not res.ok
    assert "typing.List[str]" in res.output
    assert "list[str]" in res.output
