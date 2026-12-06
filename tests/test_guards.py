"""Phase 4 loop guard and budget validation tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from codeit.actions import EditFileSearchReplace, ReadFile, Search
from codeit.harness.budget import BudgetConfig
from codeit.harness.guards import LoopGuard, action_fingerprint
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Step, read_trace
from codeit.llm import OllamaBackend
from codeit.tools import Workspace


def _make_repo(repo: Path) -> Workspace:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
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
    return Workspace(repo)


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
                "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
            },
        )

    return OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_action_fingerprint_ignores_thought_and_normalizes_path_and_query() -> None:
    a1 = ReadFile(action="read_file", path="mod.py", thought="first look")
    a2 = ReadFile(action="read_file", path="./sub/../mod.py", thought="checking again")
    assert action_fingerprint(a1) == action_fingerprint(a2)
    # Raw trace dict without optional None keys matches the Pydantic model dump.
    assert action_fingerprint(a1) == action_fingerprint({"action": "read_file", "path": "mod.py"})

    s1 = Search(action="search", query="parse_kv")
    s2 = Search(action="search", query="  parse_kv  ")
    assert action_fingerprint(s1) == action_fingerprint(s2)

    # Whitespace in code edit payloads must stay distinct.
    e1 = EditFileSearchReplace(
        action="edit_file", path="a.py", old_string="x = 1", new_string="x = 2"
    )
    e2 = EditFileSearchReplace(
        action="edit_file", path="a.py", old_string="  x = 1", new_string="x = 2"
    )
    assert action_fingerprint(e1) != action_fingerprint(e2)


def test_loop_guard_nudges_then_halts_on_identical_actions() -> None:
    guard = LoopGuard(max_identical_actions=3)
    act = ReadFile(action="read_file", path="mod.py")

    v1 = guard.record_action(act, tool_ok=True)
    v2 = guard.record_action(act, tool_ok=True)
    v3 = guard.record_action(act, tool_ok=True)

    assert v1.decision == "ok"
    assert v2.decision == "nudge" and v2.event == "nudge:identical_action"
    assert v3.decision == "halt" and v3.event == "halt:identical_action"


def test_loop_guard_detects_2_step_and_3_step_oscillation() -> None:
    a = ReadFile(action="read_file", path="a.py")
    b = Search(action="search", query="foo")
    c = ReadFile(action="read_file", path="b.py")

    g2 = LoopGuard(max_oscillations=2)
    assert g2.record_action(a, tool_ok=True).decision == "ok"
    assert g2.record_action(b, tool_ok=True).decision == "ok"
    assert g2.record_action(a, tool_ok=True).decision == "ok"
    v_halt = g2.record_action(b, tool_ok=True)
    assert v_halt.decision == "halt"
    assert v_halt.event == "halt:oscillation"

    g3 = LoopGuard(max_oscillations=2)
    for act in (a, b, c, a, b):
        assert g3.record_action(act, tool_ok=True).decision == "ok"
    v3_halt = g3.record_action(c, tool_ok=True)
    assert v3_halt.decision == "halt"
    assert v3_halt.event == "halt:oscillation"


def test_loop_guard_consecutive_edit_failures_reset_on_success() -> None:
    guard = LoopGuard(max_consecutive_edit_failures=3)
    edits = [
        EditFileSearchReplace(
            action="edit_file", path="a.py", old_string=f"old_{i}", new_string=f"new_{i}"
        )
        for i in range(6)
    ]

    assert guard.record_action(edits[0], tool_ok=False).decision == "ok"
    assert guard.record_action(edits[1], tool_ok=False).decision == "ok"
    # A successful edit resets the consecutive failure counter.
    assert guard.record_action(edits[2], tool_ok=True).decision == "ok"
    assert guard.record_action(edits[3], tool_ok=False).decision == "ok"
    assert guard.record_action(edits[4], tool_ok=False).decision == "ok"
    v = guard.record_action(edits[5], tool_ok=False)
    assert v.decision == "halt"
    assert v.event == "halt:edit_failures"


def test_loop_halts_on_repeated_identical_action_and_reverts_cleanly(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    ws = _make_repo(repo)
    seen: list = []

    backend = _scripted_backend(
        [
            # Edit once, then get stuck repeating read_file with different thoughts.
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "mod.py",
                    "old_string": "x = 1",
                    "new_string": "x = 2",
                }
            ),
            json.dumps({"action": "read_file", "path": "mod.py", "thought": "t1"}),
            json.dumps({"action": "read_file", "path": "mod.py", "thought": "t2"}),
            json.dumps({"action": "read_file", "path": "mod.py", "thought": "t3"}),
        ],
        capture_messages=seen,
    )
    trace_path = run_model_loop(
        "Update mod.py",
        traces,
        backend,
        repo_dir=repo,
        budget=BudgetConfig(max_steps=8),
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    end = records[-1]
    assert isinstance(end, End)
    assert end.status == "loop_detected"
    assert end.failure_category == "loop"
    assert steps[2].guard_event == "nudge:identical_action"
    assert steps[3].guard_event == "halt:identical_action"
    # The nudge was actually shown to the model before the 3rd repeat.
    assert any("[Loop guard:" in m["content"] for m in seen[3])
    # Partial edit from turn 0 must be reverted.
    assert ws.is_clean()


def test_loop_halts_on_consecutive_parse_errors(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo)

    backend = _scripted_backend(["not json", "still not json", "nope"])
    trace_path = run_model_loop(
        "Update mod.py",
        traces,
        backend,
        repo_dir=repo,
        budget=BudgetConfig(max_steps=8, max_consecutive_parse_errors=3),
    )
    backend.close()

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    end = records[-1]
    assert len(steps) == 3
    assert steps[-1].guard_event == "halt:parse_errors"
    assert isinstance(end, End)
    assert end.status == "loop_detected"
    assert end.failure_category == "bad_edit_format"


def test_budget_config_rejects_non_positive_caps() -> None:
    with pytest.raises(ValidationError):
        BudgetConfig(max_steps=0)
    with pytest.raises(ValidationError):
        BudgetConfig(max_total_tokens=-10)
    with pytest.raises(ValidationError):
        BudgetConfig(max_wall_time_s=0.0)
    with pytest.raises(ValidationError):
        BudgetConfig(max_context_tokens=0)
    with pytest.raises(ValidationError):
        BudgetConfig(max_identical_actions=1)
