"""Phase 6 task-specific request router tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.eval import (
    discover_tasks,
    format_sweep_report,
    run_router_sweep,
)
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.router import (
    ROUTE_PRESETS,
    resolve_route,
    route_heuristic,
    route_with_llm,
)
from codeit.harness.trace import End, Header, read_trace
from codeit.llm import OllamaBackend
from codeit.prompts import load_prompt


def _make_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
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


def _mock_backend(
    responses: list[str | int],
    *,
    capture_bodies: list[dict] | None = None,
) -> OllamaBackend:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if capture_bodies is not None:
            capture_bodies.append(body)
        item = next(it)
        if isinstance(item, int):
            return httpx.Response(item, text="server error")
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
                "usage": {"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
            },
        )

    return OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_all_specialist_prompt_templates_load() -> None:
    for preset in ROUTE_PRESETS.values():
        rendered = load_prompt(preset.prompt_version, edit_file_spec="EDIT_SPEC")
        assert "{edit_file_spec}" not in rendered
        if preset.read_only:
            assert "EDIT_SPEC" not in rendered
        else:
            assert "EDIT_SPEC" in rendered


def test_heuristic_router_routes_read_only_questions_and_vetoes_edit_verbs() -> None:
    # Pure read-only questions -> `ask` with high confidence.
    for q in (
        "can you explain what is happening in main.py",
        "What does TaskStore.complete() do?",
        "Why does main.py crash?",
        "Summarize the uncommitted changes",
        "Where is resolve_route called?",
    ):
        resolved = resolve_route(q, mode="routed")
        assert resolved.decision.profile == "ask", f"expected ask for {q!r}, got {resolved}"
        assert resolved.read_only is True
        assert resolved.prompt_version == "ask_v1"

    # Polite questions or descriptions containing edit verbs must NEVER route to `ask`.
    for edit_prompt in (
        "Can you fix the bug in main.py?",
        "Add a docstring explaining what dot() does in vec.py",
        "Why does main.py crash? Fix it.",
        "Could you rename load_cfg to load_config?",
        "Update stats.py?",
    ):
        resolved = resolve_route(edit_prompt, mode="routed")
        assert resolved.decision.profile != "ask", f"false positive ask on {edit_prompt!r}"
        assert resolved.read_only is False


def test_heuristic_router_matches_all_15_benchmark_tasks() -> None:
    tasks = discover_tasks()
    assert len(tasks) == 15
    for task in tasks:
        decision = route_heuristic(task.instruction)
        assert decision.profile == task.category, (
            f"task {task.id}: expected {task.category}, got {decision.profile} ({decision.reason})"
        )
        assert decision.source == "heuristic"
        assert decision.confidence >= 0.55


def test_heuristic_router_falls_back_on_ambiguous_instruction() -> None:
    d_blank_signal = route_heuristic("Update mod.py according to the design doc.")
    assert d_blank_signal.profile == "general"
    assert d_blank_signal.source == "fallback"

    # Equal competing signals ("fix" = 2.5 vs "rename" = 3.0 -> close, or exact tie).
    d_tie = route_heuristic("Fix the bug and add type hints")
    assert d_tie.profile in ("bug_fix", "type_hints", "general")


def test_resolve_route_respects_direct_mode_and_explicit_overrides() -> None:
    # Direct mode leaves defaults untouched.
    direct = resolve_route("Add type hints to vec.py", mode="direct")
    assert direct.mode == "direct"
    assert direct.decision.source == "direct"
    assert direct.prompt_version == "system_v3"
    assert direct.edit_strategy == "search_replace"
    assert direct.max_tokens == 512

    # Routed mode selects type_hints preset (whole_file + max_tokens=1024).
    routed = resolve_route("Add type hints to vec.py", mode="routed")
    assert routed.mode == "routed"
    assert routed.decision.profile == "type_hints"
    assert routed.prompt_version == "route_type_hints_v1"
    assert routed.edit_strategy == "whole_file"
    assert routed.max_tokens == 1024

    # Explicit user overrides take precedence over the routed preset.
    overridden = resolve_route(
        "Add type hints to vec.py",
        mode="routed",
        edit_strategy_override="udiff",
        retrieval_override="grep",
        max_tokens_override=256,
    )
    assert overridden.decision.profile == "type_hints"
    assert overridden.prompt_version == "route_type_hints_v1"
    assert overridden.edit_strategy == "udiff"
    assert overridden.retrieval == "grep"
    assert overridden.max_tokens == 256


def test_llm_router_success_low_confidence_and_error_fallback() -> None:
    # Valid classification.
    b1 = _mock_backend(
        [json.dumps({"profile": "refactor", "confidence": 0.9, "reason": "symbol rename"})]
    )
    d1 = route_with_llm("Rename foo to bar", b1)
    b1.close()
    assert d1.profile == "refactor"
    assert d1.source == "llm"
    assert d1.confidence == 0.9

    # Low confidence -> safe fallback to general.
    b2 = _mock_backend([json.dumps({"profile": "refactor", "confidence": 0.3, "reason": "unsure"})])
    d2 = route_with_llm("Do something with mod.py", b2)
    b2.close()
    assert d2.profile == "general"
    assert d2.source == "fallback"

    # Backend HTTP 500 -> safe fallback to general without raising.
    b3 = _mock_backend([500])
    d3 = route_with_llm("Fix bug", b3)
    b3.close()
    assert d3.profile == "general"
    assert d3.source == "fallback"


def test_routed_loop_keeps_system_prompt_immutable_and_traces_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"vec.py": "def dot(a, b):\n    return sum(x * y for x, y in zip(a, b))\n"})
    bodies: list[dict] = []

    backend = _mock_backend(
        [
            json.dumps({"action": "read_file", "path": "vec.py"}),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "vec.py",
                    "content": (
                        "def dot(a: list[float], b: list[float]) -> float:\n"
                        "    return sum(x * y for x, y in zip(a, b))\n"
                    ),
                }
            ),
            json.dumps({"action": "done", "summary": "added type hints"}),
        ],
        capture_bodies=bodies,
    )
    trace_path = run_model_loop(
        "Add complete parameter and return type annotations to dot() in vec.py",
        traces,
        backend,
        repo_dir=repo,
        mode="routed",
    )
    backend.close()

    records = read_trace(trace_path)
    hdr = records[0]
    assert isinstance(hdr, Header)
    assert hdr.config["mode"] == "routed"
    assert hdr.config["route_profile"] == "type_hints"
    assert hdr.config["route_source"] == "heuristic"
    assert hdr.config["prompt_version"] == "route_type_hints_v1"
    assert hdr.config["edit_strategy"] == "whole_file"
    assert hdr.config["max_tokens"] == 1024
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"

    # KV prefix-cache safety: system prompt must be byte-identical across every turn.
    sys_prompts = [b["messages"][0]["content"] for b in bodies]
    assert len(sys_prompts) == 3
    assert len(set(sys_prompts)) == 1
    assert all(b["max_tokens"] == 1024 for b in bodies)


def test_empty_instruction_does_not_call_llm_router(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})
    bodies: list[dict] = []

    backend = _mock_backend([], capture_bodies=bodies)
    trace_path = run_model_loop(
        "   ",
        traces,
        backend,
        repo_dir=repo,
        mode="routed",
        router_backend="llm",
    )
    backend.close()

    assert bodies == []
    end = read_trace(trace_path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"


def test_router_sweep_compares_direct_vs_routed_and_supports_resume(tmp_path: Path) -> None:
    sweep_dir = tmp_path / "sweep-router"
    subset = ["add_type_hints_vec"]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sys_prompt = body["messages"][0]["content"]
        # Routed type_hints uses whole_file (`"content"` field); direct uses search_replace.
        # Read vec.py first to satisfy the whole_file read-before-edit guard.
        if '"content"' in sys_prompt and len(body["messages"]) == 2:
            content = json.dumps({"action": "read_file", "path": "vec.py"})
        elif '"content"' in sys_prompt and len(body["messages"]) == 4:
            content = json.dumps(
                {
                    "action": "edit_file",
                    "path": "vec.py",
                    "content": (
                        "import math\n\n\n"
                        "def dot(a: list[float], b: list[float]) -> float:\n"
                        "    return sum(x * y for x, y in zip(a, b, strict=True))\n\n\n"
                        "def scale(v: list[float], factor: float) -> list[float]:\n"
                        "    return [x * factor for x in v]\n\n\n"
                        "def norm(v: list[float]) -> float:\n"
                        "    return math.sqrt(dot(v, v))\n"
                    ),
                }
            )
        else:
            content = json.dumps({"action": "done", "summary": "finished"})
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "mock-3b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            },
        )

    backend = OllamaBackend(
        model="mock-3b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        res = run_router_sweep(
            backend=backend,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=1),
            resume=False,
        )
        res_resume = run_router_sweep(
            backend=backend,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=1),
            resume=True,
        )
    finally:
        backend.close()

    assert len(res) == 2
    assert res_resume == []

    report = format_sweep_report(sweep_dir)
    assert "### Ablation: Router Mode" in report
    assert "| direct | 0/1 (0.0%)" in report
    assert "| routed | 1/1 (100.0%)" in report


def test_refactor_route_applies_min_steps_floor(tmp_path: Path) -> None:
    # Refactor preset sets a 10-step floor without overriding explicit custom max_steps.
    ref_route = resolve_route("Rename load_cfg across all files", mode="routed")
    assert ref_route.decision.profile == "refactor"
    assert ref_route.min_steps == 10

    repo = tmp_path / "ref_repo"
    traces = tmp_path / "ref_traces"
    _make_repo(repo, {"mod.py": "def load_cfg():\n    return {}\n"})

    def done_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "mock",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"action": "done", "summary": "ok"}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    b_default = OllamaBackend(
        model="mock", client=httpx.Client(transport=httpx.MockTransport(done_handler))
    )
    try:
        t_def = run_model_loop(
            "Rename load_cfg across all files", traces, b_default, repo_dir=repo, mode="routed"
        )
        t_pin = run_model_loop(
            "Rename load_cfg across all files",
            traces,
            b_default,
            repo_dir=repo,
            mode="routed",
            budget=BudgetConfig(max_steps=4),
        )
    finally:
        b_default.close()

    hdr_def = read_trace(t_def)[0]
    hdr_pin = read_trace(t_pin)[0]
    assert isinstance(hdr_def, Header) and hdr_def.config["max_steps"] == 10
    assert isinstance(hdr_pin, Header) and hdr_pin.config["max_steps"] == 4
