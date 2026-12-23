"""Tests for dynamic context sizing, token-budget strategy selection, and new-file guards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.actions import EditFileSearchReplace
from codeit.cli import build_parser
from codeit.harness.budget import BudgetConfig, resolve_context_limit
from codeit.harness.loop import run_model_loop
from codeit.harness.router import (
    resolve_route,
    route_heuristic,
    select_edit_strategy_for_context,
)
from codeit.harness.trace import End, Header, read_trace
from codeit.llm import OllamaBackend, VllmBackend
from codeit.tools import Workspace, dispatch_action, get_edit_strategy


def _make_repo(repo: Path, files: dict[str, str]) -> Workspace:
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
    return Workspace(repo)


def test_vllm_probe_context_length_and_resolve() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={"data": [{"id": "qwen-3b-awq", "max_model_len": 16384}]},
        )

    backend = VllmBackend(
        model="qwen-3b-awq",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        assert backend.probe_context_length() == (16384, "vllm_models")
        limit, source = resolve_context_limit(backend, auto_probe=True, completion_reserve=1024)
        assert limit == 15360
        assert source == "vllm_models"
        # Explicit CLI limit always wins.
        cli_limit, cli_src = resolve_context_limit(backend, explicit_limit=4000, auto_probe=True)
        assert (cli_limit, cli_src) == (4000, "cli")
    finally:
        backend.close()


def test_ollama_probe_uses_runtime_ps_or_explicit_num_ctx_never_training_max() -> None:
    # Case 1: loaded model in /api/ps reports runtime context_length=8192.
    def ps_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5-coder:3b", "context_length": 8192}]},
            )
        return httpx.Response(404)

    b1 = OllamaBackend(
        model="qwen2.5-coder:3b",
        client=httpx.Client(transport=httpx.MockTransport(ps_handler)),
    )
    try:
        assert b1.probe_context_length() == (8192, "ollama_ps")
        limit, src = resolve_context_limit(b1, auto_probe=True, completion_reserve=1024)
        assert (limit, src) == (7168, "ollama_ps")
    finally:
        b1.close()

    # Case 2: /api/ps empty, /api/show has training max 32768 in model_info but NO explicit
    # num_ctx in parameters -> must NOT trust 32768; falls back safely to default 3500!
    def show_no_num_ctx(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "parameters": "temperature 0.2\n",
                    "model_info": {"qwen2.context_length": 32768},
                },
            )
        return httpx.Response(404)

    b2 = OllamaBackend(
        model="qwen2.5-coder:7b",
        client=httpx.Client(transport=httpx.MockTransport(show_no_num_ctx)),
    )
    try:
        assert b2.probe_context_length() is None
        limit, src = resolve_context_limit(b2, auto_probe=True)
        assert (limit, src) == (3500, "default")
    finally:
        b2.close()

    # Case 3: /api/show has explicit Modelfile `num_ctx 12288`.
    def show_with_num_ctx(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(200, json={"parameters": "num_ctx 12288\ntemperature 0.0"})

    b3 = OllamaBackend(
        model="qwen2.5-coder:3b",
        client=httpx.Client(transport=httpx.MockTransport(show_with_num_ctx)),
    )
    try:
        assert b3.probe_context_length() == (12288, "ollama_show")
    finally:
        b3.close()


def test_select_edit_strategy_scales_with_max_context_tokens(tmp_path: Path) -> None:
    small_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    # ~4,200 chars -> ~1,200 tokens: exceeds 25% of 3,500 ctx (875), fits 25% of 12,000 ctx (3,000)
    medium_code = "\n".join(f"def func_{i}(x: int) -> int:\n    return x + {i}" for i in range(95))
    ws = _make_repo(tmp_path, {"small.py": small_code, "medium.py": medium_code})

    # Small file fits 25% of 3,500 ctx -> whole_file.
    s_small, _ = select_edit_strategy_for_context(ws, "Fix small.py", max_context_tokens=3500)
    assert s_small == "whole_file"

    # Medium file (~1,200 tok) exceeds 25% of 3,500 ctx (875) -> search_replace.
    s_med_tight, _ = select_edit_strategy_for_context(
        ws, "Fix medium.py", max_context_tokens=3500, max_tokens_cap=4096
    )
    assert s_med_tight == "search_replace"

    # Same medium file fits 25% of a larger 12,000-token context -> whole_file!
    s_med_wide, _ = select_edit_strategy_for_context(
        ws, "Fix medium.py", max_context_tokens=12000, max_tokens_cap=4096
    )
    assert s_med_wide == "whole_file"

    # Explicit override in resolve_route still wins unconditionally.
    overridden = resolve_route(
        "Fix medium.py",
        mode="routed",
        workspace=ws,
        max_context_tokens=3500,
        edit_strategy_override="whole_file",
    )
    assert overridden.edit_strategy == "whole_file"


def test_create_file_router_and_search_replace_new_file_guard(tmp_path: Path) -> None:
    # Router classifies new-file instructions to `create_file` (`whole_file`, 1024).
    d = route_heuristic("Create a new file containing the code for the merge sort algorithm.")
    assert d.profile == "create_file"
    assert d.source == "heuristic"
    r = resolve_route("Create a new file merge_sort.py implementing merge sort.", mode="routed")
    assert r.decision.profile == "create_file"
    assert r.prompt_version == "route_create_file_v1"
    assert r.edit_strategy == "whole_file"
    assert r.max_tokens == 1024

    # SearchReplaceStrategy creates a new file when `old_string == ""` on a non-existent path...
    ws = _make_repo(tmp_path, {"existing.py": "x = 1\n"})
    strat = get_edit_strategy("search_replace")
    created = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="algo/merge_sort.py",
            old_string="",
            new_string="def merge_sort(xs: list[int]) -> list[int]:\n    return sorted(xs)\n",
        ),
        edit_strategy=strat,
    )
    assert created.ok
    assert "created" in created.output
    assert (tmp_path / "algo/merge_sort.py").exists()

    # ...rejects broken Python syntax on new-file creation without leaving stray dirs...
    bad_new = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="bad_dir/broken.py",
            old_string="",
            new_string="def broken(:\n",
        ),
        edit_strategy=strat,
    )
    assert not bad_new.ok
    assert not (tmp_path / "bad_dir").exists()

    # ...and STILL rejects `old_string == ""` on an existing file!
    wipe_attempt = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="existing.py",
            old_string="",
            new_string="x = 999\n",
        ),
        edit_strategy=strat,
    )
    assert not wipe_attempt.ok
    assert "old_string must not be empty" in wipe_attempt.output


def test_loop_auto_context_limit_and_cli_defaults(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen-3b", "max_model_len": 16384}]})
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen-3b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"action": "done", "summary": "ok"}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15},
            },
        )

    backend = VllmBackend(
        model="qwen-3b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        trace_path = run_model_loop(
            "Fix mod.py",
            traces,
            backend,
            repo_dir=repo,
            mode="routed",
            auto_context_limit=True,
        )
    finally:
        backend.close()

    recs = read_trace(trace_path)
    hdr = recs[0]
    assert isinstance(hdr, Header)
    assert hdr.config["max_context_tokens"] == 15360
    assert hdr.config["context_limit_source"] == "vllm_models"
    # Derived max_total_tokens scales from the probed 15,360 context window (8 * int(0.75 * 15360)).
    assert hdr.config["max_total_tokens"] == 92160
    assert isinstance(recs[-1], End) and recs[-1].status == "ok"

    # Explicit max_total_tokens override is preserved even when auto_context_limit=True.
    backend_pinned = VllmBackend(
        model="qwen-3b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        pinned_trace = run_model_loop(
            "Fix mod.py",
            traces,
            backend_pinned,
            repo_dir=repo,
            mode="routed",
            auto_context_limit=True,
            budget=BudgetConfig(max_total_tokens=5_000),
        )
    finally:
        backend_pinned.close()
    pinned_hdr = read_trace(pinned_trace)[0]
    assert isinstance(pinned_hdr, Header)
    assert pinned_hdr.config["max_context_tokens"] == 15360
    assert pinned_hdr.config["max_total_tokens"] == 5000

    # CLI defaults: `edit` defaults to routed + auto-context; `eval` stays direct + 3500;
    # both derive max_total_tokens unless explicitly passed.
    parser = build_parser()
    edit_args = parser.parse_args(["edit", "Fix bug"])
    assert edit_args.mode == "routed"
    assert edit_args.max_context_tokens is None
    assert edit_args.max_total_tokens is None

    eval_args = parser.parse_args(["eval"])
    assert eval_args.mode == "direct"
    assert eval_args.max_context_tokens == 3500
    assert eval_args.max_total_tokens is None
    assert eval_args.auto_context is False


def test_ollama_cold_start_preloads_and_resolves_context_before_turn_0(tmp_path: Path) -> None:
    repo = tmp_path / "cold-repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    state = {"loaded": False, "generate_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            if state["loaded"]:
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen2.5-coder:7b", "context_length": 8192}]},
                )
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"parameters": ""})
        if request.url.path == "/api/generate":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model"] == "qwen2.5-coder:7b"
            assert payload["prompt"] == ""
            state["loaded"] = True
            state["generate_calls"] += 1
            return httpx.Response(200, json={"done": True})
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"action": "done", "summary": "ok"}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    backend = OllamaBackend(
        model="qwen2.5-coder:7b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        trace_path = run_model_loop(
            "Fix mod.py",
            traces,
            backend,
            repo_dir=repo,
            mode="routed",
            auto_context_limit=True,
        )
    finally:
        backend.close()

    assert state["generate_calls"] == 1
    hdr = read_trace(trace_path)[0]
    assert isinstance(hdr, Header)
    assert hdr.config["max_context_tokens"] == 7168
    assert hdr.config["context_limit_source"] == "ollama_ps"


def test_ollama_post_step0_refresh_upgrades_context_when_preload_unavailable(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "fallback-repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    state = {"loaded": False}
    chat_steps = [
        json.dumps({"action": "read_file", "path": "mod.py"}),
        json.dumps({"action": "done", "summary": "ok"}),
    ]
    seen_step1_budget = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_step1_budget
        if request.url.path == "/api/ps":
            if state["loaded"]:
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen2.5-coder:7b", "context_length": 8192}]},
                )
            return httpx.Response(200, json={"models": []})
        if request.url.path in ("/api/show", "/api/generate"):
            return httpx.Response(404)
        body = json.loads(request.content.decode("utf-8"))
        if len(body["messages"]) >= 4:
            seen_step1_budget = body["messages"][-1]["content"]
        state["loaded"] = True
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": chat_steps.pop(0)},
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    backend = OllamaBackend(
        model="qwen2.5-coder:7b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        run_model_loop(
            "Fix mod.py",
            traces,
            backend,
            repo_dir=repo,
            mode="routed",
            auto_context_limit=True,
        )
    finally:
        backend.close()

    # Step 1's `[Budget: ...]` observation must already reflect the upgraded 7168 context ceiling.
    assert "/7168 tok" in seen_step1_budget
