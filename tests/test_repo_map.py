"""Tests for compact repo map, live structural deltas, compaction refresh, and filename search."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.harness.context import ContextManager
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Header, read_trace
from codeit.llm import OllamaBackend
from codeit.tools import (
    Workspace,
    diff_repo_snapshots,
    render_repo_map,
    search,
    snapshot_repo,
)


def _make_git_repo(repo: Path, files: dict[str, str]) -> Workspace:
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


def test_snapshot_and_render_repo_map_tiers_and_gitignore(tmp_path: Path) -> None:
    ws = _make_git_repo(
        tmp_path,
        {
            ".gitignore": "ignored.log\nbuild/\n",
            "expenses.csv": "date,amount\n2026-01-01,12.50\n",
            "expenses.py": (
                "def load_expenses():\n    return []\n\n"
                "class Ledger:\n    pass\n\n"
                "def main():\n    pass\n"
            ),
            "pkg/helper.py": "def parse_row():\n    return 1\n",
        },
    )
    # Ignored files must not appear in the repo map.
    (tmp_path / "ignored.log").write_text("secret\n", encoding="utf-8")
    (tmp_path / "build").mkdir()
    (tmp_path / "build/out.txt").write_text("artifact\n", encoding="utf-8")

    snap = snapshot_repo(ws)
    assert "ignored.log" not in snap.files
    assert "build/out.txt" not in snap.files
    assert snap.files["expenses.py"].symbols == ("load_expenses", "Ledger", "main")

    # Tier 1: compact grouped format with line counts and top-level symbols.
    rendered = render_repo_map(snap, max_chars=2_000)
    assert "[Repo]" in rendered
    assert "expenses.csv (2L)" in rendered
    assert "expenses.py (8L): load_expenses, Ledger, main" in rendered
    assert "pkg/" in rendered
    assert "  helper.py (2L): parse_row" in rendered

    # Tier 2: tight char cap drops symbols and prioritizes instruction keywords.
    tight = render_repo_map(snap, max_chars=75, instruction="Fix expenses.py")
    assert "expenses.py" in tight
    assert "load_expenses" not in tight

    # Tier 3: large repo with many files degrades to directory counts.
    many_files = {f"mod_{i // 10}/file_{i}.py": "def f():\n    pass\n" for i in range(55)}
    big_ws = _make_git_repo(tmp_path / "big", many_files)
    big_rendered = render_repo_map(snapshot_repo(big_ws), max_chars=180)
    assert "files)" in big_rendered


def test_diff_repo_snapshots_tracks_adds_deletes_and_symbol_changes(tmp_path: Path) -> None:
    ws = _make_git_repo(
        tmp_path,
        {
            "app.py": "def foo():\n    return 1\n",
            "old.py": "X = 1\n",
        },
    )
    before = snapshot_repo(ws)

    # Body-only edit produces NO structural delta (0 extra tokens).
    (tmp_path / "app.py").write_text("def foo():\n    return 2\n", encoding="utf-8")
    assert diff_repo_snapshots(before, snapshot_repo(ws)) is None

    # Adding a new untracked file, deleting old.py, and adding a symbol to app.py all show up.
    (tmp_path / "utils.py").write_text("def parse_amount(s):\n    return float(s)\n")
    (tmp_path / "old.py").unlink()
    (tmp_path / "app.py").write_text(
        "def foo():\n    return 2\n\ndef filter_paid():\n    return []\n",
        encoding="utf-8",
    )
    delta = diff_repo_snapshots(before, snapshot_repo(ws))
    assert delta is not None
    assert "+utils.py (2L: parse_amount)" in delta
    assert "-old.py" in delta
    assert "~app.py (5L: +filter_paid)" in delta


def test_loop_injects_repo_map_and_appends_live_deltas(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_git_repo(repo, {"expenses.py": "def run():\n    return 1\n"})

    seen_messages: list[list[dict[str, str]]] = []
    responses = iter(
        [
            # Turn 0: create a brand-new file -> should emit `[Repo delta: +helper.py ...]`.
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "helper.py",
                    "content": "def clean():\n    return True\n",
                }
            ),
            # Turn 1: finish.
            json.dumps({"action": "done", "summary": "created helper"}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen_messages.append(json.loads(request.content)["messages"])
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "mock-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": next(responses)},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    backend = OllamaBackend(
        model="mock-model",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        trace_path = run_model_loop(
            "Add helper.py",
            traces,
            backend,
            repo_dir=repo,
            edit_strategy="whole_file",
        )
    finally:
        backend.close()

    # Turn 0 first user message contains the initial [Repo] block.
    assert "[Repo]" in seen_messages[0][1]["content"]
    assert "expenses.py (2L): run" in seen_messages[0][1]["content"]
    # Turn 1 keeps Turn 0 prefix identical (KV-cache friendly) and appends the live delta!
    assert seen_messages[1][1]["content"] == seen_messages[0][1]["content"]
    assert "[Repo delta: +helper.py (2L: clean)]" in seen_messages[1][-1]["content"]

    records = read_trace(trace_path)
    hdr = records[0]
    assert isinstance(hdr, Header) and hdr.config["repo_map_files"] == 1
    assert isinstance(records[-1], End) and records[-1].status == "ok"


def test_context_manager_refreshes_repo_map_on_compaction() -> None:
    live_map = ["[Repo]\nold.py (1L)"]
    ctx = ContextManager(
        "sys",
        "task",
        repo_map=live_map[0],
        repo_map_provider=lambda: live_map[0],
        max_context_tokens=160,
        high_water_ratio=0.80,
        low_water_ratio=0.50,
    )
    # Turn 0 stays at initial map.
    msgs0, _, evicted0, _ = ctx.build_messages()
    assert evicted0 == 0
    assert "old.py" in msgs0[1]["content"]

    # Simulate structural change + enough turns to trigger compaction.
    live_map[0] = "[Repo]\nold.py (1L)\nnew.py (5L): fresh_fn"
    for i in range(4):
        ctx.add_turn(
            step=i,
            assistant_content=f"step {i} " + "a" * 80,
            observation_content=f"obs {i} " + "b" * 120,
            summary=f"step {i} summary",
        )
    msgs1, _, evicted1, _ = ctx.build_messages()
    assert evicted1 > 0
    assert ctx.last_prefix_invalidated
    assert "new.py (5L): fresh_fn" in msgs1[1]["content"]


def test_search_falls_back_to_filename_matches(tmp_path: Path) -> None:
    ws = _make_git_repo(
        tmp_path,
        {
            "expenses.csv": "a,b\n1,2\n",
            "expenses.py": "x = 1\n",
        },
    )
    res = search(ws, "expenses.csv")
    assert res.ok
    assert "[file] expenses.csv" in res.output
