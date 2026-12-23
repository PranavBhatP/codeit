"""Phase 8 terminal UI tests (RichLoopUI, RichEvalUI, colored diffs, --plain mode)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from codeit.cli import main
from codeit.harness.budget import BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.llm import OllamaBackend
from codeit.ui import RichEvalUI, RichLoopUI, SweepProgress, render_diff_text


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


def _mock_backend(responses: list[str]) -> OllamaBackend:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        content = next(it)
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen2.5-coder:3b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 35, "total_tokens": 215},
            },
        )

    return OllamaBackend(
        model="qwen2.5-coder:3b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_rich_loop_ui_renders_header_diff_verify_budget_and_clean_trace(tmp_path: Path) -> None:
    repo = tmp_path / "demo-repo"
    traces = tmp_path / "traces"
    _make_repo(
        repo,
        {
            "calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "test_calc.py": "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    )

    backend = _mock_backend(
        [
            json.dumps(
                {
                    "action": "read_file",
                    "path": "calc.py",
                    "thought": "Inspect calc.py to locate the subtraction bug.",
                }
            ),
            json.dumps(
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                    "thought": "Replace subtraction with addition for list[int] sums.",
                }
            ),
            json.dumps(
                {
                    "action": "done",
                    "summary": "Fixed add() in calc.py",
                    "thought": "Tests pass now.",
                }
            ),
        ]
    )
    console = Console(record=True, force_terminal=True, width=100)
    ui = RichLoopUI(console=console, live_spinner=False)
    try:
        trace_path = run_model_loop(
            "Fix the bug in add() in calc.py",
            traces,
            backend,
            repo_dir=repo,
            mode="routed",
            verify_argv=["pytest", "-q"],
            sink=ui,
        )
    finally:
        backend.close()

    rendered = console.export_text()
    assert "codeit" in rendered
    assert "demo-repo" in rendered
    assert "routed -> bug_fix" in rendered
    # Literal Python brackets in thoughts must not be stripped by Rich markup parsing.
    assert "list[int]" in rendered
    assert "read_file calc.py" in rendered
    assert "edit_file calc.py" in rendered
    assert "-    return a - b" in rendered
    assert "+    return a + b" in rendered
    assert "✓ Verification passed" in rendered
    assert "Step 2/8" in rendered
    assert "✓ Done (verified)" in rendered
    assert trace_path.name in rendered

    # Zero ANSI escape sequences may ever leak into the JSONL trace on disk.
    raw_trace = trace_path.read_text(encoding="utf-8")
    assert "\x1b[" not in raw_trace


def test_rich_loop_ui_renders_loop_guard_warning(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    backend = _mock_backend(
        [
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps({"action": "read_file", "path": "mod.py"}),
        ]
    )
    console = Console(record=True, force_terminal=True, width=100)
    ui = RichLoopUI(console=console, live_spinner=False)
    try:
        run_model_loop(
            "Update mod.py",
            traces,
            backend,
            repo_dir=repo,
            budget=BudgetConfig(max_steps=6),
            sink=ui,
        )
    finally:
        backend.close()

    rendered = console.export_text()
    assert "Loop guard (nudge:identical_action)" in rendered
    assert "Loop guard (halt:identical_action)" in rendered
    assert "✗ Loop Detected" in rendered


def test_render_diff_text_truncates_long_diffs() -> None:
    big_diff = "--- a/f.py\n+++ b/f.py\n@@ -1,40 +1,40 @@\n" + "".join(
        f"+line {i}\n" for i in range(40)
    )
    out = render_diff_text(big_diff, max_lines=10)
    assert "... (+33 more diff line(s))" in out.plain


def test_rich_eval_ui_plain_vs_tty_and_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_md = "## Report\n\n| col | val |\n|---|---|\n| a | 1 |"

    # Plain mode outputs exact raw Markdown (pipe-friendly).
    plain_ui = RichEvalUI(plain=True)
    plain_ui.print_report(sample_md)
    assert capsys.readouterr().out.strip() == sample_md

    # Interactive TTY renders styled Rich Markdown + progress updates cleanly.
    tty_console = Console(record=True, force_terminal=True, width=100)
    tty_ui = RichEvalUI(console=tty_console, plain=False)
    tty_ui.start(2, "Evaluating")
    tty_ui.emit(
        SweepProgress(
            completed=1,
            total=2,
            point_index=1,
            total_points=1,
            point_label="baseline",
            task_id="fix_empty_input",
            passed_so_far=1,
            failed_so_far=0,
            last_passed=True,
            last_task_id="fix_empty_input",
        )
    )
    tty_ui.print_report(sample_md)
    exported = tty_console.export_text()
    assert "Report" in exported

    # CLI `--plain` on `--report-from` exits cleanly.
    rc = main(["eval", "--report-from", str(tmp_path), "--plain"])
    assert rc == 0
    assert "No eval traces found" in capsys.readouterr().out


def test_rich_loop_ui_marks_unverified_done_when_no_verify_cmd(tmp_path: Path) -> None:
    repo = tmp_path / "unverified-repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    backend = _mock_backend(
        [
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps({"action": "edit_file", "path": "mod.py", "content": "x = 2\n"}),
            json.dumps({"action": "done", "summary": "Set x = 2"}),
        ]
    )
    console = Console(record=True, force_terminal=True, width=100)
    ui = RichLoopUI(console=console, live_spinner=False)
    try:
        run_model_loop(
            "Change x to 2 in mod.py",
            traces,
            backend,
            repo_dir=repo,
            mode="direct",
            edit_strategy="whole_file",
            verify_argv=None,
            sink=ui,
        )
    finally:
        backend.close()

    rendered = console.export_text()
    assert "✓ Done (unverified)" in rendered


def test_rich_loop_ui_streams_stage2_ask_markdown_answer_panel(tmp_path: Path) -> None:
    repo = tmp_path / "ask-repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "def greet():\n    return 'hi'\n"})

    backend = _mock_backend(
        [
            json.dumps({"action": "read_file", "path": "mod.py"}),
            json.dumps({"action": "done", "summary": "ready to answer"}),
            "### Summary\n\n- `greet()` returns `'hi'`.",
        ]
    )
    console = Console(record=True, force_terminal=True, width=100)
    ui = RichLoopUI(console=console, live_spinner=True)
    try:
        run_model_loop(
            "What does mod.py do?",
            traces,
            backend,
            repo_dir=repo,
            read_only=True,
            sink=ui,
        )
    finally:
        backend.close()

    assert ui.answer_rendered is True
    rendered = console.export_text()
    assert "Answer" in rendered
    assert "greet() returns 'hi'" in rendered
    assert "✓ Answered" in rendered
