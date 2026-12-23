"""Offline unit tests for the Milestone 1 inline interactive shell (`ui/interactive.py`)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console

from codeit.cli import main
from codeit.harness.config import UserConfig, load_user_config
from codeit.harness.trace import CommitEvent, read_trace
from codeit.llm import BackendName, BackendStatus, ModelInfo, OllamaBackend
from codeit.ui.interactive import InteractiveSession


def _make_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


class ScriptedPrompter:
    """Deterministic `Prompter` double for driving interactive sessions without a TTY."""

    def __init__(
        self,
        *,
        inputs: Sequence[str | None] = (),
        selects: Sequence[Any] = (),
        texts: Sequence[str | None] = (),
    ) -> None:
        self._inputs = list(inputs)
        self._selects = list(selects)
        self._texts = list(texts)

    def read_input(self, prompt_text: str, *, toolbar_text: str = "") -> str | None:
        return self._inputs.pop(0) if self._inputs else None

    def select(
        self,
        message: str,
        options: Sequence[tuple[Any, str]],
        *,
        default: Any = None,
    ) -> Any:
        return self._selects.pop(0) if self._selects else default

    def prompt_text(self, label: str, *, default: str = "") -> str | None:
        return self._texts.pop(0) if self._texts else default


def _scripted_backend_factory(
    responses: list[str | BaseException],
    captured_requests: list[dict[str, Any]] | None = None,
):
    queue = list(responses)

    def factory(backend: BackendName, model: str, base_url: str) -> OllamaBackend:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path in ("/api/ps", "/api/show"):
                return httpx.Response(404)
            body = json.loads(request.content.decode("utf-8"))
            if captured_requests is not None:
                captured_requests.append(body)
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "model": model,
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": item},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 150,
                        "completion_tokens": 30,
                        "total_tokens": 180,
                    },
                },
            )

        return OllamaBackend(
            model=model,
            base_url=base_url,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    return factory


def _fake_discover(ollama_url: str, vllm_url: str) -> dict[BackendName, BackendStatus]:
    return {
        "ollama": BackendStatus(
            backend="ollama",
            base_url=ollama_url,
            online=True,
            models=[
                ModelInfo(
                    id="qwen2.5-coder:7b",
                    backend="ollama",
                    loaded=True,
                    vram_bytes=int(4.7 * 1024**3),
                    context_length=8192,
                ),
                ModelInfo(
                    id="qwen2.5-coder:3b",
                    backend="ollama",
                    loaded=False,
                    size_bytes=int(2.0 * 1024**3),
                ),
            ],
        ),
        "vllm": BackendStatus(
            backend="vllm",
            base_url=vllm_url,
            online=False,
            models=[],
            error="connection refused",
        ),
    }


def test_interactive_multi_turn_keep_then_commit_stages_only_session_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "demo"
    traces = tmp_path / "traces"
    cfg_path = tmp_path / "config.json"
    _make_repo(
        repo,
        {
            "calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "test_calc.py": "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    )
    # Pre-existing stray untracked file must never be staged or committed.
    (repo / "stray_notes.txt").write_text("personal notes\n", encoding="utf-8")

    captured: list[dict[str, Any]] = []
    responses: list[str | BaseException] = [
        # Turn 1: fix add()
        json.dumps({"action": "read_file", "path": "calc.py"}),
        json.dumps(
            {
                "action": "edit_file",
                "path": "calc.py",
                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
            }
        ),
        json.dumps({"action": "done", "summary": "Fixed add() to sum a and b"}),
        # Turn 2: add sub() helper (follow-up while Turn 1 is still uncommitted)
        json.dumps({"action": "read_file", "path": "calc.py"}),
        json.dumps(
            {
                "action": "edit_file",
                "path": "calc.py",
                "content": (
                    "def add(a: int, b: int) -> int:\n    return a + b\n\n"
                    "def sub(a: int, b: int) -> int:\n    return a - b\n"
                ),
            }
        ),
        json.dumps({"action": "done", "summary": "Added sub() helper to calc.py"}),
        # Commit message generation call (active model)
        json.dumps(
            {
                "subject": "fix: correct add() and add sub() helper",
                "body": "- fixed subtraction bug in add()\n- added sub() helper",
            }
        ),
    ]

    prompter = ScriptedPrompter(
        inputs=[
            "Fix add() in calc.py",
            "Also add a sub() function in calc.py",
            "/exit",
        ],
        selects=[
            "keep",  # Review Turn 1 -> keep uncommitted
            "commit",  # Review Turn 2 -> commit
            "yes",  # Confirm generated commit message
        ],
    )
    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=tmp_path / "sessions",
        config=UserConfig(mode="routed"),
        config_path=cfg_path,
        console=console,
        prompter=prompter,
        backend_factory=_scripted_backend_factory(responses, captured),
        discover_fn=_fake_discover,
        cli_verify_override="pytest -q",
    )
    rc = session.run()
    assert rc == 0
    assert session.config.model == "qwen2.5-coder:7b"

    # Turn 2's first LLM request must include Turn 1's `[Session History]` pinned at Turn 0.
    turn2_first_req = captured[3]
    turn2_user_msg = turn2_first_req["messages"][1]["content"]
    assert "[Session History" in turn2_user_msg
    assert "Fix add() in calc.py" in turn2_user_msg

    # Commit-message generation request must receive BOTH pending turns' instructions
    # plus the cumulative diff against HEAD.
    commit_req = captured[-1]
    commit_user_msg = commit_req["messages"][1]["content"]
    assert "Fix add() in calc.py" in commit_user_msg
    assert "Also add a sub() function in calc.py" in commit_user_msg
    assert "+    return a + b" in commit_user_msg
    assert "+def sub(a: int, b: int) -> int:" in commit_user_msg
    assert session.turns[0].review_decision == "committed"
    assert session.turns[1].review_decision == "committed"

    # Verify git commit succeeded with generated message and ONLY touched calc.py.
    log_msg = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert log_msg == "fix: correct add() and add sub() helper"

    committed = subprocess.run(
        ["git", "show", "--name-only", "--pretty=format:", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert {f for f in committed if f} == {"calc.py"}
    assert (repo / "stray_notes.txt").exists()

    # Trace for Turn 2 must record the CommitEvent.
    records = read_trace(session.turns[1].trace_path)
    commit_events = [r for r in records if isinstance(r, CommitEvent)]
    assert len(commit_events) == 1
    assert commit_events[0].decision == "committed"
    assert commit_events[0].staged_files == ["calc.py"]


def test_failed_second_turn_and_ctrl_c_preserve_first_turn_edits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    responses: list[str | BaseException] = [
        # Turn 1 succeeds and is kept uncommitted.
        json.dumps({"action": "read_file", "path": "mod.py"}),
        json.dumps({"action": "edit_file", "path": "mod.py", "content": "x = 2\n"}),
        json.dumps({"action": "done", "summary": "Updated x to 2"}),
        # Turn 2 edits mod.py then hits KeyboardInterrupt before finishing.
        json.dumps({"action": "read_file", "path": "mod.py"}),
        json.dumps({"action": "edit_file", "path": "mod.py", "content": "x = 999\n"}),
        KeyboardInterrupt(),
    ]

    prompter = ScriptedPrompter(
        inputs=["Change x to 2", "Change x to 999", "/undo", "/exit"],
        selects=["keep"],
    )
    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=tmp_path / "sessions",
        config=UserConfig(mode="direct", edit_strategy="whole_file"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=console,
        prompter=prompter,
        backend_factory=_scripted_backend_factory(responses),
        discover_fn=_fake_discover,
    )
    assert session.run() == 0

    # Turn 2 was cancelled and rolled back to Turn 1's state, then /undo reverted Turn 1 back to 1.
    assert session.turns[1].status == "cancelled"
    assert session.turns[0].review_decision == "reverted"
    assert (repo / "mod.py").read_text(encoding="utf-8") == "x = 1\n"


def test_model_and_settings_menus_persist_user_config(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    cfg_path = tmp_path / "config.json"
    _make_repo(repo, {"a.py": "x = 1\n"})

    prompter = ScriptedPrompter(
        inputs=["/model", "/settings", "/verify pytest -k fast", "/diff", "/trace", "/exit"],
        selects=[
            # /model -> ollama -> qwen2.5-coder:3b
            "ollama",
            "qwen2.5-coder:3b",
            # /settings -> mode -> direct -> done
            "mode",
            "direct",
            "done",
        ],
    )
    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=tmp_path / "traces",
        sessions_dir=tmp_path / "sessions",
        config=UserConfig(),
        config_path=cfg_path,
        persist_config=True,
        console=console,
        prompter=prompter,
        backend_factory=_scripted_backend_factory([]),
        discover_fn=_fake_discover,
    )
    assert session.run() == 0

    saved = load_user_config(cfg_path)
    assert saved.backend == "ollama"
    assert saved.model == "qwen2.5-coder:3b"
    assert saved.mode == "direct"
    assert saved.get_repo_verify_cmd(repo) == (True, "pytest -k fast")


def test_verify_cmd_is_scoped_per_repo_and_does_not_leak(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    cfg_path = tmp_path / "config.json"
    _make_repo(repo_a, {"a.py": "x = 1\n", "test_a.py": "def test_ok(): assert True\n"})
    _make_repo(repo_b, {"main.py": "print('hi')\n"})

    # Session in repo_a auto-detects `pytest -q` and saves `/settings`.
    s_a = InteractiveSession(
        repo_dir=repo_a,
        trace_dir=tmp_path / "traces",
        sessions_dir=tmp_path / "sessions",
        config_path=cfg_path,
        persist_config=True,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(inputs=["/settings", "/exit"], selects=["done"]),
        backend_factory=_scripted_backend_factory([]),
        discover_fn=_fake_discover,
    )
    assert s_a.verify_cmd == "pytest -q"
    assert s_a.run() == 0

    # Session in repo_b (no tests) must NOT inherit repo_a's `pytest -q`.
    s_b = InteractiveSession(
        repo_dir=repo_b,
        trace_dir=tmp_path / "traces",
        sessions_dir=tmp_path / "sessions",
        config_path=cfg_path,
        persist_config=True,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(inputs=["/verify python main.py", "/exit"]),
        backend_factory=_scripted_backend_factory([]),
        discover_fn=_fake_discover,
    )
    assert s_b.verify_cmd is None
    assert s_b.run() == 0

    saved = load_user_config(cfg_path)
    assert saved.get_repo_verify_cmd(repo_b) == (True, "python main.py")
    assert saved.get_repo_verify_cmd(repo_a) == (False, None)


def test_in_repo_trace_dir_survives_rollback_on_failure(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    in_repo_traces = repo / "traces"
    _make_repo(repo, {"mod.py": "x = 1\n"})

    responses: list[str | BaseException] = [
        json.dumps({"action": "read_file", "path": "mod.py"}),
        json.dumps({"action": "edit_file", "path": "mod.py", "content": "x = 2\n"}),
        KeyboardInterrupt(),
    ]
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=in_repo_traces,
        sessions_dir=tmp_path / "sessions",
        config=UserConfig(mode="direct", edit_strategy="whole_file"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(inputs=["Edit mod.py", "/trace", "/exit"]),
        backend_factory=_scripted_backend_factory(responses),
        discover_fn=_fake_discover,
    )
    assert session.run() == 0
    # Failed edit was rolled back, yet the trace file inside `repo/traces` survived!
    assert (repo / "mod.py").read_text(encoding="utf-8") == "x = 1\n"
    assert session.turns[0].trace_path.is_file()
    assert read_trace(session.turns[0].trace_path)


def test_bare_codeit_non_tty_returns_zero_without_blocking() -> None:
    assert main([]) == 0


def test_at_file_completer_and_mention_normalization(tmp_path: Path) -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from codeit.tools.workspace import Workspace
    from codeit.ui.interactive import _InteractiveCompleter, normalize_at_file_mentions

    repo = tmp_path / "repo"
    _make_repo(repo, {"src/app.py": "x = 1\n", "src/utils.py": "y = 2\n", "README.md": "# hi\n"})
    ws = Workspace(repo)

    completer = _InteractiveCompleter(
        file_provider=lambda: ["README.md", "src/app.py", "src/utils.py"]
    )
    event = CompleteEvent()

    # Typing `@ap` mid-prompt completes `@src/app.py` (basename match).
    doc = Document("explain @ap", cursor_position=len("explain @ap"))
    comps = list(completer.get_completions(doc, event))
    assert [c.text for c in comps] == ["@src/app.py"]

    # Typing `/se` at start of line still completes slash commands.
    cmd_doc = Document("/se", cursor_position=3)
    cmd_comps = list(completer.get_completions(cmd_doc, event))
    assert any(c.text == "/settings" for c in cmd_comps)
    assert any(c.text == "/sessions" for c in cmd_comps)

    # Normalizing strips `@` ONLY on real repo files, preserving decorators & emails.
    raw = "Explain @src/app.py and @dataclass (contact dev@example.com) and @missing.py."
    cleaned = normalize_at_file_mentions(raw, ws)
    assert cleaned == (
        "Explain src/app.py and @dataclass (contact dev@example.com) and @missing.py."
    )
