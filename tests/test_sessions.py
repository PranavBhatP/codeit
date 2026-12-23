"""Offline unit tests for Milestone 2: persistent multi-chat sessions and read-only `/ask`."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from codeit.actions import (
    EditFileSearchReplace,
    EditFileWholeFile,
    RunCommand,
    action_json_schema,
    parse_action,
)
from codeit.cli import build_parser
from codeit.harness.config import UserConfig
from codeit.harness.session import (
    ChatSession,
    ChatTurn,
    SessionStore,
    format_session_history,
)
from codeit.harness.trace import Header, read_trace
from codeit.llm import BackendName, BackendStatus, ModelInfo, OllamaBackend
from codeit.tools import Workspace, dispatch_action
from codeit.ui.interactive import InteractiveSession


def _make_repo(repo: Path, files: dict[str, str]) -> Workspace:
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
    return Workspace(repo)


class ScriptedPrompter:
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
    responses: list[str],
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
            content = queue.pop(0)
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "model": model,
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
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
            models=[ModelInfo(id="qwen2.5-coder:7b", backend="ollama", loaded=True)],
        ),
        "vllm": BackendStatus(backend="vllm", base_url=vllm_url, online=False, models=[]),
    }


def test_session_store_roundtrip_filtering_delete_and_corrupt_tolerance(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    repo_a = (tmp_path / "repo_a").resolve()
    repo_b = (tmp_path / "repo_b").resolve()
    repo_a.mkdir()
    repo_b.mkdir()

    s1 = ChatSession(
        session_id="20261220-010000-aaaaaa",
        title="Fix parser",
        custom_title=True,
        repo_dir=str(repo_a),
        turns=[
            ChatTurn(
                turn_index=1,
                kind="edit",
                instruction="Fix parse_line",
                status="ok",
                summary="Handled ms suffix",
                trace_path=tmp_path / "t1.jsonl",
                files_touched=["parser.py"],
                review_decision="kept",
            )
        ],
        pending_files=["parser.py"],
    )
    s2 = ChatSession(
        session_id="20261220-020000-bbbbbb",
        title="Repo B chat",
        custom_title=True,
        repo_dir=str(repo_b),
    )
    store.save(s1)
    store.save(s2)

    # Corrupt file in sessions dir must be skipped silently without breaking listing.
    (tmp_path / "sessions" / "broken.json").write_text("{not valid json", encoding="utf-8")

    loaded = store.load(s1.session_id)
    assert loaded is not None
    assert loaded.title == "Fix parser"
    assert loaded.turns[0].trace_path == tmp_path / "t1.jsonl"
    assert loaded.pending_files == ["parser.py"]

    a_sessions = store.list_sessions(repo_dir=repo_a)
    assert [s.session_id for s in a_sessions] == [s1.session_id]
    assert store.latest_for_repo(repo_b) is not None
    assert store.latest_for_repo(repo_b).session_id == s2.session_id  # type: ignore[union-attr]

    # Traversal session IDs are rejected cleanly.
    assert store.load("../escape") is None
    with pytest.raises(ValueError):
        store.save(ChatSession(session_id="../escape", repo_dir=str(repo_a)))

    assert store.delete(s1.session_id) is True
    assert store.load(s1.session_id) is None
    assert store.delete("does-not-exist") is False


def test_format_session_history_formats_edit_and_ask_and_caps_chars(tmp_path: Path) -> None:
    turns = [
        ChatTurn(
            turn_index=1,
            kind="edit",
            instruction="Fix bug in calc.py",
            status="ok",
            summary="Fixed off-by-one",
            trace_path=tmp_path / "t1.jsonl",
            files_touched=["calc.py"],
            review_decision="kept",
        ),
        ChatTurn(
            turn_index=2,
            kind="edit",
            instruction="Reverted attempt",
            status="ok",
            summary="Reverted",
            trace_path=tmp_path / "t2.jsonl",
            files_touched=["calc.py"],
            review_decision="reverted",
        ),
        ChatTurn(
            turn_index=3,
            kind="ask",
            instruction="Why did add() fail?",
            status="ok",
            summary="It used subtraction instead of addition.",
            trace_path=tmp_path / "t3.jsonl",
            review_decision="none",
        ),
    ]
    rendered = format_session_history(turns)
    assert rendered is not None
    assert "Turn 1 [edit]" in rendered
    assert "Turn 2" not in rendered
    assert "Turn 3 [ask] (ok, answered)" in rendered

    capped = format_session_history(turns, max_chars=220)
    assert capped is not None
    assert len(capped) <= 220


def test_read_only_schema_parser_and_dispatch_block_mutations(tmp_path: Path) -> None:
    schema = action_json_schema(read_only=True)
    schema_text = json.dumps(schema)
    assert '"read_file"' in schema_text
    assert '"search"' in schema_text
    assert '"done"' in schema_text
    assert '"edit_file"' not in schema_text
    assert '"run_command"' not in schema_text

    # Unconstrained fallback parser must also reject edit_file / run_command in read_only mode.
    act_edit, path_edit = parse_action(
        json.dumps({"action": "edit_file", "path": "a.py", "old_string": "1", "new_string": "2"}),
        schema_constrained=False,
        read_only=True,
    )
    assert act_edit is None
    assert path_edit == "failed"

    act_cmd, _ = parse_action(
        json.dumps({"action": "run_command", "argv": ["ls"]}),
        schema_constrained=False,
        read_only=True,
    )
    assert act_cmd is None

    # Defense-in-depth: dispatch_action refuses mutations even if handed an edit/command Action.
    ws = _make_repo(tmp_path / "repo", {"a.py": "x = 1\n"})
    r1 = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="a.py", old_string="x = 1", new_string="x = 2"
        ),
        read_only=True,
    )
    r2 = dispatch_action(
        ws,
        EditFileWholeFile(action="edit_file", path="a.py", content="x = 9\n"),
        read_only=True,
    )
    r3 = dispatch_action(
        ws,
        RunCommand(action="run_command", argv=["python", "-c", "print(1)"]),
        read_only=True,
    )
    assert not r1.ok and "read-only" in r1.output
    assert not r2.ok and "read-only" in r2.output
    assert not r3.ok and "read-only" in r3.output
    assert (ws.root / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_ask_mode_blocks_edits_unconstrained_and_sees_pending_diff(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    sessions_dir = tmp_path / "sessions"
    _make_repo(repo, {"calc.py": "def add(a, b):\n    return a - b\n"})

    captured: list[dict[str, Any]] = []
    responses = [
        # Turn 1 (edit): fix add() and keep uncommitted
        json.dumps({"action": "read_file", "path": "calc.py"}),
        json.dumps(
            {
                "action": "edit_file",
                "path": "calc.py",
                "content": "def add(a, b):\n    return a + b\n",
            }
        ),
        json.dumps({"action": "done", "summary": "Changed subtraction to addition in add()"}),
        # Turn 2 (/ask, unconstrained): Stage 1 tries edit_file (rejected!), reads, emits done;
        # Stage 2 synthesizes free-form Markdown answer with schema=None.
        json.dumps({"action": "edit_file", "path": "calc.py", "content": "CORRUPTED = 1\n"}),
        json.dumps({"action": "read_file", "path": "calc.py"}),
        json.dumps({"action": "done", "summary": "ready to answer"}),
        "calc.py line 2 was changed from `a - b` to `a + b` so `add()` sums inputs.",
    ]

    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=sessions_dir,
        config=UserConfig(mode="direct", edit_strategy="whole_file", constrain=False),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=console,
        prompter=ScriptedPrompter(
            inputs=[
                "Fix add() in calc.py",
                "/ask Why did you change calc.py?",
                "/history",
                "/exit",
            ],
            selects=["keep"],
        ),
        backend_factory=_scripted_backend_factory(responses, captured),
        discover_fn=_fake_discover,
    )
    assert session.run() == 0

    # File must still hold Turn 1's valid edit — never CORRUPTED by /ask!
    assert (repo / "calc.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert len(session.turns) == 2
    assert session.turns[1].kind == "ask"
    assert session.turns[1].status == "ok"

    # Turn 2's Turn-0 user message must include both session history and uncommitted diff!
    ask_req_user = captured[3]["messages"][1]["content"]
    assert "[Session History" in ask_req_user
    assert "[Current Uncommitted Session Diff]" in ask_req_user
    assert "+    return a + b" in ask_req_user

    # Trace header for /ask must record read_only=True and session_id.
    ask_records = read_trace(session.turns[1].trace_path)
    hdr = next(r for r in ask_records if isinstance(r, Header))
    assert hdr.config["read_only"] is True
    assert hdr.config["session_id"] == session.session.session_id
    assert hdr.config["turn_kind"] == "ask"

    rendered = console.export_text()
    assert "✓ Answered" in rendered
    assert "calc.py line 2 was changed" in rendered


def test_persistent_session_resume_and_commit_across_restart(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    sessions_dir = tmp_path / "sessions"
    _make_repo(repo, {"mod.py": "VAL = 1\n"})
    (repo / "stray.txt").write_text("do not stage\n", encoding="utf-8")

    # Process 1: edit mod.py, keep uncommitted, exit.
    s1 = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=sessions_dir,
        config=UserConfig(mode="direct", edit_strategy="whole_file"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(inputs=["Update VAL to 42 in mod.py", "/exit"], selects=["keep"]),
        backend_factory=_scripted_backend_factory(
            [
                json.dumps({"action": "read_file", "path": "mod.py"}),
                json.dumps({"action": "edit_file", "path": "mod.py", "content": "VAL = 42\n"}),
                json.dumps({"action": "done", "summary": "Updated VAL to 42"}),
            ]
        ),
        discover_fn=_fake_discover,
    )
    assert s1.run() == 0
    saved_id = s1.session.session_id
    assert s1.session.title.startswith("Update VAL to 42")

    # Process 2: launch with resume=True and commit the kept changes from Process 1!
    s2 = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=sessions_dir,
        resume=True,
        config=UserConfig(mode="direct", edit_strategy="whole_file"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(inputs=["/commit", "/exit"], selects=["yes"]),
        backend_factory=_scripted_backend_factory(
            [json.dumps({"subject": "feat: update VAL to 42", "body": None})]
        ),
        discover_fn=_fake_discover,
    )
    assert s2.run() == 0
    assert s2.session.session_id == saved_id
    assert s2.turns[0].review_decision == "committed"
    assert s2.session.pending_files == []

    log_subj = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert log_subj == "feat: update VAL to 42"
    assert (repo / "stray.txt").exists()


def test_multi_chat_switch_dirty_guard_stash_rename_and_delete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    sessions_dir = tmp_path / "sessions"
    _make_repo(repo, {"app.py": "x = 1\n"})
    (repo / "stray.txt").write_text("unrelated\n", encoding="utf-8")

    # Chat A makes an edit and keeps it uncommitted.
    # Then:
    # 1. `/new Chat B` -> dirty guard -> `cancel` (stays in Chat A)
    # 2. `/new Chat B` -> dirty guard -> `stash` (stashes app.py, switches to Chat B)
    # 3. `/rename Renamed B`
    # 4. `/sessions` -> switch back to Chat A (done dynamically via direct call after run)
    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=sessions_dir,
        config=UserConfig(mode="direct", edit_strategy="whole_file"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=console,
        prompter=ScriptedPrompter(
            inputs=[
                "Set x = 2 in app.py",
                "/new Chat B",
                "/new Chat B",
                "/rename Renamed B",
                "/exit",
            ],
            selects=[
                "keep",  # Review Turn 1 -> keep uncommitted
                "cancel",  # First /new -> cancel dirty guard
                "stash",  # Second /new -> stash pending session file
            ],
        ),
        backend_factory=_scripted_backend_factory(
            [
                json.dumps({"action": "read_file", "path": "app.py"}),
                json.dumps({"action": "edit_file", "path": "app.py", "content": "x = 2\n"}),
                json.dumps({"action": "done", "summary": "Set x = 2"}),
            ]
        ),
        discover_fn=_fake_discover,
    )
    assert session.run() == 0

    # Working tree app.py was stashed back to x = 1, stray.txt remained untouched.
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert (repo / "stray.txt").read_text(encoding="utf-8") == "unrelated\n"
    assert session.session.title == "Renamed B"

    store = SessionStore(sessions_dir)
    saved = store.list_sessions(repo_dir=repo)
    assert len(saved) == 2
    titles = {s.title for s in saved}
    assert "Renamed B" in titles
    chat_a = next(s for s in saved if s.title != "Renamed B")
    chat_b = next(s for s in saved if s.title == "Renamed B")
    assert chat_a.stashed_label is not None

    # Use `/sessions` menu to switch from Chat B back to Chat A, then delete Chat B.
    session.prompter = ScriptedPrompter(
        inputs=["/sessions", "/sessions", "/exit"],
        selects=[
            f"switch:{chat_a.session_id}",  # First /sessions -> switch to Chat A
            "__delete__",  # Second /sessions -> delete menu
            chat_b.session_id,  # Delete Chat B
            "__cancel__",  # Exit /sessions menu
        ],
    )
    assert session.run() == 0
    assert session.session.session_id == chat_a.session_id
    assert len(store.list_sessions(repo_dir=repo)) == 1


def test_cli_chat_parser_supports_sessions_dir_and_resume() -> None:
    parser = build_parser()
    args = parser.parse_args(["chat", "--sessions-dir", "/tmp/s", "--resume"])
    assert args.command == "chat"
    assert args.sessions_dir == Path("/tmp/s")
    assert args.resume is True


def test_verify_cmd_is_remembered_per_chat_session(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sessions_dir = tmp_path / "sessions"
    cfg_path = tmp_path / "config.json"
    _make_repo(repo, {"a.py": "x = 1\n", "b.py": "y = 2\n"})

    # Create Chat A with verify=`python a.py`, then Chat B with verify=`off`.
    s = InteractiveSession(
        repo_dir=repo,
        trace_dir=tmp_path / "traces",
        sessions_dir=sessions_dir,
        config_path=cfg_path,
        persist_config=True,
        console=Console(record=True, force_terminal=False, width=100),
        prompter=ScriptedPrompter(
            inputs=[
                "/rename Chat A",
                "/verify python a.py",
                "/new Chat B",
                "/verify off",
                "/exit",
            ]
        ),
        backend_factory=_scripted_backend_factory([]),
        discover_fn=_fake_discover,
    )
    assert s.run() == 0
    assert s.session.title == "Chat B"
    assert s.verify_cmd is None

    store = SessionStore(sessions_dir)
    saved = {sess.title: sess for sess in store.list_sessions(repo_dir=repo)}
    assert saved["Chat A"].has_verify_override is True
    assert saved["Chat A"].verify_cmd == "python a.py"
    assert saved["Chat B"].has_verify_override is True
    assert saved["Chat B"].verify_cmd is None

    # Switch back to Chat A via `/sessions` -> restores `python a.py` (not Chat B's `off`)!
    s.prompter = ScriptedPrompter(
        inputs=["/sessions", "/exit"],
        selects=[f"switch:{saved['Chat A'].session_id}"],
    )
    assert s.run() == 0
    assert s.session.title == "Chat A"
    assert s.verify_cmd == "python a.py"

    # Switch back to Chat B via `/sessions` -> restores `off` (explicit None)!
    s.prompter = ScriptedPrompter(
        inputs=["/sessions", "/exit"],
        selects=[f"switch:{saved['Chat B'].session_id}"],
    )
    assert s.run() == 0
    assert s.session.title == "Chat B"
    assert s.verify_cmd is None


def test_ask_two_stage_synthesis_and_truncated_parse_error_recovery(tmp_path: Path) -> None:
    from codeit.harness.loop import run_model_loop

    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"mod.py": "def f():\n    return 1\n"})

    captured: list[dict[str, Any]] = []
    # Stage 1:
    # - Step 0 hits max_tokens mid-JSON with 1200 chars of repetition
    # - Step 1 recovers with `done`
    # Stage 2:
    # - Step 2 synthesizes free-form Markdown answer with schema=None
    step_responses = [
        ("length", '{"action":"done","summary":"' + ("blah " * 240)),
        ("stop", json.dumps({"action": "done", "summary": "ready to answer"})),
        ("stop", "`f()` in `mod.py` returns `1`."),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/api/ps", "/api/show"):
            return httpx.Response(404)
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        finish_reason, content = step_responses.pop(0)
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    backend = OllamaBackend(
        model="qwen2.5-coder:7b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        trace_path = run_model_loop(
            "What does f() return?",
            traces,
            backend,
            repo_dir=repo,
            read_only=True,
        )
    finally:
        backend.close()

    assert len(captured) == 3
    # Stage 1 Step 0: constrained JSON, deterministic temperature=0.0, no frequency_penalty.
    assert "response_format" in captured[0]
    assert captured[0]["temperature"] == 0.0
    assert "frequency_penalty" not in captured[0]

    # Stage 1 Step 1 (recovery after truncated parse_error):
    # - bumps to recovery sampling
    # - caps the bad Step 0 assistant content instead of feeding 1200 chars back
    # - tells the model it hit max_tokens
    assert captured[1]["temperature"] == 0.25
    assert captured[1]["frequency_penalty"] == 0.25
    prev_assistant = captured[1]["messages"][2]["content"]
    prev_obs = captured[1]["messages"][3]["content"]
    assert "[truncated malformed output]" in prev_assistant
    assert len(prev_assistant) < 220
    assert "hit max_tokens" in prev_obs

    # Stage 2 Step 2: unconstrained Markdown synthesis (no response_format, temp=0.2).
    assert "response_format" not in captured[2]
    assert captured[2]["temperature"] == 0.2
    records = read_trace(trace_path)
    assert records[-1].status == "ok"  # type: ignore[union-attr]


def test_ask_synthesizes_answer_if_stage1_oscillates_after_reading(tmp_path: Path) -> None:
    from codeit.harness.loop import run_model_loop

    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    _make_repo(repo, {"main.py": "def run():\n    return 42\n"})

    # Stage 1 reads main.py, then oscillates search -> search -> search -> search (halts),
    # and hands off cleanly to Stage 2 unconstrained answer synthesis!
    responses = [
        json.dumps({"action": "read_file", "path": "main.py"}),
        json.dumps({"action": "search", "query": "run", "path": "main.py"}),
        json.dumps({"action": "search", "query": "main", "path": "main.py"}),
        json.dumps({"action": "search", "query": "run", "path": "main.py"}),
        json.dumps({"action": "search", "query": "main", "path": "main.py"}),
        "`main.py` defines `run()`, which returns `42`.",
    ]
    captured: list[dict[str, Any]] = []
    backend = _scripted_backend_factory(responses, captured)(
        "ollama", "qwen2.5-coder:7b", "http://127.0.0.1:11434"
    )
    try:
        trace_path = run_model_loop(
            "What does main.py do?",
            traces,
            backend,
            repo_dir=repo,
            read_only=True,
        )
    finally:
        backend.close()

    assert len(captured) == 6
    assert "response_format" not in captured[-1]
    records = read_trace(trace_path)
    assert records[-1].status == "ok"  # type: ignore[union-attr]
    last_step = records[-2]
    assert last_step.parsed_action["summary"] == "`main.py` defines `run()`, which returns `42`."  # type: ignore[union-attr]


def test_interactive_auto_routes_question_without_slash_ask_into_two_stage_pipeline(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    sessions_dir = tmp_path / "sessions"
    _make_repo(repo, {"main.py": "def greet():\n    return 'hello'\n"})

    captured: list[dict[str, Any]] = []
    responses = [
        json.dumps({"action": "read_file", "path": "main.py"}),
        json.dumps({"action": "done", "summary": "ready to answer"}),
        "`main.py` defines `greet()`, which returns `'hello'`.",
    ]
    console = Console(record=True, force_terminal=False, width=100)
    session = InteractiveSession(
        repo_dir=repo,
        trace_dir=traces,
        sessions_dir=sessions_dir,
        config=UserConfig(mode="routed"),
        config_path=tmp_path / "cfg.json",
        persist_config=False,
        console=console,
        prompter=ScriptedPrompter(inputs=["can you explain what is happening in main.py", "/exit"]),
        backend_factory=_scripted_backend_factory(responses, captured),
        discover_fn=_fake_discover,
        cli_verify_override="pytest -q",
    )
    assert session.run() == 0

    # Auto-routed into two-stage read-only pipeline even without `/ask` and with verify set!
    assert len(session.turns) == 1
    assert session.turns[0].kind == "ask"
    assert session.turns[0].status == "ok"
    assert "response_format" in captured[0]  # Stage 1 constrained read-only schema
    assert '"edit_file"' not in json.dumps(captured[0]["response_format"])
    assert "response_format" not in captured[2]  # Stage 2 unconstrained Markdown

    hdr = next(r for r in read_trace(session.turns[0].trace_path) if isinstance(r, Header))
    assert hdr.config["mode"] == "routed"
    assert hdr.config["route_profile"] == "ask"
    assert hdr.config["read_only"] is True
    assert "verify_argv" not in hdr.config

    rendered = console.export_text()
    assert "routed -> ask" in rendered
    assert "[read-only]" in rendered
    assert "✓ Answered" in rendered
    assert "greet()" in rendered
