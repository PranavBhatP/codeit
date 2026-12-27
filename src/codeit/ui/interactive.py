"""Inline interactive terminal shell (`codeit` / `codeit chat`).

Built on `prompt_toolkit` + existing `RichLoopUI` so everything stays inline in
normal terminal scrollback (copy-pasteable diffs, clean over SSH/tmux) while
providing arrow-key menus for model discovery, settings, and post-task git review.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from prompt_toolkit import PromptSession
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.shortcuts import choice as pt_choice
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codeit import __version__
from codeit.harness.budget import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    BudgetConfig,
)
from codeit.harness.commit import generate_commit_message
from codeit.harness.config import (
    UserConfig,
    default_config_path,
    detect_default_verify_cmd,
    load_user_config,
    save_user_config,
)
from codeit.harness.context import truncate_head_tail
from codeit.harness.loop import run_model_loop
from codeit.harness.router import ASK_MIN_CONFIDENCE, route_heuristic
from codeit.harness.session import (
    DEFAULT_SESSION_HISTORY_CHARS,
    ChatSession,
    ChatTurn,
    ReviewDecision,
    SessionStore,
    default_sessions_dir,
    derive_session_title,
    format_session_history,
)
from codeit.harness.trace import (
    CommitEvent,
    End,
    Header,
    Step,
    append_commit_event,
    read_trace,
)
from codeit.llm import (
    Backend,
    BackendName,
    BackendStatus,
    OllamaBackend,
    VllmBackend,
    discover_all_backends,
    format_model_choice,
)
from codeit.tools.repo_map import _list_repo_files
from codeit.tools.workspace import PathContainmentError, Workspace, WorkspaceCheckpoint
from codeit.ui.console import RichLoopUI, render_diff_text

T = TypeVar("T")

DEFAULT_HISTORY_PATH = Path.home() / ".local" / "state" / "codeit" / "history"
# Keep interactive traces outside target repositories by default so running `codeit`
# inside an arbitrary git repo never pollutes `search`, diffs, or checkpoint rollbacks.
DEFAULT_INTERACTIVE_TRACE_DIR = Path.home() / ".local" / "state" / "codeit" / "traces"

_UNSET_PATH: object = object()


def _xdg_state_base() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    return Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"


def default_history_path() -> Path:
    """Resolve prompt history path via `XDG_STATE_HOME`."""
    return _xdg_state_base() / "codeit" / "history"


def default_interactive_trace_dir() -> Path:
    """Resolve interactive trace directory via `CODEIT_TRACE_DIR` or `XDG_STATE_HOME`."""
    override = os.environ.get("CODEIT_TRACE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return _xdg_state_base() / "codeit" / "traces"


SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/ask", "Ask a read-only question about the repo or recent changes (no edits)"),
    ("/model", "Pick backend (Ollama/vLLM) and live model"),
    ("/settings", "Configure mode, edit strategy, retrieval, verify, budgets"),
    ("/verify", "Set or disable verification command (e.g. /verify pytest -q | /verify off)"),
    ("/diff", "Show colored diff of uncommitted session changes"),
    ("/commit", "Generate a commit message and commit pending session changes"),
    ("/undo", "Revert the last kept uncommitted task"),
    ("/sessions", "Switch, rename, create, or delete saved chat sessions"),
    ("/new", "Start a fresh chat session (optional title: /new Fix parser)"),
    ("/rename", "Rename the current chat session"),
    ("/history", "Show turns, outcomes, commits, and traces in this chat"),
    ("/trace", "Inspect step telemetry from the last run"),
    ("/repo", "Switch target git repository (e.g. /repo /path/to/repo)"),
    ("/help", "Show interactive command reference"),
    ("/exit", "Exit codeit"),
)

_PT_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "bg:#1e222a #9aa5b1",
        "completion-menu.completion": "bg:#1e222a #d8dee9",
        "completion-menu.completion.current": "bg:#2e8b99 #ffffff bold",
        "completion-menu.meta.completion": "bg:#1e222a #7f8c98",
        "completion-menu.meta.completion.current": "bg:#2e8b99 #eef6f8",
        "frame.border": "#5c6773",
        "selected-option": "ansicyan bold",
    }
)


_AT_TOKEN_RE = re.compile(r"(?:^|(?<=\s))@([^\s@]*)$")
_AT_MENTION_RE = re.compile(r"(^|\s)@([^\s@,;:!?()\[\]{}\"']+)")


def normalize_at_file_mentions(text: str, workspace: Workspace | None) -> str:
    """Strip the leading `@` from `@rel/path` mentions that resolve to existing repo files.

    Why strip `@` before sending to the model: `@file` tab-completion gives users fast
    path autocomplete in the prompt, while stripping `@` on real repo files guarantees
    small 3B–7B models never pass literal `"@tasks.py"` into `read_file` or `edit_file`.
    Decorators (`@dataclass`) and emails (`a@b.com`) are untouched.
    """
    if workspace is None or "@" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        lead, raw_path = match.group(1), match.group(2)
        trimmed = raw_path.rstrip(".")
        trailing = raw_path[len(trimmed) :]
        if not trimmed:
            return match.group(0)
        try:
            resolved = workspace.resolve_path(trimmed)
        except PathContainmentError:
            return match.group(0)
        if resolved.is_file():
            return f"{lead}{trimmed}{trailing}"
        return match.group(0)

    return _AT_MENTION_RE.sub(_replace, text)


class _InteractiveCompleter(Completer):
    """Show live `/` slash-command completions and `@file` repo-path completions."""

    def __init__(self, file_provider: Callable[[], Sequence[str]] | None = None) -> None:
        self._file_provider = file_provider

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        before = document.text_before_cursor
        stripped = before.lstrip()
        if stripped.startswith("/") and " " not in stripped:
            prefix = stripped.lower()
            for cmd, desc in SLASH_COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(
                        cmd,
                        start_position=-len(stripped),
                        display=cmd,
                        display_meta=desc,
                    )
            return

        if self._file_provider is None:
            return
        match = _AT_TOKEN_RE.search(before)
        if not match:
            return
        query = match.group(1).lower()
        replace_len = len(match.group(1)) + 1  # include '@'
        files = list(self._file_provider())
        if not files:
            return

        # Rank prefix matches first, then basename prefix, then substring matches.
        scored: list[tuple[int, str]] = []
        for rel in files:
            low = rel.lower()
            base = Path(rel).name.lower()
            if not query:
                scored.append((0, rel))
            elif low.startswith(query):
                scored.append((0, rel))
            elif base.startswith(query):
                scored.append((1, rel))
            elif query in low:
                scored.append((2, rel))
        scored.sort(key=lambda item: (item[0], item[1]))
        for _, rel in scored[:25]:
            parent = Path(rel).parent.as_posix()
            meta = "" if parent == "." else parent
            yield Completion(
                f"@{rel}",
                start_position=-replace_len,
                display=f"@{rel}",
                display_meta=meta,
            )


class Prompter(Protocol):
    """Abstract terminal input/menu surface so tests can drive the shell without a TTY."""

    def read_input(self, prompt_text: str, *, toolbar_text: str = "") -> str | None: ...

    def select(
        self,
        message: str,
        options: Sequence[tuple[T, str]],
        *,
        default: T | None = None,
    ) -> T | None: ...

    def prompt_text(self, label: str, *, default: str = "") -> str | None: ...


class PromptToolkitPrompter:
    """Inline `prompt_toolkit` implementation (never enters alternate screen)."""

    def __init__(
        self,
        history_path: Path | None | object = _UNSET_PATH,
        file_provider: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        resolved_history: Path | None = (
            default_history_path() if history_path is _UNSET_PATH else history_path  # type: ignore[assignment]
        )
        if resolved_history is not None:
            try:
                resolved_history.parent.mkdir(parents=True, exist_ok=True)
                history = FileHistory(str(resolved_history))
            except OSError:
                history = InMemoryHistory()
        else:
            history = InMemoryHistory()

        self._completer = _InteractiveCompleter(file_provider=file_provider)
        self._session: PromptSession[str] = PromptSession(
            completer=self._completer,
            complete_while_typing=True,
            history=history,
            style=_PT_STYLE,
        )

    def set_file_provider(self, file_provider: Callable[[], Sequence[str]]) -> None:
        self._completer._file_provider = file_provider

    def read_input(self, prompt_text: str, *, toolbar_text: str = "") -> str | None:
        try:
            return self._session.prompt(
                prompt_text,
                bottom_toolbar=toolbar_text if toolbar_text else None,
            )
        except KeyboardInterrupt:
            return ""
        except EOFError:
            return None

    def select(
        self,
        message: str,
        options: Sequence[tuple[T, str]],
        *,
        default: T | None = None,
    ) -> T | None:
        if not options:
            return None
        try:
            return pt_choice(
                message,
                options=list(options),
                default=default,
                symbol="❯",
                show_frame=False,
                style=_PT_STYLE,
                enable_interrupt=True,
            )
        except (KeyboardInterrupt, EOFError):
            return None

    def prompt_text(self, label: str, *, default: str = "") -> str | None:
        try:
            return pt_prompt(label, default=default, style=_PT_STYLE)
        except (KeyboardInterrupt, EOFError):
            return None


# Backwards-compatible alias for Milestone 1 imports.
TurnSummary = ChatTurn

__all_exports_guard__ = (DEFAULT_SESSION_HISTORY_CHARS, ReviewDecision)


def _short_timestamp(dt: object) -> str:
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d %H:%M")  # type: ignore[no-any-return]
    return ""


def _extract_trace_outcome(trace_path: Path) -> tuple[str, str, bool]:
    """Read `(end_status, done_summary, was_read_only)` from a completed JSONL trace."""
    try:
        records = read_trace(trace_path)
    except Exception:
        return "error", "", False
    hdr = next((r for r in records if isinstance(r, Header)), None)
    was_read_only = bool(hdr.config.get("read_only")) if hdr is not None else False
    end = next((r for r in reversed(records) if isinstance(r, End)), None)
    status = end.status if end is not None else "error"
    if end is not None and end.error == "cancelled by user":
        status = "cancelled"
    summary = ""
    for rec in reversed(records):
        if isinstance(rec, Step) and isinstance(rec.parsed_action, dict):
            if rec.parsed_action.get("action") == "done":
                raw_sum = rec.parsed_action.get("summary")
                if isinstance(raw_sum, str) and raw_sum.strip():
                    summary = raw_sum.strip()
                    break
    return status, summary, was_read_only


BackendFactory = Callable[[BackendName, str, str], Backend]
DiscoveryFn = Callable[[str, str], dict[BackendName, BackendStatus]]


def _default_backend_factory(backend: BackendName, model: str, base_url: str) -> Backend:
    if backend == "ollama":
        return OllamaBackend(model=model, base_url=base_url)
    return VllmBackend(model=model, base_url=base_url)


def _default_discover(ollama_url: str, vllm_url: str) -> dict[BackendName, BackendStatus]:
    return discover_all_backends(ollama_url=ollama_url, vllm_url=vllm_url)


class InteractiveSession:
    """Stateful inline interactive controller for `codeit`."""

    def __init__(
        self,
        *,
        repo_dir: Path | None = None,
        trace_dir: Path | None = None,
        sessions_dir: Path | None = None,
        session_store: SessionStore | None = None,
        resume: bool = False,
        persist_sessions: bool = True,
        config: UserConfig | None = None,
        config_path: Path | None = None,
        persist_config: bool = True,
        console: Console | None = None,
        prompter: Prompter | None = None,
        backend_factory: BackendFactory = _default_backend_factory,
        discover_fn: DiscoveryFn = _default_discover,
        cli_backend_override: BackendName | None = None,
        cli_model_override: str | None = None,
        cli_base_url_override: str | None = None,
        cli_verify_override: str | None = None,
    ) -> None:
        self.console = console or Console()
        self.prompter = prompter or PromptToolkitPrompter()
        self.trace_dir = (trace_dir or default_interactive_trace_dir()).expanduser().resolve()
        self.config_path = config_path or default_config_path()
        self.persist_config = persist_config
        self.persist_sessions = persist_sessions
        self.session_store = session_store or SessionStore(sessions_dir or default_sessions_dir())
        self._backend_factory = backend_factory
        self._discover_fn = discover_fn

        loaded_from_disk = config is None
        self.config = config or load_user_config(self.config_path)
        self._cli_model_override = cli_model_override
        if loaded_from_disk:
            # Precedence: CLI flags > environment variables > saved config.json > defaults.
            # Applying env overrides in memory only ensures ephemeral container envs (e.g.
            # a Cloudflare tunnel URL) take effect without overwriting saved preferences.
            env_ollama_url = os.environ.get("CODEIT_OLLAMA_URL", "").strip()
            env_vllm_url = os.environ.get("CODEIT_VLLM_URL", "").strip()
            if env_ollama_url:
                self.config.ollama_url = env_ollama_url.rstrip("/")
            if env_vllm_url:
                self.config.vllm_url = env_vllm_url.rstrip("/")
            target_backend = cli_backend_override or self.config.backend
            if cli_model_override is None:
                env_model_var = (
                    "CODEIT_OLLAMA_MODEL" if target_backend == "ollama" else "CODEIT_VLLM_MODEL"
                )
                env_model = os.environ.get(env_model_var, "").strip()
                if env_model:
                    self.config.model = env_model
                    self._cli_model_override = env_model
        if cli_backend_override is not None:
            self.config.backend = cli_backend_override
        if cli_model_override is not None:
            self.config.model = cli_model_override
        if cli_base_url_override is not None:
            if self.config.backend == "ollama":
                self.config.ollama_url = cli_base_url_override
            else:
                self.config.vllm_url = cli_base_url_override

        self.repo_dir = (repo_dir or Path.cwd()).resolve()
        self.workspace: Workspace | None = self._init_workspace(self.repo_dir)
        self.verify_cmd: str | None = None
        self._auto_detected_verify = False

        set_fp = getattr(self.prompter, "set_file_provider", None)
        if callable(set_fp):
            set_fp(self._list_completion_files)

        self.statuses: dict[BackendName, BackendStatus] = {}
        self._backend: Backend | None = None
        self._backend_key: tuple[BackendName, str, str] | None = None

        self._undo_stack: list[ChatTurn] = []
        self._undo_checkpoints: dict[int, WorkspaceCheckpoint] = {}
        self.session_touched_files: set[str] = set()
        self.session = ChatSession(repo_dir=str(self.repo_dir))
        if resume:
            latest = self.session_store.latest_for_repo(self.repo_dir)
            if latest is not None:
                self._activate_session(latest, announce=False)
        self._resolve_verify_cmd(self.repo_dir, cli_override=cli_verify_override)

    @property
    def turns(self) -> list[ChatTurn]:
        return self.session.turns

    def _save_session(self, *, force: bool = False) -> None:
        if not self.persist_sessions:
            return
        if not force and not self.session.turns and not self.session.custom_title:
            return
        self.session.pending_files = self._pending_session_files()
        try:
            self.session_store.save(self.session)
        except OSError:
            pass

    def _activate_session(self, session: ChatSession, *, announce: bool = True) -> None:
        self.session = session
        self._undo_stack.clear()
        self._undo_checkpoints.clear()
        self.session_touched_files = set(session.pending_files)
        self._resolve_verify_cmd(self.repo_dir)
        if announce:
            verify_note = self.verify_cmd or "off"
            self.console.print(
                f"[green]✓[/green] Active session: [bold]{session.title}[/bold] "
                f"[dim]({len(session.turns)} turn(s) · verify={verify_note} · "
                f"{session.session_id})[/dim]"
            )
            if session.stashed_label:
                self.console.print(
                    f"[dim]  Note: earlier changes were stashed as '{session.stashed_label}' "
                    "(use `git stash list` / `git stash pop` if you want them back).[/dim]"
                )

    def _maybe_auto_title(self, instruction: str) -> None:
        if not self.session.custom_title and self.session.title == "Untitled":
            self.session.title = derive_session_title(instruction)

    def _init_workspace(self, path: Path) -> Workspace | None:
        if not path.is_dir():
            return None
        ws = Workspace(path)
        return ws if ws.is_git_repo() else None

    def _list_completion_files(self) -> list[str]:
        if self.workspace is None:
            return []
        try:
            return [
                p.relative_to(self.workspace.root).as_posix()
                for p in _list_repo_files(self.workspace, max_files=500)
            ]
        except Exception:
            return []

    def _resolve_verify_cmd(
        self,
        repo_dir: Path,
        *,
        cli_override: str | None = None,
    ) -> None:
        """Resolve verify command with precedence: CLI -> session -> repo default -> auto-detect."""
        if cli_override is not None:
            cmd = cli_override.strip() or None
            self.verify_cmd = cmd
            self.session.has_verify_override = True
            self.session.verify_cmd = cmd
            self._auto_detected_verify = False
            return
        if self.session.has_verify_override:
            self.verify_cmd = self.session.verify_cmd
            self._auto_detected_verify = False
            return
        has_saved, saved_cmd = self.config.get_repo_verify_cmd(repo_dir)
        if has_saved:
            self.verify_cmd = saved_cmd
            self._auto_detected_verify = False
            return
        detected = detect_default_verify_cmd(repo_dir)
        self.verify_cmd = detected
        self._auto_detected_verify = detected is not None

    def _trace_ignore_prefixes(self) -> tuple[str, ...]:
        """Relative prefix to ignore if `--trace-dir` was explicitly placed inside `repo_dir`."""
        if self.trace_dir.is_relative_to(self.repo_dir):
            rel = self.trace_dir.relative_to(self.repo_dir).as_posix()
            if rel and rel != ".":
                return (rel,)
        return ()

    def _save_config(self) -> None:
        if self.persist_config and self.config_path is not None:
            try:
                save_user_config(self.config, self.config_path)
            except OSError:
                pass

    def _close_backend(self) -> None:
        if self._backend is not None:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
            self._backend = None
            self._backend_key = None

    def _get_active_backend(self) -> Backend | None:
        if not self.config.model:
            return None
        key = (self.config.backend, self.config.model, self.config.active_base_url())
        if self._backend is None or self._backend_key != key:
            self._close_backend()
            self._backend = self._backend_factory(*key)
            self._backend_key = key
        return self._backend

    def refresh_discovery(self) -> dict[BackendName, BackendStatus]:
        self.statuses = self._discover_fn(self.config.ollama_url, self.config.vllm_url)
        return self.statuses

    def _auto_select_initial_model(self) -> None:
        """Align active backend/model with live servers on startup without breaking overrides."""
        statuses = self.refresh_discovery()
        if self._cli_model_override:
            return

        preferred = statuses.get(self.config.backend)
        if preferred and preferred.online and preferred.models:
            ids = {m.id for m in preferred.models}
            if self.config.model in ids:
                return
            self.config.model = preferred.models[0].id
            return

        other_name: BackendName = "vllm" if self.config.backend == "ollama" else "ollama"
        other = statuses.get(other_name)
        if other and other.online and other.models:
            self.config.backend = other_name
            self.config.model = other.models[0].id

    def _pending_session_files(self) -> list[str]:
        """Return sorted session-touched files that currently have uncommitted git changes."""
        if self.workspace is None or not self.session_touched_files:
            return []
        dirty = {rel for _, rel in self.workspace.status_paths()}
        return sorted(self.session_touched_files & dirty)

    def _rebuild_session_touched_files(self) -> None:
        rebuilt: set[str] = set()
        for turn in self.session.turns:
            if turn.review_decision == "kept":
                rebuilt.update(turn.files_touched)
        for turn in self._undo_stack:
            rebuilt.update(turn.files_touched)
        self.session_touched_files = rebuilt

    def _prompt_label(self) -> str:
        if self.session.title and self.session.title != "Untitled":
            short = self.session.title
            if len(short) > 22:
                short = short[:19].rstrip() + "..."
            return f"codeit [{short}] ❯ "
        return "codeit ❯ "

    def _toolbar_text(self) -> str:
        model_label = f"{self.config.backend}/{self.config.model or '(none)'}"
        repo_part = self.repo_dir.name
        if self.workspace is not None:
            sha = self.workspace.head_sha()
            if sha:
                repo_part = f"{self.repo_dir.name}@{sha}"
        else:
            repo_part = f"{self.repo_dir.name} (not a git repo)"
        verify_part = f"verify: {self.verify_cmd}" if self.verify_cmd else "verify: off"
        session_part = f"chat: {self.session.title}"
        if len(session_part) > 28:
            session_part = session_part[:25].rstrip() + "..."
        parts = [model_label, self.config.mode, verify_part, repo_part, session_part]
        pending = self._pending_session_files()
        if pending:
            parts.append(f"{len(pending)} pending file(s)")
        return "  |  ".join(parts)

    def _print_banner(self) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", justify="right", no_wrap=True)
        grid.add_column(overflow="fold")

        if self.workspace is not None:
            sha = self.workspace.head_sha()
            repo_val = f"{self.repo_dir.name} @ {sha}" if sha else str(self.repo_dir)
            grid.add_row("Repo", Text(repo_val, style="bold"))
        else:
            grid.add_row(
                "Repo",
                Text(f"{self.repo_dir} (not a git repository — use /repo <path>)", style="yellow"),
            )

        status = self.statuses.get(self.config.backend)
        if status and status.online:
            badge = "● online"
            badge_style = "green"
        else:
            badge = "○ offline"
            badge_style = "yellow"
        model_text = Text()
        model_text.append(
            f"{self.config.backend} / {self.config.model or '(select with /model)'}  ",
            style="cyan",
        )
        model_text.append(badge, style=badge_style)
        grid.add_row("Model", model_text)

        verify_label = self.verify_cmd or "off"
        if self._auto_detected_verify and self.verify_cmd:
            verify_label += " (auto-detected)"
        strat_label = self.config.edit_strategy or "auto"
        ret_label = self.config.retrieval or "auto"
        grid.add_row(
            "Config",
            Text(
                f"mode={self.config.mode} · edit={strat_label} · "
                f"retrieval={ret_label} · verify={verify_label}"
            ),
        )
        saved_for_repo = self.session_store.list_sessions(repo_dir=self.repo_dir)
        sess_note = f"{self.session.title} ({len(self.session.turns)} turn(s))"
        if saved_for_repo:
            sess_note += f" · {len(saved_for_repo)} saved — /sessions"
        grid.add_row("Session", Text(sess_note, style="white"))
        grid.add_row(
            "Commands",
            Text(
                "/ask · /model · /settings · /sessions · /new · /history · "
                "/diff · /commit · /undo · /help",
                style="dim",
            ),
        )

        self.console.print(
            Panel(
                grid,
                title=f"[bold cyan]codeit[/bold cyan] [dim]v{__version__} · interactive[/dim]",
                title_align="left",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    def _print_help(self) -> None:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        table.add_column("Command", style="bold white", no_wrap=True)
        table.add_column("Description")
        for cmd, desc in SLASH_COMMANDS:
            table.add_row(cmd, desc)
        table.add_row(
            "<instruction>",
            "Run the agent on a coding task (follow-ups share session context)",
        )
        self.console.print(table)

    def _cmd_model(self) -> None:
        statuses = self.refresh_discovery()
        while True:
            backend_options: list[tuple[str, str]] = []
            for name in ("ollama", "vllm"):
                st = statuses[name]
                if st.online:
                    label = f"{name}  ● online ({len(st.models)} model(s) @ {st.base_url})"
                else:
                    err = st.error or "unreachable"
                    label = f"{name}  ○ offline ({st.base_url} — {err})"
                backend_options.append((name, label))
            backend_options.append(("set_url", "Configure server URL..."))
            backend_options.append(("cancel", "Cancel"))

            chosen_backend = self.prompter.select(
                "Select backend:", backend_options, default=self.config.backend
            )
            if chosen_backend is None or chosen_backend == "cancel":
                return
            if chosen_backend == "set_url":
                target = self.prompter.select(
                    "Which backend URL to update?",
                    [
                        ("ollama", f"ollama ({self.config.ollama_url})"),
                        ("vllm", f"vllm ({self.config.vllm_url})"),
                        ("back", "Back"),
                    ],
                    default=self.config.backend,
                )
                if target in ("ollama", "vllm"):
                    cur = self.config.ollama_url if target == "ollama" else self.config.vllm_url
                    new_url = self.prompter.prompt_text(f"{target} base URL: ", default=cur)
                    if new_url and new_url.strip():
                        if target == "ollama":
                            self.config.ollama_url = new_url.strip().rstrip("/")
                        else:
                            self.config.vllm_url = new_url.strip().rstrip("/")
                        self._close_backend()
                        self._save_config()
                        statuses = self.refresh_discovery()
                continue

            selected_backend: BackendName = "ollama" if chosen_backend == "ollama" else "vllm"
            st = statuses[selected_backend]
            model_options: list[tuple[str, str]] = [
                (m.id, format_model_choice(m)) for m in st.models
            ]
            model_options.append(("__manual__", "Enter model ID manually..."))
            model_options.append(("__back__", "← Back to backends"))

            default_choice = (
                self.config.model
                if self.config.backend == selected_backend
                and any(m.id == self.config.model for m in st.models)
                else (st.models[0].id if st.models else "__manual__")
            )
            chosen_model = self.prompter.select(
                f"Select {selected_backend} model:", model_options, default=default_choice
            )
            if chosen_model is None:
                return
            if chosen_model == "__back__":
                continue
            if chosen_model == "__manual__":
                entered = self.prompter.prompt_text(
                    f"{selected_backend} model ID: ",
                    default=self.config.model or "",
                )
                if not entered or not entered.strip():
                    continue
                chosen_model = entered.strip()

            self.config.backend = selected_backend
            self.config.model = chosen_model
            self._close_backend()
            self._save_config()
            self.console.print(
                "[green]✓[/green] Active model set to "
                f"[cyan]{self.config.backend} / {self.config.model}[/cyan]"
            )
            return

    def _cmd_settings(self) -> None:
        while True:
            ctx_label = (
                f"{self.config.max_context_tokens:,}"
                if self.config.max_context_tokens is not None
                else "auto-probe"
            )
            options: list[tuple[str, str]] = [
                ("mode", f"Execution mode        : {self.config.mode}"),
                ("router", f"Router classifier     : {self.config.router_backend}"),
                ("edit", f"Edit strategy         : {self.config.edit_strategy or 'auto'}"),
                ("retrieval", f"Retrieval backend     : {self.config.retrieval or 'auto'}"),
                ("verify", f"Verify command        : {self.verify_cmd or 'off'}"),
                ("verify_on", f"Verify timing         : {self.config.verify_on}"),
                ("max_steps", f"Max steps per task    : {self.config.max_steps}"),
                ("max_retries", f"Max edit retries      : {self.config.max_edit_retries}"),
                ("max_ctx", f"Context window cap    : {ctx_label}"),
                (
                    "constrain",
                    f"Constrained decoding  : {'on' if self.config.constrain else 'off'}",
                ),
                ("stream", f"Streaming output      : {'on' if self.config.stream else 'off'}"),
                ("done", "Done (save & return)"),
            ]
            choice = self.prompter.select("Configure settings:", options, default="done")
            if choice is None or choice == "done":
                self._save_config()
                return

            if choice == "mode":
                val = self.prompter.select(
                    "Execution mode:",
                    [
                        (
                            "routed",
                            "routed — classify task upfront and pick specialist prompt/preset",
                        ),
                        ("direct", "direct — general-purpose prompt and explicit defaults"),
                    ],
                    default=self.config.mode,
                )
                if val in ("routed", "direct"):
                    self.config.mode = val
            elif choice == "router":
                val = self.prompter.select(
                    "Router classifier (used in routed mode):",
                    [
                        ("heuristic", "heuristic — zero-latency regex/rule classifier (default)"),
                        ("llm", "llm — single pre-Turn-0 LLM classification call"),
                    ],
                    default=self.config.router_backend,
                )
                if val in ("heuristic", "llm"):
                    self.config.router_backend = val
            elif choice == "edit":
                val = self.prompter.select(
                    "Edit strategy:",
                    [
                        ("__auto__", "auto — let router/default decide"),
                        ("search_replace", "search_replace — exact old/new blocks"),
                        ("whole_file", "whole_file — full file rewrite (strong on 3B–7B)"),
                        ("udiff", "udiff — unified diff via git apply"),
                    ],
                    default=self.config.edit_strategy or "__auto__",
                )
                if val == "__auto__":
                    self.config.edit_strategy = None
                elif val in ("search_replace", "whole_file", "udiff"):
                    self.config.edit_strategy = val
            elif choice == "retrieval":
                val = self.prompter.select(
                    "Retrieval backend:",
                    [
                        ("__auto__", "auto — let router/default decide"),
                        ("tree_sitter", "tree_sitter — symbol definitions + references"),
                        ("grep", "grep — plain text search"),
                    ],
                    default=self.config.retrieval or "__auto__",
                )
                if val == "__auto__":
                    self.config.retrieval = None
                elif val in ("tree_sitter", "grep"):
                    self.config.retrieval = val
            elif choice == "verify":
                entered = self.prompter.prompt_text(
                    "Verify command for this chat (blank to disable): ",
                    default=self.verify_cmd or "",
                )
                if entered is not None:
                    self.verify_cmd = entered.strip() or None
                    self._auto_detected_verify = False
                    self.session.has_verify_override = True
                    self.session.verify_cmd = self.verify_cmd
                    self.config.set_repo_verify_cmd(self.repo_dir, self.verify_cmd)
                    self._save_session()
            elif choice == "verify_on":
                val = self.prompter.select(
                    "When to run verification:",
                    [
                        (
                            "done",
                            "done — verify once all edits finish and model emits done (default)",
                        ),
                        ("edit", "edit — verify eagerly after every edit_file"),
                    ],
                    default=self.config.verify_on,
                )
                if val in ("done", "edit"):
                    self.config.verify_on = val
            elif choice == "max_steps":
                entered = self.prompter.prompt_text(
                    "Max steps per task: ", default=str(self.config.max_steps)
                )
                if entered and entered.strip().isdigit() and int(entered.strip()) > 0:
                    self.config.max_steps = int(entered.strip())
            elif choice == "max_retries":
                entered = self.prompter.prompt_text(
                    "Max edit retries per task: ", default=str(self.config.max_edit_retries)
                )
                if entered and entered.strip().isdigit() and int(entered.strip()) >= 0:
                    self.config.max_edit_retries = int(entered.strip())
            elif choice == "max_ctx":
                cur = (
                    ""
                    if self.config.max_context_tokens is None
                    else str(self.config.max_context_tokens)
                )
                entered = self.prompter.prompt_text(
                    "Max context tokens (blank for auto-probe): ", default=cur
                )
                if entered is not None:
                    raw = entered.strip()
                    if not raw:
                        self.config.max_context_tokens = None
                    elif raw.isdigit() and int(raw) >= 512:
                        self.config.max_context_tokens = int(raw)
                    else:
                        self.console.print(
                            "[yellow]Ignored: enter a number >= 512 or blank for auto.[/yellow]"
                        )
            elif choice == "constrain":
                self.config.constrain = not self.config.constrain
            elif choice == "stream":
                self.config.stream = not self.config.stream

            self._save_config()

    def _cmd_verify(self, arg: str) -> None:
        cleaned = arg.strip()
        if not cleaned:
            cur = self.verify_cmd or "off"
            self.console.print(
                f"Verify command: [cyan]{cur}[/cyan] (usage: /verify pytest -q | /verify off)"
            )
            return
        if cleaned.lower() in ("off", "none", "disable"):
            self.verify_cmd = None
            self._auto_detected_verify = False
            self.session.has_verify_override = True
            self.session.verify_cmd = None
            self.config.set_repo_verify_cmd(self.repo_dir, None)
            self._save_config()
            self._save_session()
            self.console.print("[green]✓[/green] Verification disabled for this chat.")
            return
        self.verify_cmd = cleaned
        self._auto_detected_verify = False
        self.session.has_verify_override = True
        self.session.verify_cmd = cleaned
        self.config.set_repo_verify_cmd(self.repo_dir, cleaned)
        self._save_config()
        self._save_session()
        self.console.print(f"[green]✓[/green] Verification command set to [cyan]{cleaned}[/cyan]")

    def _cmd_diff(self) -> None:
        if self.workspace is None:
            self.console.print("[yellow]No active git repository.[/yellow]")
            return
        pending = self._pending_session_files()
        if pending:
            diff_text = self.workspace.diff_paths_against_head(pending)
            title = f"Session Diff ({len(pending)} file(s))"
        else:
            diff_text = self.workspace.diff()
            title = "Working Tree Diff"
        if not diff_text.strip():
            self.console.print("[dim]No uncommitted changes.[/dim]")
            return
        self.console.print(
            Panel(
                render_diff_text(diff_text, max_lines=200),
                title=title,
                title_align="left",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    def _cmd_undo(self) -> None:
        if self.workspace is None:
            self.console.print("[yellow]No active git repository.[/yellow]")
            return
        if not self._undo_stack:
            self.console.print(
                "[dim]Nothing to undo (no kept uncommitted turns with a live checkpoint "
                "in this session).[/dim]"
            )
            return
        last_turn = self._undo_stack.pop()
        cp = self._undo_checkpoints.pop(last_turn.turn_index, None)
        if cp is None:
            self.console.print("[yellow]Cannot undo: checkpoint missing for last turn.[/yellow]")
            return
        self.workspace.restore_checkpoint(
            cp,
            preserve_prefixes=self._trace_ignore_prefixes(),
        )
        last_turn.review_decision = "reverted"
        self._rebuild_session_touched_files()
        self._save_session()
        reverted_files = ", ".join(last_turn.files_touched) or "no files"
        self.console.print(
            f"[green]✓[/green] Reverted Turn {last_turn.turn_index} ({reverted_files})."
        )

    def _cmd_trace(self) -> None:
        if not self.turns:
            self.console.print("[dim]No runs yet in this session.[/dim]")
            return
        last = self.turns[-1]
        try:
            records = read_trace(last.trace_path)
        except Exception as exc:
            self.console.print(f"[red]Failed to read trace: {exc}[/red]")
            return
        steps = [r for r in records if isinstance(r, Step)]
        table = Table(
            title=f"Turn {last.turn_index} Trace ({last.trace_path.name})",
            box=box.SIMPLE,
            header_style="bold cyan",
        )
        table.add_column("#", justify="right", style="dim")
        table.add_column("Action")
        table.add_column("OK", justify="center")
        table.add_column("Prompt tok", justify="right")
        table.add_column("Cached", justify="right")
        table.add_column("TTFT", justify="right")
        table.add_column("Decode tok/s", justify="right")
        for s in steps:
            act = (
                str(s.parsed_action.get("action"))
                if isinstance(s.parsed_action, dict) and s.parsed_action.get("action")
                else "parse_error"
            )
            ok_str = "[green]✓[/green]" if (s.tool_result and s.tool_result.ok) else "[red]✗[/red]"
            ttft = f"{s.ttft_s:.2f}s" if s.ttft_s is not None else "-"
            tps = f"{s.decode_tok_s:.1f}" if s.decode_tok_s is not None else "-"
            ptok = f"{s.prompt_tokens:,}" if s.prompt_tokens is not None else "-"
            ctok = f"{s.cached_tokens:,}" if s.cached_tokens is not None else "-"
            table.add_row(str(s.step + 1), act, ok_str, ptok, ctok, ttft, tps)
        self.console.print(table)

    def _guard_session_switch(self, action_desc: str) -> bool:
        """Protect pending uncommitted changes before switching chats or repos."""
        pending = self._pending_session_files()
        if not pending or self.workspace is None:
            return True

        choice = self.prompter.select(
            f"Current chat has {len(pending)} uncommitted session file(s) before {action_desc}:",
            [
                ("commit", f"Commit {len(pending)} pending file(s) first"),
                ("stash", f"Stash {len(pending)} pending file(s) for this chat"),
                ("keep", "Keep dirty working tree & switch anyway"),
                ("cancel", "Cancel"),
            ],
            default="commit",
        )
        if choice is None or choice == "cancel":
            return False
        if choice == "commit":
            last_trace = self.turns[-1].trace_path if self.turns else None
            committed, _, _ = self._run_commit_flow(
                instruction=self._pending_instructions(),
                trace_path=last_trace,
            )
            return committed
        if choice == "stash":
            label = f"codeit:{self.session.session_id} {self.session.title}"
            ok, detail = self.workspace.stash_paths(label, paths=pending)
            if not ok:
                self.console.print(f"[red]Git stash failed:[/red] {detail}")
                return False
            self.session.stashed_label = label
            self.session_touched_files.clear()
            self._undo_stack.clear()
            self._undo_checkpoints.clear()
            self._save_session(force=bool(self.session.turns or self.session.custom_title))
            self.console.print(f"[green]✓ Stashed[/green] [dim]{detail}[/dim]")
            return True
        # `keep`: persist current session with its pending_files intact and switch.
        self._save_session()
        return True

    def _cmd_new(self, arg: str = "") -> None:
        if not self._guard_session_switch("starting a new chat"):
            return
        self._save_session()
        title = arg.strip()
        fresh = ChatSession(
            repo_dir=str(self.repo_dir),
            title=title or "Untitled",
            custom_title=bool(title),
        )
        self._activate_session(fresh, announce=False)
        if fresh.custom_title:
            self._save_session(force=True)
        self.console.print(
            f"[green]✓[/green] Started new chat: [bold]{fresh.title}[/bold] "
            f"[dim]({fresh.session_id})[/dim]"
        )

    def _cmd_rename(self, arg: str = "") -> None:
        new_title = arg.strip()
        if not new_title:
            entered = self.prompter.prompt_text("New session title: ", default=self.session.title)
            if not entered or not entered.strip():
                return
            new_title = entered.strip()
        self.session.title = new_title
        self.session.custom_title = True
        self._save_session(force=True)
        self.console.print(f"[green]✓[/green] Renamed chat to [bold]{new_title}[/bold]")

    def _cmd_history(self) -> None:
        if not self.turns:
            self.console.print(
                f"[dim]No turns yet in chat '{self.session.title}' "
                f"({self.session.session_id}).[/dim]"
            )
            return
        table = Table(
            title=f"Chat History — {self.session.title} ({self.session.session_id})",
            box=box.SIMPLE,
            header_style="bold cyan",
        )
        table.add_column("#", justify="right", style="dim")
        table.add_column("Kind", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Outcome", no_wrap=True)
        table.add_column("Prompt", overflow="fold")
        table.add_column("Trace", style="dim", no_wrap=True)
        for t in self.turns:
            kind_str = "[cyan]ask[/cyan]" if t.kind == "ask" else "[magenta]edit[/magenta]"
            status_str = (
                f"[green]{t.status}[/green]" if t.status == "ok" else f"[yellow]{t.status}[/yellow]"
            )
            if t.kind == "ask":
                outcome = "answered" if t.status == "ok" else t.status
            elif t.commit_sha:
                outcome = f"commit {t.commit_sha}"
            else:
                outcome = t.review_decision
            prompt_short = " ".join(t.instruction.split())
            if len(prompt_short) > 68:
                prompt_short = prompt_short[:65] + "..."
            table.add_row(
                str(t.turn_index),
                kind_str,
                status_str,
                outcome,
                prompt_short,
                t.trace_path.name,
            )
        self.console.print(table)

    def _cmd_sessions(self) -> None:
        while True:
            self._save_session()
            saved = self.session_store.list_sessions(repo_dir=self.repo_dir)
            options: list[tuple[str, str]] = []
            for s in saved:
                is_active = s.session_id == self.session.session_id
                dot = "●" if is_active else "○"
                meta: list[str] = [f"{len(s.turns)} turn(s)"]
                stamp = _short_timestamp(s.updated_at)
                if stamp:
                    meta.append(stamp)
                if s.pending_files:
                    meta.append(f"{len(s.pending_files)} pending")
                if is_active:
                    meta.append("active")
                options.append((f"switch:{s.session_id}", f"{dot} {s.title}  [{' · '.join(meta)}]"))
            options.append(("__new__", "+ New chat session..."))
            options.append(("__rename__", "Rename current chat..."))
            if saved:
                options.append(("__delete__", "Delete a saved chat..."))
            options.append(("__cancel__", "Cancel"))

            default_val = (
                f"switch:{self.session.session_id}"
                if any(s.session_id == self.session.session_id for s in saved)
                else "__cancel__"
            )
            picked = self.prompter.select("Chat sessions:", options, default=default_val)
            if picked is None or picked == "__cancel__":
                return
            if picked == "__new__":
                entered = self.prompter.prompt_text("New chat title (blank for auto): ", default="")
                if entered is not None:
                    self._cmd_new(entered)
                return
            if picked == "__rename__":
                self._cmd_rename("")
                continue
            if picked == "__delete__":
                del_opts: list[tuple[str, str]] = [
                    (
                        s.session_id,
                        f"{s.title} ({len(s.turns)} turn(s) · {s.session_id})",
                    )
                    for s in saved
                ]
                del_opts.append(("__back__", "← Back"))
                target_id = self.prompter.select("Delete which chat?", del_opts, default="__back__")
                if target_id and target_id != "__back__":
                    self.session_store.delete(target_id)
                    self.console.print(f"[green]✓[/green] Deleted session [dim]{target_id}[/dim].")
                    if target_id == self.session.session_id:
                        fresh = ChatSession(repo_dir=str(self.repo_dir))
                        self._activate_session(fresh, announce=True)
                continue
            if picked.startswith("switch:"):
                target_id = picked.removeprefix("switch:")
                if target_id == self.session.session_id:
                    self.console.print("[dim]Already in this chat session.[/dim]")
                    return
                if not self._guard_session_switch("switching chats"):
                    return
                loaded = self.session_store.load(target_id)
                if loaded is None:
                    self.console.print(f"[red]Could not load session:[/red] {target_id}")
                    continue
                self._activate_session(loaded, announce=True)
                return

    def _cmd_repo(self, arg: str) -> None:
        raw = arg.strip()
        if not raw:
            entered = self.prompter.prompt_text(
                "Target git repo path: ", default=str(self.repo_dir)
            )
            if not entered or not entered.strip():
                return
            raw = entered.strip()
        candidate = Path(raw).expanduser().resolve()
        ws = self._init_workspace(candidate)
        if ws is None:
            self.console.print(f"[red]Not a valid git repository:[/red] {candidate}")
            return
        if not self._guard_session_switch("switching repositories"):
            return
        self._save_session()
        self.repo_dir = candidate
        self.workspace = ws
        self._resolve_verify_cmd(self.repo_dir)
        self._activate_session(ChatSession(repo_dir=str(self.repo_dir)), announce=False)
        self.console.print(f"[green]✓[/green] Switched repository to [bold]{self.repo_dir}[/bold]")

    def _pending_instructions(self, current_turn: ChatTurn | None = None) -> str:
        """Combine instructions from all uncommitted kept edit turns (plus `current_turn`)."""
        turns: list[ChatTurn] = [
            t for t in self.session.turns if t.kind == "edit" and t.review_decision == "kept"
        ]
        if current_turn is not None and current_turn not in turns:
            turns.append(current_turn)
        instructions = [t.instruction.strip() for t in turns if t.instruction.strip()]
        if not instructions:
            return "Interactive session changes"
        if len(instructions) == 1:
            return instructions[0]
        return "\n".join(f"{i}. {text}" for i, text in enumerate(instructions, start=1))

    def _run_commit_flow(
        self,
        *,
        instruction: str,
        trace_path: Path | None,
    ) -> tuple[bool, str | None, str | None]:
        """Generate a commit message with the active model, confirm, and commit session files."""
        if self.workspace is None:
            self.console.print("[yellow]No active git repository.[/yellow]")
            return False, None, None

        pending = self._pending_session_files()
        if not pending:
            self.console.print("[dim]No pending session-modified files to commit.[/dim]")
            return False, None, None

        backend = self._get_active_backend()
        if backend is None:
            self.console.print("[yellow]No active model selected (use /model first).[/yellow]")
            return False, None, None

        diff_text = self.workspace.diff_paths_against_head(pending)
        diff_stat = self.workspace.diff_stat_paths_against_head(pending)
        if not diff_text.strip():
            self.console.print("[dim]No diff against HEAD for session-modified files.[/dim]")
            return False, None, None

        while True:
            if self.console.is_terminal:
                with self.console.status(
                    f"  Drafting commit message with {self.config.backend}/{self.config.model}...",
                    spinner="dots",
                ):
                    gen = generate_commit_message(
                        backend,
                        diff_text=diff_text,
                        diff_stat=diff_stat,
                        instruction=instruction,
                        constrain=self.config.constrain,
                    )
            else:
                gen = generate_commit_message(
                    backend,
                    diff_text=diff_text,
                    diff_stat=diff_stat,
                    instruction=instruction,
                    constrain=self.config.constrain,
                )

            if not gen.ok or gen.message is None:
                self.console.print(
                    f"[yellow]Could not generate commit message:[/yellow] {gen.error}"
                )
                fallback_choice = self.prompter.select(
                    "Commit options:",
                    [
                        ("manual", "Write commit message manually"),
                        ("no", "Keep uncommitted"),
                    ],
                    default="manual",
                )
                if fallback_choice != "manual":
                    if trace_path is not None:
                        append_commit_event(
                            trace_path,
                            CommitEvent(
                                prompt_version=gen.prompt_version,
                                model=gen.model,
                                prompt_tokens=gen.prompt_tokens,
                                completion_tokens=gen.completion_tokens,
                                wall_time_s=gen.wall_time_s,
                                decision="error",
                                staged_files=pending,
                            ),
                        )
                    return False, None, None
                manual_msg = self.prompter.prompt_text("Commit message: ", default="")
                if not manual_msg or not manual_msg.strip():
                    return False, None, None
                final_text = manual_msg.strip()
                generated_subject = None
                edited = True
            else:
                proposed = gen.message.format()
                generated_subject = proposed.splitlines()[0]
                preview = Text()
                preview.append(proposed, style="bold white")
                preview.append("\n\nFiles to stage ", style="dim")
                preview.append(f"({len(pending)}): ", style="cyan")
                preview.append(", ".join(pending), style="dim")
                self.console.print(
                    Panel(
                        preview,
                        title="[bold green]Proposed Commit[/bold green]",
                        title_align="left",
                        border_style="green",
                        box=box.ROUNDED,
                        padding=(0, 1),
                    )
                )

                confirm = self.prompter.select(
                    "Commit these changes?",
                    [
                        ("yes", "Yes — commit with this message"),
                        ("edit", "Edit commit message"),
                        ("regen", "Regenerate commit message"),
                        ("no", "No — keep uncommitted"),
                    ],
                    default="yes",
                )
                if confirm == "regen":
                    continue
                if confirm is None or confirm == "no":
                    if trace_path is not None:
                        append_commit_event(
                            trace_path,
                            CommitEvent(
                                prompt_version=gen.prompt_version,
                                model=gen.model,
                                prompt_tokens=gen.prompt_tokens,
                                completion_tokens=gen.completion_tokens,
                                wall_time_s=gen.wall_time_s,
                                generated_subject=generated_subject,
                                decision="rejected",
                                staged_files=pending,
                            ),
                        )
                    return False, None, None
                if confirm == "edit":
                    edited_subj = self.prompter.prompt_text(
                        "Commit subject: ", default=generated_subject
                    )
                    if not edited_subj or not edited_subj.strip():
                        return False, None, None
                    orig_body = "\n".join(proposed.splitlines()[1:]).strip()
                    final_text = (
                        f"{edited_subj.strip()}\n\n{orig_body}"
                        if orig_body
                        else edited_subj.strip()
                    )
                    edited = True
                else:
                    final_text = proposed
                    edited = False

            ok, sha_or_err = self.workspace.stage_and_commit(final_text, paths=pending)
            final_subject = final_text.splitlines()[0].strip()
            if not ok:
                self.console.print(f"[red]Git commit failed:[/red] {sha_or_err}")
                if trace_path is not None:
                    append_commit_event(
                        trace_path,
                        CommitEvent(
                            prompt_version=gen.prompt_version,
                            model=gen.model,
                            prompt_tokens=gen.prompt_tokens,
                            completion_tokens=gen.completion_tokens,
                            wall_time_s=gen.wall_time_s,
                            generated_subject=generated_subject,
                            final_subject=final_subject,
                            decision="error",
                            staged_files=pending,
                        ),
                    )
                return False, None, None

            if trace_path is not None:
                append_commit_event(
                    trace_path,
                    CommitEvent(
                        prompt_version=gen.prompt_version,
                        model=gen.model,
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                        wall_time_s=gen.wall_time_s,
                        generated_subject=generated_subject,
                        final_subject=final_subject,
                        decision="edited_and_committed" if edited else "committed",
                        commit_sha=sha_or_err,
                        staged_files=pending,
                    ),
                )
            for turn in self.session.turns:
                if turn.kind == "edit" and turn.review_decision == "kept":
                    turn.review_decision = "committed"
                    turn.commit_sha = sha_or_err
                    turn.commit_subject = final_subject
            self.session_touched_files.clear()
            self._undo_stack.clear()
            self._undo_checkpoints.clear()
            self.session.pending_files = []
            self._save_session()
            self.console.print(
                f"[green]✓ Committed[/green] [bold cyan]{sha_or_err}[/bold cyan] {final_subject}"
            )
            return True, sha_or_err, final_subject

    def _post_task_review(
        self,
        turn: ChatTurn,
        checkpoint_before: WorkspaceCheckpoint,
    ) -> None:
        if self.workspace is None:
            return
        task_diff = self.workspace.diff_from_checkpoint(checkpoint_before)
        if task_diff.strip():
            self.console.print(
                Panel(
                    render_diff_text(task_diff, max_lines=32),
                    title=(
                        f"[bold]Review Changes — Turn {turn.turn_index}[/bold] "
                        f"[dim]({len(turn.files_touched)} file(s))[/dim]"
                    ),
                    title_align="left",
                    border_style="cyan",
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )

        pending_files = self._pending_session_files()
        prior_kept = sum(
            1 for t in self.session.turns if t.kind == "edit" and t.review_decision == "kept"
        )
        total_pending_turns = prior_kept + 1
        if total_pending_turns > 1:
            commit_label = (
                f"Commit all pending changes ({len(pending_files)} file(s), "
                f"{total_pending_turns} turns)"
            )
            diff_label = "View full pending diff (all uncommitted turns)"
        else:
            commit_label = "Commit changes (generate commit message)"
            diff_label = "View full diff"

        while True:
            decision = self.prompter.select(
                "Review task changes:",
                [
                    ("commit", commit_label),
                    ("keep", "Keep uncommitted & continue chatting"),
                    ("diff", diff_label),
                    ("revert", "Revert this task's changes"),
                ],
                default="commit",
            )
            if decision == "diff":
                full_diff = (
                    self.workspace.diff_paths_against_head(pending_files)
                    if total_pending_turns > 1 and pending_files
                    else self.workspace.diff_from_checkpoint(checkpoint_before)
                )
                if full_diff.strip():
                    self.console.print(render_diff_text(full_diff, max_lines=500))
                else:
                    self.console.print("[dim]Diff is empty.[/dim]")
                continue

            if decision == "revert":
                self.workspace.restore_checkpoint(
                    checkpoint_before,
                    preserve_prefixes=self._trace_ignore_prefixes(),
                )
                turn.review_decision = "reverted"
                self._rebuild_session_touched_files()
                self._save_session()
                self.console.print(f"[yellow]↺ Reverted Turn {turn.turn_index} changes.[/yellow]")
                return

            if decision == "commit":
                committed, sha, subj = self._run_commit_flow(
                    instruction=self._pending_instructions(current_turn=turn),
                    trace_path=turn.trace_path,
                )
                if committed:
                    turn.review_decision = "committed"
                    turn.commit_sha = sha
                    turn.commit_subject = subj
                    self._save_session()
                    return
                # User declined commit inside confirmation menu -> keep uncommitted.
                turn.review_decision = "kept"
                self._undo_stack.append(turn)
                self._undo_checkpoints[turn.turn_index] = checkpoint_before
                self._rebuild_session_touched_files()
                self._save_session()
                n_pending = len(self._pending_session_files())
                self.console.print(
                    f"[dim]Changes kept uncommitted ({n_pending} pending file(s) · "
                    "/commit or /undo anytime).[/dim]"
                )
                return

            # Default (`keep` or Ctrl-C on review menu): keep changes uncommitted.
            turn.review_decision = "kept"
            self._undo_stack.append(turn)
            self._undo_checkpoints[turn.turn_index] = checkpoint_before
            self._rebuild_session_touched_files()
            self._save_session()
            n_pending = len(self._pending_session_files())
            self.console.print(
                f"[dim]Changes kept uncommitted ({n_pending} pending file(s) · "
                "/commit or /undo anytime).[/dim]"
            )
            return

    def _build_ask_context(self) -> str | None:
        """Assemble compact Turn-0 history + pending diff context for read-only `/ask`."""
        parts: list[str] = []
        history = format_session_history(self.turns)
        if history:
            parts.append(history)
        if self.workspace is not None:
            pending = self._pending_session_files()
            if pending:
                diff_text = self.workspace.diff_paths_against_head(pending)
                if diff_text.strip():
                    snippet = truncate_head_tail(diff_text.strip(), max_chars=900)
                    parts.append(f"[Current Uncommitted Session Diff]\n{snippet}")
        return "\n\n".join(parts) if parts else None

    def _warm_backend_if_cold(self, backend: Backend) -> None:
        """Show a brief spinner when preloading a cold Ollama model before Turn 0."""
        if self.config.max_context_tokens is not None or self.config.backend != "ollama":
            return
        probe = getattr(backend, "probe_context_length", None)
        if not callable(probe):
            return
        # Quick non-warming check first: if already loaded or Modelfile has num_ctx, return fast.
        if probe(allow_warmup=False) is not None:
            return
        if self.console.is_terminal:
            with self.console.status(
                f"  Loading {self.config.backend}/{self.config.model} & probing context window...",
                spinner="dots",
            ):
                probe(allow_warmup=True)
        else:
            probe(allow_warmup=True)

    def _cmd_ask(self, arg: str) -> None:
        question = arg.strip()
        if not question:
            entered = self.prompter.prompt_text("Ask (read-only): ", default="")
            if not entered or not entered.strip():
                return
            question = entered.strip()

        if self.workspace is None:
            self.console.print(
                "[yellow]Not inside a git repository. Use /repo <path> first.[/yellow]"
            )
            return
        backend = self._get_active_backend()
        if backend is None:
            self.console.print("[yellow]No model selected. Opening /model...[/yellow]")
            self._cmd_model()
            backend = self._get_active_backend()
            if backend is None:
                return

        question = normalize_at_file_mentions(question, self.workspace)
        budget = BudgetConfig(
            max_steps=self.config.max_steps,
            max_edit_retries=self.config.max_edit_retries,
            max_context_tokens=self.config.max_context_tokens or DEFAULT_MAX_CONTEXT_TOKENS,
        )
        self._warm_backend_if_cold(backend)
        turn_index = len(self.turns) + 1
        ask_context = self._build_ask_context()
        sink = RichLoopUI(console=self.console)

        trace_path = run_model_loop(
            question,
            self.trace_dir,
            backend,
            repo_dir=self.repo_dir,
            retrieval=self.config.retrieval,
            constrain=self.config.constrain,
            stream=self.config.stream,
            auto_context_limit=(self.config.max_context_tokens is None),
            sink=sink,
            max_steps=self.config.max_steps,
            budget=budget,
            read_only=True,
            session_context=ask_context,
            config_extra={
                "interactive": True,
                "session_id": self.session.session_id,
                "session_turn": turn_index,
                "turn_kind": "ask",
            },
        )

        status, answer, _ = _extract_trace_outcome(trace_path)
        turn = ChatTurn(
            turn_index=turn_index,
            kind="ask",
            instruction=question,
            status=status,
            summary=answer,
            trace_path=trace_path,
            review_decision="none",
        )
        self.turns.append(turn)
        self._maybe_auto_title(question)
        self._save_session()

        self._render_ask_answer(status, answer, already_rendered=sink.answer_rendered)

    def _render_ask_answer(
        self,
        status: str,
        answer: str,
        *,
        already_rendered: bool = False,
    ) -> None:
        if already_rendered:
            return
        if status == "ok" and answer:
            self.console.print(
                Panel(
                    Markdown(answer),
                    title="[bold cyan]Answer[/bold cyan]",
                    title_align="left",
                    border_style="cyan",
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )
        elif status == "ok":
            self.console.print("[dim]Question completed without an answer summary.[/dim]")

    def _run_instruction(self, instruction: str) -> None:
        if self.workspace is None:
            self.console.print(
                "[yellow]Not inside a git repository. Use /repo <path> first.[/yellow]"
            )
            return
        instruction = normalize_at_file_mentions(instruction, self.workspace)
        backend = self._get_active_backend()
        if backend is None:
            self.console.print("[yellow]No model selected. Opening /model...[/yellow]")
            self._cmd_model()
            backend = self._get_active_backend()
            if backend is None:
                return

        # Pre-check zero-latency heuristic routing for `ask` so auto-routed questions
        # also receive `[Current Uncommitted Session Diff]` without creating a needless checkpoint.
        pre_routed_ask = False
        if self.config.mode == "routed" and self.config.router_backend == "heuristic":
            decision = route_heuristic(instruction)
            pre_routed_ask = decision.profile == "ask" and decision.confidence >= ASK_MIN_CONFIDENCE

        checkpoint = None if pre_routed_ask else self.workspace.create_checkpoint()
        verify_argv = shlex.split(self.verify_cmd) if self.verify_cmd else None
        budget = BudgetConfig(
            max_steps=self.config.max_steps,
            max_edit_retries=self.config.max_edit_retries,
            max_context_tokens=self.config.max_context_tokens or DEFAULT_MAX_CONTEXT_TOKENS,
        )
        self._warm_backend_if_cold(backend)
        session_context = (
            self._build_ask_context() if pre_routed_ask else format_session_history(self.turns)
        )
        turn_index = len(self.turns) + 1
        sink = RichLoopUI(console=self.console)

        trace_path = run_model_loop(
            instruction,
            self.trace_dir,
            backend,
            repo_dir=self.repo_dir,
            mode=self.config.mode,
            router_backend=self.config.router_backend,
            edit_strategy=self.config.edit_strategy,
            retrieval=self.config.retrieval,
            verify_argv=verify_argv,
            verify_on=self.config.verify_on,
            constrain=self.config.constrain,
            stream=self.config.stream,
            auto_context_limit=(self.config.max_context_tokens is None),
            sink=sink,
            max_steps=self.config.max_steps,
            budget=budget,
            require_clean=False,
            revert_on_failure=True,
            checkpoint=checkpoint,
            session_context=session_context,
            config_extra={
                "interactive": True,
                "session_id": self.session.session_id,
                "session_turn": turn_index,
                "turn_kind": "ask" if pre_routed_ask else "edit",
            },
        )

        status, summary, was_read_only = _extract_trace_outcome(trace_path)
        if was_read_only:
            turn = ChatTurn(
                turn_index=turn_index,
                kind="ask",
                instruction=instruction,
                status=status,
                summary=summary,
                trace_path=trace_path,
                review_decision="none",
            )
            self.turns.append(turn)
            self._maybe_auto_title(instruction)
            self._save_session()
            self._render_ask_answer(status, summary, already_rendered=sink.answer_rendered)
            return

        assert checkpoint is not None
        task_files = self.workspace.changed_files_since(
            checkpoint,
            ignore_prefixes=self._trace_ignore_prefixes(),
        )
        turn = ChatTurn(
            turn_index=turn_index,
            kind="edit",
            instruction=instruction,
            status=status,
            summary=summary,
            trace_path=trace_path,
            files_touched=task_files,
            review_decision="none" if status == "ok" else "reverted",
        )
        self.turns.append(turn)
        self._maybe_auto_title(instruction)

        if status == "ok" and task_files:
            # Temporarily include this task's files so `_run_commit_flow` sees them
            # immediately if the user chooses Commit in the review menu.
            self.session_touched_files.update(task_files)
            self._post_task_review(turn, checkpoint)
        elif status == "ok":
            self._save_session()
            self.console.print("[dim]Task finished with no file changes.[/dim]")
        else:
            self._save_session()

    def handle_line(self, raw_line: str) -> bool:
        """Process one user input line. Returns `False` when the user asks to exit."""
        line = raw_line.strip()
        if not line:
            return True

        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            cmd = cmd.lower()
            if cmd in ("/exit", "/quit", "/q"):
                return False
            if cmd == "/help":
                self._print_help()
            elif cmd == "/ask":
                self._cmd_ask(arg)
            elif cmd == "/model":
                self._cmd_model()
            elif cmd == "/settings":
                self._cmd_settings()
            elif cmd == "/verify":
                self._cmd_verify(arg)
            elif cmd == "/diff":
                self._cmd_diff()
            elif cmd == "/commit":
                last_trace = self.turns[-1].trace_path if self.turns else None
                self._run_commit_flow(
                    instruction=self._pending_instructions(),
                    trace_path=last_trace,
                )
            elif cmd == "/undo":
                self._cmd_undo()
            elif cmd == "/sessions":
                self._cmd_sessions()
            elif cmd == "/new":
                self._cmd_new(arg)
            elif cmd == "/rename":
                self._cmd_rename(arg)
            elif cmd == "/history":
                self._cmd_history()
            elif cmd == "/trace":
                self._cmd_trace()
            elif cmd == "/repo":
                self._cmd_repo(arg)
            else:
                self.console.print(
                    f"[yellow]Unknown command:[/yellow] {cmd} (type [bold]/help[/bold] for options)"
                )
            return True

        self._run_instruction(line)
        return True

    def run(self) -> int:
        """Start the interactive REPL loop until `/exit` or Ctrl-D."""
        try:
            self._auto_select_initial_model()
            self._print_banner()
            while True:
                line = self.prompter.read_input(
                    self._prompt_label(), toolbar_text=self._toolbar_text()
                )
                if line is None:
                    break
                if not self.handle_line(line):
                    break
        finally:
            self._save_session()
            self._close_backend()
        return 0


def run_interactive_session(
    *,
    repo_dir: Path | None = None,
    trace_dir: Path | None = None,
    sessions_dir: Path | None = None,
    resume: bool = False,
    backend: BackendName | None = None,
    model: str | None = None,
    base_url: str | None = None,
    verify_cmd: str | None = None,
    console: Console | None = None,
    prompter: Prompter | None = None,
) -> int:
    session = InteractiveSession(
        repo_dir=repo_dir,
        trace_dir=trace_dir or default_interactive_trace_dir(),
        sessions_dir=sessions_dir or default_sessions_dir(),
        resume=resume,
        console=console,
        prompter=prompter,
        cli_backend_override=backend,
        cli_model_override=model,
        cli_base_url_override=base_url,
        cli_verify_override=verify_cmd,
    )
    return session.run()
