"""Persistent multi-chat session storage and Turn-0 session memory formatting.

Why sessions live under `~/.local/state/codeit/sessions/` rather than inside the
target git repo: storing session JSON files outside the working copy guarantees
that opening, switching, or resuming chats never pollutes `git status`, `search`,
or checkpoint rollbacks in the user's repository.
"""

from __future__ import annotations

import json
import os
import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

DEFAULT_SESSIONS_DIR = Path.home() / ".local" / "state" / "codeit" / "sessions"
DEFAULT_SESSION_HISTORY_CHARS = 1_600


def default_sessions_dir() -> Path:
    """Resolve session dir via `XDG_STATE_HOME` (default: `~/.local/state/codeit/sessions`)."""
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / "codeit" / "sessions"


TurnKind = Literal["edit", "ask"]
ReviewDecision = Literal["committed", "kept", "reverted", "none"]


def _now() -> datetime:
    return datetime.now(UTC)


def new_session_id() -> str:
    """Generate a chronologically sortable, collision-resistant session ID."""
    return f"{_now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def derive_session_title(instruction: str, *, max_len: int = 48) -> str:
    """Derive a compact single-line chat title from the first user prompt."""
    clean = " ".join(instruction.strip().split())
    if not clean:
        return "Untitled"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


class ChatTurn(BaseModel):
    turn_index: int
    kind: TurnKind = "edit"
    instruction: str
    status: str
    summary: str = ""
    trace_path: Path
    files_touched: list[str] = Field(default_factory=list)
    review_decision: ReviewDecision = "none"
    commit_sha: str | None = None
    commit_subject: str | None = None
    timestamp: datetime = Field(default_factory=_now)


class ChatSession(BaseModel):
    session_id: str = Field(default_factory=new_session_id)
    title: str = "Untitled"
    custom_title: bool = False
    repo_dir: str
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    turns: list[ChatTurn] = Field(default_factory=list)
    pending_files: list[str] = Field(default_factory=list)
    stashed_label: str | None = None
    # Per-session verify command override (`has_verify_override=True` distinguishes an
    # explicit `/verify off` (`verify_cmd=None`) from inheriting the repo default).
    has_verify_override: bool = False
    verify_cmd: str | None = None


def format_session_history(
    turns: Sequence[ChatTurn],
    *,
    max_chars: int = DEFAULT_SESSION_HISTORY_CHARS,
) -> str | None:
    """Build a compact Turn-0 `[Session History]` block for follow-up tasks and `/ask`.

    Keeps the summary strictly bounded so follow-up tasks stay well inside the 6GB
    VRAM budget while retaining continuity across both edit and ask turns.
    """
    relevant = [t for t in turns if t.review_decision != "reverted"]
    if not relevant:
        return None

    lines: list[str] = []
    for t in relevant[-6:]:
        files = ", ".join(t.files_touched[:5])
        if len(t.files_touched) > 5:
            files += f" (+{len(t.files_touched) - 5} more)"
        if t.kind == "ask":
            outcome = "answered" if t.status == "ok" else t.status
        else:
            outcome = f"committed {t.commit_sha}" if t.commit_sha else t.review_decision
        summary_clean = " ".join(t.summary.split())
        if len(summary_clean) > 160:
            summary_clean = summary_clean[:157] + "..."
        summary_part = f" — {summary_clean}" if summary_clean else ""
        files_part = f" [files: {files}]" if files else ""
        instr_short = " ".join(t.instruction.split())
        if len(instr_short) > 120:
            instr_short = instr_short[:117] + "..."
        lines.append(
            f"- Turn {t.turn_index} [{t.kind}] ({t.status}, {outcome}): "
            f"{instr_short}{files_part}{summary_part}"
        )

    header = "[Session History — earlier turns in this chat]\n"
    body_lines: list[str] = []
    used = len(header)
    for line in reversed(lines):
        if used + len(line) + 1 > max_chars:
            break
        body_lines.append(line)
        used += len(line) + 1
    if not body_lines:
        return None
    body_lines.reverse()
    return header + "\n".join(body_lines)


class SessionStore:
    """Atomic JSON-file persistence for `ChatSession` records."""

    def __init__(self, sessions_dir: Path | None = None) -> None:
        self.sessions_dir = (sessions_dir or default_sessions_dir()).expanduser()

    def _path_for(self, session_id: str) -> Path:
        # Restrict filenames to safe basename characters so an ID can never escape `sessions_dir`.
        safe_id = Path(session_id).name
        if not safe_id or safe_id in (".", "..") or safe_id != session_id:
            raise ValueError(f"invalid session_id: {session_id!r}")
        return self.sessions_dir / f"{safe_id}.json"

    def save(self, session: ChatSession) -> Path:
        session.updated_at = _now()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for(session.session_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(session.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(target)
        return target

    def load(self, session_id: str) -> ChatSession | None:
        try:
            target = self._path_for(session_id)
        except ValueError:
            return None
        if not target.is_file():
            return None
        try:
            return ChatSession.model_validate_json(target.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return None

    def list_sessions(self, *, repo_dir: Path | None = None) -> list[ChatSession]:
        if not self.sessions_dir.is_dir():
            return []
        target_repo = str(repo_dir.resolve()) if repo_dir is not None else None
        sessions: list[ChatSession] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                sess = ChatSession.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError):
                continue
            if target_repo is not None and sess.repo_dir != target_repo:
                continue
            sessions.append(sess)
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def latest_for_repo(self, repo_dir: Path) -> ChatSession | None:
        sessions = self.list_sessions(repo_dir=repo_dir)
        return sessions[0] if sessions else None

    def delete(self, session_id: str) -> bool:
        try:
            target = self._path_for(session_id)
        except ValueError:
            return False
        if not target.is_file():
            return False
        try:
            target.unlink()
            return True
        except OSError:
            return False
