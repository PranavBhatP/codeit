"""User-level configuration persistence and repo verify-command auto-detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from codeit.actions import EditStrategyName
from codeit.harness.budget import DEFAULT_MAX_EDIT_RETRIES, DEFAULT_MAX_STEPS
from codeit.harness.router import DEFAULT_ROUTER_BACKEND, RouterBackend, RunMode
from codeit.llm.discovery import BackendName
from codeit.llm.ollama import default_ollama_url
from codeit.llm.vllm import default_vllm_url
from codeit.tools.retrieval import RetrievalMode

VerifyMode = Literal["done", "edit"]
DEFAULT_VERIFY_MODE: VerifyMode = "done"

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "codeit" / "config.json"


def default_config_path() -> Path:
    """Resolve user config path via `XDG_CONFIG_HOME` (default: `~/.config/codeit/config.json`).

    Evaluating env vars at call time rather than import time keeps containers able to
    redirect all persistent state into a single mounted volume (e.g. `/state`).
    """
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "codeit" / "config.json"


class UserConfig(BaseModel):
    backend: BackendName = "ollama"
    model: str | None = None
    ollama_url: str = Field(default_factory=default_ollama_url)
    vllm_url: str = Field(default_factory=default_vllm_url)
    mode: RunMode = "routed"
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND
    edit_strategy: EditStrategyName | None = None
    retrieval: RetrievalMode | None = None
    # Keyed by resolved repo path so a verify command (e.g. `pytest -q`) configured
    # or auto-detected in one repository never leaks into another repository.
    repo_verify_cmds: dict[str, str | None] = Field(default_factory=dict)
    verify_on: VerifyMode = DEFAULT_VERIFY_MODE
    constrain: bool = True
    stream: bool = True
    max_steps: int = DEFAULT_MAX_STEPS
    max_edit_retries: int = DEFAULT_MAX_EDIT_RETRIES
    max_context_tokens: int | None = None

    def active_base_url(self) -> str:
        return self.ollama_url if self.backend == "ollama" else self.vllm_url

    def get_repo_verify_cmd(self, repo_dir: Path) -> tuple[bool, str | None]:
        """Return `(has_saved_entry, verify_cmd)` for `repo_dir`."""
        key = str(repo_dir.resolve())
        if key in self.repo_verify_cmds:
            return True, self.repo_verify_cmds[key]
        return False, None

    def set_repo_verify_cmd(self, repo_dir: Path, cmd: str | None) -> None:
        self.repo_verify_cmds[str(repo_dir.resolve())] = cmd


def load_user_config(path: Path | None = None) -> UserConfig:
    """Load saved preferences from disk; return defaults if missing or corrupt."""
    target = path or default_config_path()
    if not target.is_file():
        return UserConfig()
    try:
        raw = target.read_text(encoding="utf-8")
        return UserConfig.model_validate_json(raw)
    except (OSError, ValidationError, ValueError):
        return UserConfig()


def save_user_config(config: UserConfig, path: Path | None = None) -> Path:
    """Atomically save user preferences to disk."""
    target = path or default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(config.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def detect_default_verify_cmd(repo_dir: Path) -> str | None:
    """Suggest a sensible default verification command for a Python repository."""
    if not repo_dir.is_dir():
        return None
    if (repo_dir / "tests").is_dir() or any(repo_dir.glob("test_*.py")):
        return "pytest -q"
    pyproject = repo_dir / "pyproject.toml"
    if pyproject.is_file():
        try:
            text = pyproject.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None
        if "[tool.pytest" in text:
            return "pytest -q"
    return None
