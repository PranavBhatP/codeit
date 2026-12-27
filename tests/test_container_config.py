"""Unit tests for container-friendly env-var overrides, XDG paths, and wheel package data."""

from __future__ import annotations

import tomllib
from pathlib import Path

from rich.console import Console

from codeit.cli import _make_backend, build_parser, default_trace_dir, main
from codeit.eval import discover_tasks
from codeit.harness.config import (
    UserConfig,
    default_config_path,
    load_user_config,
    save_user_config,
)
from codeit.harness.session import SessionStore, default_sessions_dir
from codeit.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    default_ollama_model,
    default_ollama_url,
    default_vllm_model,
    default_vllm_url,
)
from codeit.ui.interactive import (
    InteractiveSession,
    default_history_path,
    default_interactive_trace_dir,
)


class _DummyPrompter:
    def read_input(self, prompt_text: str, *, toolbar_text: str = "") -> str | None:
        return None

    def choose(self, title: str, options, *, default=None):
        return default

    def confirm(self, message: str, *, default: bool = False) -> bool:
        return default

    def ask_text(self, message: str, *, default: str = "") -> str | None:
        return default


def test_backend_env_defaults_and_trailing_slash_normalization(monkeypatch):
    monkeypatch.delenv("CODEIT_OLLAMA_URL", raising=False)
    monkeypatch.delenv("CODEIT_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("CODEIT_VLLM_URL", raising=False)
    monkeypatch.delenv("CODEIT_VLLM_MODEL", raising=False)

    assert default_ollama_url() == DEFAULT_OLLAMA_URL
    assert default_ollama_model() == DEFAULT_OLLAMA_MODEL
    assert default_vllm_url() == DEFAULT_VLLM_URL
    assert default_vllm_model() == DEFAULT_VLLM_MODEL

    monkeypatch.setenv("CODEIT_OLLAMA_URL", "https://demo.trycloudflare.com/")
    monkeypatch.setenv("CODEIT_OLLAMA_MODEL", "qwen2.5-coder:14b")
    monkeypatch.setenv("CODEIT_VLLM_URL", "http://host.docker.internal:8000/")
    monkeypatch.setenv("CODEIT_VLLM_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ")

    assert default_ollama_url() == "https://demo.trycloudflare.com"
    assert default_ollama_model() == "qwen2.5-coder:14b"
    assert default_vllm_url() == "http://host.docker.internal:8000"
    assert default_vllm_model() == "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"


def test_cli_make_backend_prefers_cli_flags_over_env(monkeypatch):
    monkeypatch.setenv("CODEIT_OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("CODEIT_OLLAMA_MODEL", "qwen2.5-coder:7b")

    parser = build_parser()
    from_env = _make_backend(parser.parse_args(["edit", "--backend", "ollama", "hi"]))
    assert from_env.base_url == "http://host.docker.internal:11434"
    assert from_env.model == "qwen2.5-coder:7b"
    from_env.close()

    from_cli = _make_backend(
        parser.parse_args(
            [
                "edit",
                "--backend",
                "ollama",
                "--base-url",
                "http://10.0.0.5:11434",
                "--model",
                "qwen2.5-coder:3b",
                "hi",
            ]
        )
    )
    assert from_cli.base_url == "http://10.0.0.5:11434"
    assert from_cli.model == "qwen2.5-coder:3b"
    from_cli.close()


def test_codeit_trace_dir_env_used_for_edit_and_overridden_by_flag(monkeypatch, tmp_path, capsys):
    env_dir = tmp_path / "env_traces"
    cli_dir = tmp_path / "cli_traces"
    monkeypatch.setenv("CODEIT_TRACE_DIR", str(env_dir))
    assert default_trace_dir() == env_dir

    rc = main(["edit", "--backend", "stub", "check env trace dir"])
    assert rc == 0
    out_path = Path(capsys.readouterr().out.strip())
    assert out_path.parent == env_dir
    assert out_path.is_file()

    rc2 = main(["edit", "--backend", "stub", "--trace-dir", str(cli_dir), "check flag"])
    assert rc2 == 0
    out_path2 = Path(capsys.readouterr().out.strip())
    assert out_path2.parent == cli_dir
    assert out_path2.is_file()


def test_xdg_env_vars_redirect_config_sessions_history_and_traces(monkeypatch, tmp_path):
    cfg_home = tmp_path / "xdg_config"
    state_home = tmp_path / "xdg_state"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    monkeypatch.delenv("CODEIT_TRACE_DIR", raising=False)

    assert default_config_path() == cfg_home / "codeit" / "config.json"
    assert default_sessions_dir() == state_home / "codeit" / "sessions"
    assert default_history_path() == state_home / "codeit" / "history"
    assert default_interactive_trace_dir() == state_home / "codeit" / "traces"

    saved = save_user_config(UserConfig(model="qwen2.5-coder:7b"))
    assert saved == cfg_home / "codeit" / "config.json"
    loaded = load_user_config()
    assert loaded.model == "qwen2.5-coder:7b"

    store = SessionStore()
    assert store.sessions_dir == state_home / "codeit" / "sessions"


def test_interactive_session_env_precedence_does_not_clobber_saved_config(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    save_user_config(
        UserConfig(
            backend="ollama",
            model="saved-model",
            ollama_url="http://saved.local:11434",
        ),
        path=cfg_path,
    )

    monkeypatch.setenv("CODEIT_OLLAMA_URL", "https://tunnel.trycloudflare.com/")
    monkeypatch.setenv("CODEIT_OLLAMA_MODEL", "env-model")

    # Env overrides saved config.json in memory without mutating the file on disk.
    sess = InteractiveSession(
        repo_dir=tmp_path,
        trace_dir=tmp_path / "traces",
        sessions_dir=tmp_path / "sessions",
        config_path=cfg_path,
        console=Console(record=True),
        prompter=_DummyPrompter(),
        discover_fn=lambda o, v: {},
    )
    assert sess.config.ollama_url == "https://tunnel.trycloudflare.com"
    assert sess.config.model == "env-model"
    assert load_user_config(cfg_path).ollama_url == "http://saved.local:11434"
    assert load_user_config(cfg_path).model == "saved-model"

    # Explicit CLI overrides win over env vars.
    sess_cli = InteractiveSession(
        repo_dir=tmp_path,
        trace_dir=tmp_path / "traces",
        sessions_dir=tmp_path / "sessions",
        config_path=cfg_path,
        console=Console(record=True),
        prompter=_DummyPrompter(),
        discover_fn=lambda o, v: {},
        cli_base_url_override="http://cli.local:11434",
        cli_model_override="cli-model",
    )
    assert sess_cli.config.ollama_url == "http://cli.local:11434"
    assert sess_cli.config.model == "cli-model"


def test_pyproject_package_data_covers_all_prompts_and_eval_tasks():
    repo_root = Path(__file__).resolve().parent.parent
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["codeit"]

    pkg_root = repo_root / "src" / "codeit"
    matched: set[Path] = set()
    for pat in patterns:
        matched.update(p.resolve() for p in pkg_root.glob(pat) if p.is_file())

    expected_prompts = {p.resolve() for p in (pkg_root / "prompts").glob("*.txt")}
    expected_fixtures = {
        p.resolve()
        for p in (pkg_root / "eval" / "tasks").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert expected_prompts <= matched
    assert expected_fixtures <= matched
    assert len(discover_tasks()) == 15
