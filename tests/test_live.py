"""Live exit-criteria checks. Skipped unless a server is up and `-m live` is passed."""

from __future__ import annotations

import os

import httpx
import pytest

from codeit.actions import action_json_schema, parse_action
from codeit.llm import OllamaBackend, VllmBackend

# Per-action user prompts — exit criteria: each type round-trips through the parser.
_PROMPTS = {
    "read_file": 'Emit a read_file action for path "example.py" with start_line 1 and end_line 20.',
    "search": 'Emit a search action with query "TODO" and path "src".',
    "edit_file": (
        'Emit an edit_file action for "example.py" replacing old_string "foo" '
        'with new_string "bar".'
    ),
    "run_command": 'Emit a run_command action with argv ["pytest", "-q"].',
    "done": 'Emit a done action with summary "task complete".',
}


def _server_up(base_url: str) -> bool:
    try:
        # Ollama: /api/tags; vLLM OpenAI: /v1/models — try both cheaply.
        with httpx.Client(timeout=2.0) as client:
            for path in ("/api/tags", "/v1/models"):
                try:
                    r = client.get(f"{base_url.rstrip('/')}{path}")
                    if r.status_code < 500:
                        return True
                except httpx.HTTPError:
                    continue
    except httpx.HTTPError:
        return False
    return False


def _system() -> str:
    from codeit.prompts import load_prompt

    return load_prompt("system_v1")


@pytest.fixture(scope="module")
def ollama_backend():
    base = os.environ.get("CODEIT_OLLAMA_URL", "http://127.0.0.1:11434")
    if not _server_up(base):
        pytest.skip(f"Ollama not reachable at {base}")
    model = os.environ.get("CODEIT_OLLAMA_MODEL", "qwen2.5-coder:3b")
    backend = OllamaBackend(model=model, base_url=base, timeout_s=180.0)
    yield backend
    backend.close()


@pytest.fixture(scope="module")
def vllm_backend():
    base = os.environ.get("CODEIT_VLLM_URL", "http://127.0.0.1:8000")
    if not _server_up(base):
        pytest.skip(f"vLLM not reachable at {base}")
    model = os.environ.get("CODEIT_VLLM_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ")
    backend = VllmBackend(model=model, base_url=base, timeout_s=180.0)
    yield backend
    backend.close()


def _assert_action(backend, action_name: str) -> None:
    messages = [
        {"role": "system", "content": _system()},
        {"role": "user", "content": _PROMPTS[action_name]},
    ]
    completion = backend.complete(messages, schema=action_json_schema(), temperature=0.0)
    assert completion.ok, completion.error
    action, path = parse_action(completion.text or "", schema_constrained=True)
    assert action is not None, f"parse failed ({path}): {completion.text!r}"
    assert action.action == action_name
    assert path in ("constrained", "fallback")


@pytest.mark.live
@pytest.mark.parametrize("action_name", list(_PROMPTS))
def test_ollama_emits_each_action(ollama_backend, action_name):
    _assert_action(ollama_backend, action_name)


@pytest.mark.live
@pytest.mark.parametrize("action_name", list(_PROMPTS))
def test_vllm_emits_each_action(vllm_backend, action_name):
    _assert_action(vllm_backend, action_name)
