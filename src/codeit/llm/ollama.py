"""Ollama backend via its OpenAI-compatible endpoint.

Schema goes in `response_format` (json_schema). Native `/api/chat` uses `format`
instead; we stay on the OpenAI path so both backends share one request shape.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from codeit.llm.base import OpenAICompatBackend

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:3b"

_NUM_CTX_RE = re.compile(r"^\s*num_ctx\s+(\d+)\b", re.MULTILINE)


def _ollama_model_matches(entry_name: str, target: str) -> bool:
    if entry_name == target:
        return True
    # Ollama often appends `:latest` when no tag was specified.
    if ":" not in target and entry_name == f"{target}:latest":
        return True
    return False


class OllamaBackend(OpenAICompatBackend):
    name = "ollama"

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url, model, timeout_s=timeout_s, client=client)

    def _apply_schema(self, body: dict[str, Any], schema: dict[str, Any]) -> None:
        # OpenAI-style structured output; Ollama 0.5+ honors this on /v1/chat/completions.
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "action",
                "schema": schema,
            },
        }

    def probe_context_length(self, *, timeout_s: float = 2.0) -> tuple[int, str] | None:
        """Probe Ollama's *runtime* allocated context window (never the training max).

        Why we ignore `model_info["*.context_length"]`: Ollama reports the model's
        theoretical training context (e.g. 32768) in `model_info`, while allocating
        only `num_ctx=4096` by default. Trusting 32768 would silently truncate prompts
        or spill layers to CPU RAM on 6GB VRAM. Instead we read:
          1. Live loaded `context_length` from `GET /api/ps`, or
          2. Explicit Modelfile `num_ctx` in `POST /api/show` `parameters`.
        """
        client = self._get_client()
        try:
            resp = client.get(f"{self.base_url}/api/ps", timeout=timeout_s)
            if resp.status_code == 200:
                models = resp.json().get("models") or []
                for item in models:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or item.get("model") or "")
                    ctx = item.get("context_length")
                    if _ollama_model_matches(name, self.model) and isinstance(ctx, int) and ctx > 0:
                        return ctx, "ollama_ps"
        except Exception:
            pass

        try:
            resp = client.post(
                f"{self.base_url}/api/show",
                json={"name": self.model},
                timeout=timeout_s,
            )
            if resp.status_code == 200:
                params = resp.json().get("parameters") or ""
                if isinstance(params, str):
                    match = _NUM_CTX_RE.search(params)
                    if match:
                        ctx = int(match.group(1))
                        if ctx > 0:
                            return ctx, "ollama_show"
        except Exception:
            pass

        return None
