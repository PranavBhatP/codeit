"""Ollama backend via its OpenAI-compatible endpoint.

Schema goes in `response_format` (json_schema). Native `/api/chat` uses `format`
instead; we stay on the OpenAI path so both backends share one request shape.
"""

from __future__ import annotations

from typing import Any

import httpx

from codeit.llm.base import OpenAICompatBackend

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:3b"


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
