"""vLLM backend via its OpenAI-compatible server.

The README names guided JSON / xgrammar. Request field names have moved across
vLLM versions (`guided_json` → `structured_outputs` / `response_format`); we send
`guided_json` in extra body, which current OpenAI-compat servers still accept as
an extension. If a live server rejects it, that failure is traced as data.
"""

from __future__ import annotations

from typing import Any

import httpx

from codeit.llm.base import OpenAICompatBackend

DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
DEFAULT_VLLM_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ"


class VllmBackend(OpenAICompatBackend):
    name = "vllm"

    def __init__(
        self,
        model: str = DEFAULT_VLLM_MODEL,
        *,
        base_url: str = DEFAULT_VLLM_URL,
        api_key: str = "not-needed",
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url, model, api_key=api_key, timeout_s=timeout_s, client=client)

    def _apply_schema(self, body: dict[str, Any], schema: dict[str, Any]) -> None:
        # vLLM picks this up from the OpenAI-compat extra body; not a standard
        # OpenAI field, which is exactly why the backends are separate classes.
        body["guided_json"] = schema
