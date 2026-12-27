"""vLLM backend via its OpenAI-compatible server.

The README names guided JSON / xgrammar. Request field names have moved across
vLLM versions (`guided_json` → `structured_outputs` / `response_format`); we send
`guided_json` in extra body, which current OpenAI-compat servers still accept as
an extension. If a live server rejects it, that failure is traced as data.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from codeit.llm.base import OpenAICompatBackend

DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
DEFAULT_VLLM_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ"


def default_vllm_url() -> str:
    """Resolve the vLLM base URL from `CODEIT_VLLM_URL` or the local default."""
    raw = os.environ.get("CODEIT_VLLM_URL", "").strip()
    return raw.rstrip("/") if raw else DEFAULT_VLLM_URL


def default_vllm_model() -> str:
    """Resolve the vLLM model ID from `CODEIT_VLLM_MODEL` or the local default."""
    raw = os.environ.get("CODEIT_VLLM_MODEL", "").strip()
    return raw or DEFAULT_VLLM_MODEL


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

    def probe_context_length(
        self,
        *,
        timeout_s: float = 2.0,
        allow_warmup: bool = False,
    ) -> tuple[int, str] | None:
        """Read vLLM's pre-allocated `max_model_len` from `GET /v1/models`."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = self._get_client().get(
                f"{self.base_url}/v1/models",
                headers=headers,
                timeout=timeout_s,
            )
            if resp.status_code != 200:
                return None
            data = resp.json().get("data") or []
            if not isinstance(data, list):
                return None
            matched = [
                item for item in data if isinstance(item, dict) and item.get("id") == self.model
            ]
            target = matched[0] if matched else (data[0] if len(data) == 1 else None)
            if isinstance(target, dict):
                max_len = target.get("max_model_len")
                if isinstance(max_len, int) and max_len > 0:
                    return max_len, "vllm_models"
        except Exception:
            pass
        return None
