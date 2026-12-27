"""Ollama backend via its OpenAI-compatible endpoint.

Schema goes in `response_format` (json_schema). Native `/api/chat` uses `format`
instead; we stay on the OpenAI path so both backends share one request shape.
"""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

from codeit.llm.base import OpenAICompatBackend

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:3b"


def default_ollama_url() -> str:
    """Resolve the Ollama base URL from `CODEIT_OLLAMA_URL` or the local default."""
    raw = os.environ.get("CODEIT_OLLAMA_URL", "").strip()
    return raw.rstrip("/") if raw else DEFAULT_OLLAMA_URL


def default_ollama_model() -> str:
    """Resolve the Ollama model ID from `CODEIT_OLLAMA_MODEL` or the local default."""
    raw = os.environ.get("CODEIT_OLLAMA_MODEL", "").strip()
    return raw or DEFAULT_OLLAMA_MODEL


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

    def _read_ps_context(self, *, timeout_s: float) -> tuple[int | None, bool]:
        """Return `(context_length_or_none, ps_endpoint_reachable)` from `GET /api/ps`."""
        client = self._get_client()
        try:
            resp = client.get(f"{self.base_url}/api/ps", timeout=timeout_s)
            if resp.status_code != 200:
                return None, False
            models = resp.json().get("models") or []
            for item in models:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or item.get("model") or "")
                ctx = item.get("context_length")
                if _ollama_model_matches(name, self.model) and isinstance(ctx, int) and ctx > 0:
                    return ctx, True
            return None, True
        except Exception:
            return None, False

    def probe_context_length(
        self,
        *,
        timeout_s: float = 2.0,
        allow_warmup: bool = False,
        warmup_timeout_s: float = 60.0,
    ) -> tuple[int, str] | None:
        """Probe Ollama's *runtime* allocated context window (never the training max).

        Why we ignore `model_info["*.context_length"]`: Ollama reports the model's
        theoretical training context (e.g. 32768) in `model_info`, while allocating
        only `OLLAMA_CONTEXT_LENGTH` (default 4096) at load time. Trusting 32768 would
        silently truncate prompts or spill layers to CPU RAM on 6GB VRAM. Instead we read:
          1. Live loaded `context_length` from `GET /api/ps`,
          2. Explicit Modelfile `num_ctx` in `POST /api/show` `parameters`, or
          3. On a cold start (`allow_warmup=True` and `/api/ps` reachable with model not
             yet loaded), trigger Ollama's official zero-token preload (`POST /api/generate`
             with empty prompt) and re-read `GET /api/ps` so Turn 0 gets the real runtime
             context immediately (zero net wall-time cost vs. loading during Step 0 TTFT).
        """
        ctx, ps_reachable = self._read_ps_context(timeout_s=timeout_s)
        if ctx is not None:
            return ctx, "ollama_ps"

        client = self._get_client()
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
                        show_ctx = int(match.group(1))
                        if show_ctx > 0:
                            return show_ctx, "ollama_show"
        except Exception:
            pass

        if allow_warmup and ps_reachable:
            try:
                warm = client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model, "prompt": "", "stream": False},
                    timeout=warmup_timeout_s,
                )
                if warm.status_code == 200:
                    warm_ctx, _ = self._read_ps_context(timeout_s=timeout_s)
                    if warm_ctx is not None:
                        return warm_ctx, "ollama_ps"
            except Exception:
                pass

        return None
