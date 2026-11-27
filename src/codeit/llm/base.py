"""Shared OpenAI-compatible chat-completions client.

Both backends speak the same wire protocol; what differs is where the JSON Schema
is attached for constrained decoding. Keeping that difference in thin subclasses
avoids a framework and keeps the seam one HTTP POST.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

import httpx

from codeit.llm.completion import Completion

DEFAULT_TIMEOUT_S = 120.0


class Backend(Protocol):
    name: str

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion: ...


def _tokens_per_sec(completion_tokens: int | None, wall_time_s: float) -> float | None:
    if completion_tokens is None or wall_time_s <= 0:
        return None
    return completion_tokens / wall_time_s


def _failed(wall_time_s: float, error: str, *, schema_constrained: bool) -> Completion:
    return Completion(
        ok=False,
        wall_time_s=wall_time_s,
        error=error,
        schema_constrained=schema_constrained,
    )


class OpenAICompatBackend:
    """POST /v1/chat/completions. Subclasses only override schema injection."""

    name: str = "openai_compat"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "not-needed",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        # Injected client lets unit tests use httpx.MockTransport without a server.
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout_s)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _apply_schema(self, body: dict[str, Any], schema: dict[str, Any]) -> None:
        raise NotImplementedError

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion:
        constrained = schema is not None
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if schema is not None:
            self._apply_schema(body, schema)

        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        try:
            response = self._get_client().post(url, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            return _failed(
                time.perf_counter() - start,
                f"timeout: {exc}",
                schema_constrained=constrained,
            )
        except httpx.RequestError as exc:
            return _failed(
                time.perf_counter() - start,
                f"connection error: {exc}",
                schema_constrained=constrained,
            )

        wall = time.perf_counter() - start
        if response.status_code >= 400:
            # Body often explains schema rejection; keep it short for the trace.
            detail = response.text[:500]
            return _failed(
                wall,
                f"HTTP {response.status_code}: {detail}",
                schema_constrained=constrained,
            )

        try:
            payload = response.json()
        except ValueError:
            return _failed(wall, "response was not JSON", schema_constrained=constrained)

        return self._completion_from_payload(payload, wall, constrained)

    def _completion_from_payload(
        self, payload: dict[str, Any], wall: float, constrained: bool
    ) -> Completion:
        choices = payload.get("choices") or []
        if not choices:
            return _failed(wall, "no choices in response", schema_constrained=constrained)

        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content")
        usage = payload.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        return Completion(
            ok=True,
            text=text,
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_time_s=wall,
            tokens_per_sec=_tokens_per_sec(completion_tokens, wall),
            model=payload.get("model", self.model),
            schema_constrained=constrained,
            raw={"id": payload.get("id"), "finish_reason": choice.get("finish_reason")},
        )
