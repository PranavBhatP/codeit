"""Shared OpenAI-compatible chat-completions client.

Both backends speak the same wire protocol; what differs is where the JSON Schema
is attached for constrained decoding. Keeping that difference in thin subclasses
avoids a framework and keeps the seam one HTTP POST.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from codeit.llm.completion import Completion
from codeit.llm.stream import extract_cached_tokens, parse_sse_stream

DEFAULT_TIMEOUT_S = 120.0


class Backend(Protocol):
    name: str

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
        *,
        temperature: float = 0.0,
        frequency_penalty: float | None = None,
        max_tokens: int = 512,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> Completion: ...


def _tokens_per_sec(completion_tokens: int | None, wall_time_s: float) -> float | None:
    if completion_tokens is None or wall_time_s <= 0:
        return None
    return completion_tokens / wall_time_s


def _decode_tokens_per_sec(
    completion_tokens: int | None, wall_time_s: float, ttft_s: float | None
) -> float | None:
    """Compute pure decode throughput excluding prefill (TTFT).

    At `ttft_s`, the first output token has already been emitted, so the remaining
    `completion_tokens - 1` tokens were generated over `wall_time_s - ttft_s`.
    """
    if completion_tokens is None or ttft_s is None:
        return None
    decode_s = wall_time_s - ttft_s
    if decode_s <= 0:
        return None
    decode_tokens = max(1, completion_tokens - 1)
    return decode_tokens / decode_s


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

    def probe_context_length(
        self,
        *,
        timeout_s: float = 2.0,
        allow_warmup: bool = False,
    ) -> tuple[int, str] | None:
        """Best-effort query for the server's allocated runtime context length.

        Returns `(context_tokens, source_label)` or `None` if unavailable. Never raises
        so offline runs and custom OpenAI-compatible servers fall back cleanly.
        """
        return None

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
        *,
        temperature: float = 0.0,
        frequency_penalty: float | None = None,
        max_tokens: int = 512,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> Completion:
        constrained = schema is not None
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if frequency_penalty is not None:
            body["frequency_penalty"] = frequency_penalty
        if stream:
            body["stream_options"] = {"include_usage": True}
        if schema is not None:
            self._apply_schema(body, schema)

        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()

        if stream:
            return self._complete_streaming(url, body, headers, start, constrained, on_token)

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

    def _complete_streaming(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        start: float,
        constrained: bool,
        on_token: Callable[[str], None] | None,
    ) -> Completion:
        try:
            with self._get_client().stream("POST", url, json=body, headers=headers) as response:
                if response.status_code >= 400:
                    detail = response.read().decode("utf-8", errors="replace")[:500]
                    return _failed(
                        time.perf_counter() - start,
                        f"HTTP {response.status_code}: {detail}",
                        schema_constrained=constrained,
                    )

                content_type = response.headers.get("content-type", "").lower()
                # Graceful fallback when a server or mock transport returns plain JSON
                # despite `stream=True`.
                if "text/event-stream" not in content_type:
                    raw_body = response.read()
                    wall = time.perf_counter() - start
                    try:
                        payload = response.json() if raw_body else None
                    except ValueError:
                        return _failed(
                            wall, "response was not JSON", schema_constrained=constrained
                        )
                    if not isinstance(payload, dict):
                        return _failed(
                            wall, "response was not JSON", schema_constrained=constrained
                        )
                    comp = self._completion_from_payload(payload, wall, constrained)
                    if comp.ok and comp.text and on_token is not None:
                        on_token(comp.text)
                    return comp

                res = parse_sse_stream(
                    response.iter_lines(),
                    start_time=start,
                    on_token=on_token,
                )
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
        return Completion(
            ok=True,
            text=res.text,
            finish_reason=res.finish_reason,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            wall_time_s=wall,
            tokens_per_sec=_tokens_per_sec(res.completion_tokens, wall),
            ttft_s=res.ttft_s,
            decode_tok_s=_decode_tokens_per_sec(res.completion_tokens, wall, res.ttft_s),
            cached_tokens=res.cached_tokens,
            streamed=True,
            model=res.model or self.model,
            schema_constrained=constrained,
            raw={"id": res.response_id, "finish_reason": res.finish_reason},
        )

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
            cached_tokens=extract_cached_tokens(usage),
            streamed=False,
            model=payload.get("model", self.model),
            schema_constrained=constrained,
            raw={"id": payload.get("id"), "finish_reason": choice.get("finish_reason")},
        )
