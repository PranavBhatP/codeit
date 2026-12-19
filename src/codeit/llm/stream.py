"""Minimal OpenAI-compatible Server-Sent Events (SSE) stream parser.

Why stream instead of `stream=False`:
1. Splitting Time-To-First-Token (`ttft_s`, prefill) from pure decode throughput
   (`decode_tok_s`) is impossible with blocking responses, yet prefix-caching
   optimizations only accelerate prefill.
2. Live token callbacks (`on_token`) feed Phase 8's terminal UI without changing
   the backend protocol again.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass
class StreamResult:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    model: str | None = None
    response_id: str | None = None
    ttft_s: float | None = None


def extract_cached_tokens(usage: dict[str, Any] | None) -> int | None:
    """Read `prompt_tokens_details.cached_tokens` when reported by vLLM/Ollama."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return details["cached_tokens"]
    return None


def parse_sse_stream(
    lines: Iterable[str],
    *,
    start_time: float,
    clock: Callable[[], float] = time.perf_counter,
    on_token: Callable[[str], None] | None = None,
) -> StreamResult:
    """Parse SSE `data: {...}` lines into text, usage, and TTFT."""
    parts: list[str] = []
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    model: str | None = None
    response_id: str | None = None
    ttft_s: float | None = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            chunk = json.loads(payload_str)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue

        if response_id is None and chunk.get("id"):
            response_id = str(chunk["id"])
        if model is None and chunk.get("model"):
            model = str(chunk["model"])

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])
            cached = extract_cached_tokens(usage)
            if cached is not None:
                cached_tokens = cached

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            if ttft_s is None:
                ttft_s = max(0.0, clock() - start_time)
            parts.append(content)
            if on_token is not None:
                on_token(content)

    return StreamResult(
        text="".join(parts),
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        model=model,
        response_id=response_id,
        ttft_s=ttft_s,
    )
