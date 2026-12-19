"""Result of one backend.complete() call.

Token counts come from the server's `usage` field. Wall time and tokens/sec are
computed by the harness around the HTTP round-trip — counting tokens ourselves is
a different problem (Phase 3).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Completion(BaseModel):
    ok: bool
    text: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    wall_time_s: float
    tokens_per_sec: float | None = None
    # Phase 7: split prefill (TTFT) vs. pure decode throughput and prefix cache hits.
    ttft_s: float | None = None
    decode_tok_s: float | None = None
    cached_tokens: int | None = None
    streamed: bool = False
    error: str | None = None
    model: str | None = None
    # Echoed so the loop can label parse_path without re-deriving intent.
    schema_constrained: bool = False
    # Raw-ish extras kept out of the hot fields; useful when debugging backend quirks.
    raw: dict = Field(default_factory=dict)
