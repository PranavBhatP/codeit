"""Explicit multi-dimensional loop budget and status formatting.

Tracks four independent limits — steps, failed verification retries, cumulative
tokens, and wall-clock time — plus the per-turn context-window ceiling. Making the
remaining budget visible in the prompt helps small models prioritize finishing
instead of endlessly re-reading files.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel, Field

from codeit.harness.guards import (
    DEFAULT_MAX_CONSECUTIVE_EDIT_FAILURES,
    DEFAULT_MAX_CONSECUTIVE_PARSE_ERRORS,
    DEFAULT_MAX_IDENTICAL_ACTIONS,
    DEFAULT_MAX_OSCILLATIONS,
)

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_EDIT_RETRIES = 3
DEFAULT_MAX_WALL_TIME_S = 180.0
DEFAULT_MAX_CONTEXT_TOKENS = 3_500
# Derive cumulative token cap from steps and context ceiling so bumping --max-steps
# or probing a larger server context window doesn't trip an unrelated static cap.
DEFAULT_TOTAL_TOKENS_CTX_RATIO = 0.75
DEFAULT_ADAPTIVE_MAX_TOKENS_CAP = 1_536
DEFAULT_AUTO_CONTEXT_CAP = 24_000
MIN_AUTO_CONTEXT_TOKENS = 1_024


def derive_max_total_tokens(
    max_steps: int,
    max_context_tokens: int,
    *,
    ratio: float = DEFAULT_TOTAL_TOKENS_CTX_RATIO,
) -> int:
    """Compute the default cumulative token ceiling for a run.

    Each turn re-sends the growing prompt prefix, averaging roughly 60-80% of the
    context ceiling over a multi-step trajectory. Scaling by `max_steps * int(ratio *
    max_context_tokens)` keeps the token cap proportional to both the step budget and
    the active context window (including dynamically probed server limits).
    """
    return max(1, max_steps * max(1, int(max_context_tokens * ratio)))


DEFAULT_MAX_TOTAL_TOKENS = derive_max_total_tokens(DEFAULT_MAX_STEPS, DEFAULT_MAX_CONTEXT_TOKENS)


def resolve_context_limit(
    backend: object,
    *,
    explicit_limit: int | None = None,
    auto_probe: bool = False,
    allow_warmup: bool = False,
    completion_reserve: int = 1_024,
    default_limit: int = DEFAULT_MAX_CONTEXT_TOKENS,
    cap: int = DEFAULT_AUTO_CONTEXT_CAP,
) -> tuple[int, str]:
    """Determine `(max_context_tokens, source)` for a run.

    Priority:
      1. Explicit caller/CLI override (`source="cli"`).
      2. When `auto_probe=True`, query `backend.probe_context_length()` and subtract
         completion headroom (`source="vllm_models" | "ollama_ps" | "ollama_show"`).
         When `allow_warmup=True`, Ollama cold starts trigger a zero-token preload so
         `/api/ps` reports the true server-allocated context right on Turn 0.
      3. Safe 6GB VRAM fallback (`default_limit`, `source="default"`).
    """
    if explicit_limit is not None:
        return explicit_limit, "cli"
    if not auto_probe:
        return default_limit, "default"

    probe = getattr(backend, "probe_context_length", None)
    if callable(probe):
        try:
            result = probe(allow_warmup=allow_warmup) if allow_warmup else probe()
        except TypeError:
            result = probe()
        if isinstance(result, tuple) and len(result) == 2:
            server_ctx, source = result
            if isinstance(server_ctx, int) and server_ctx > 0:
                reserve = max(completion_reserve, 512)
                usable = server_ctx - reserve
                if usable < MIN_AUTO_CONTEXT_TOKENS:
                    usable = max(256, server_ctx - 256)
                return min(cap, usable), str(source)
    return default_limit, "default"


def compute_turn_max_tokens(
    *,
    base_max_tokens: int,
    edit_strategy: str,
    last_read_tokens: int,
    adaptive: bool = True,
    max_tokens_cap: int = DEFAULT_ADAPTIVE_MAX_TOKENS_CAP,
) -> int:
    """Dynamically size per-turn `max_tokens` to prevent mid-JSON truncation on whole_file.

    Phase 5's sweep showed `max_tokens=512` truncated rewritten Python files mid-JSON
    under `whole_file`. When `whole_file` is active and a file has been read, scale up
    to `1.6x` the read file's estimated token count plus JSON framing headroom (clamped
    to `[base_max_tokens, max_tokens_cap]`). Keep `search_replace` and `udiff` compact.
    """
    if not adaptive or edit_strategy != "whole_file" or last_read_tokens <= 0:
        return base_max_tokens
    scaled = int(last_read_tokens * 1.6) + 192
    ceiling = max(base_max_tokens, max_tokens_cap)
    return max(base_max_tokens, min(ceiling, scaled))


class BudgetConfig(BaseModel):
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, gt=0)
    # Failed post-edit verifications allowed; Phase 5 ablates this over {1, 3, 6}.
    max_edit_retries: int = Field(default=DEFAULT_MAX_EDIT_RETRIES, gt=0)
    # None means "derive from max_steps and max_context_tokens via effective_max_total_tokens"
    # so model_copy() updates (auto-probed context, sweep step bumps) stay in sync.
    max_total_tokens: int | None = Field(default=None, gt=0)
    max_wall_time_s: float = Field(default=DEFAULT_MAX_WALL_TIME_S, gt=0)
    # Fits comfortably inside Ollama's default 4096 num_ctx on 6GB VRAM with ~500
    # tokens of headroom for completion generation.
    max_context_tokens: int = Field(default=DEFAULT_MAX_CONTEXT_TOKENS, gt=0)
    # Phase 4 loop guard caps.
    max_identical_actions: int = Field(default=DEFAULT_MAX_IDENTICAL_ACTIONS, ge=2)
    max_oscillations: int = Field(default=DEFAULT_MAX_OSCILLATIONS, ge=2)
    max_consecutive_edit_failures: int = Field(default=DEFAULT_MAX_CONSECUTIVE_EDIT_FAILURES, ge=2)
    max_consecutive_parse_errors: int = Field(default=DEFAULT_MAX_CONSECUTIVE_PARSE_ERRORS, ge=2)

    @property
    def effective_max_total_tokens(self) -> int:
        if self.max_total_tokens is not None:
            return self.max_total_tokens
        return derive_max_total_tokens(self.max_steps, self.max_context_tokens)


class BudgetTracker:
    """Mutable budget state for one agent run."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config or BudgetConfig()
        self._clock = clock
        self._start = clock()
        self.steps_used = 0
        self.edit_retries_used = 0
        self.total_tokens_used = 0

    @property
    def elapsed_s(self) -> float:
        return self._clock() - self._start

    def record_step(
        self,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        self.steps_used += 1
        self.total_tokens_used += (prompt_tokens or 0) + (completion_tokens or 0)

    def record_failed_verify(self) -> None:
        self.edit_retries_used += 1

    def exhausted_reason(self) -> str | None:
        if self.steps_used >= self.config.max_steps:
            return f"reached max_steps={self.config.max_steps}"
        if self.edit_retries_used >= self.config.max_edit_retries:
            return f"reached max_edit_retries={self.config.max_edit_retries}"
        total_limit = self.config.effective_max_total_tokens
        if self.total_tokens_used >= total_limit:
            return f"reached max_total_tokens={total_limit} (used {self.total_tokens_used})"
        if self.elapsed_s >= self.config.max_wall_time_s:
            return f"reached max_wall_time_s={self.config.max_wall_time_s:.1f}s"
        return None

    def status_line(self, context_tokens_est: int) -> str:
        return (
            f"[Budget: step {self.steps_used}/{self.config.max_steps} | "
            f"retries {self.edit_retries_used}/{self.config.max_edit_retries} | "
            f"ctx ~{context_tokens_est}/{self.config.max_context_tokens} tok | "
            f"total {self.total_tokens_used}/{self.config.effective_max_total_tokens} tok | "
            f"{self.elapsed_s:.0f}s/{self.config.max_wall_time_s:.0f}s]"
        )
