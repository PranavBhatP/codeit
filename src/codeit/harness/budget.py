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
DEFAULT_MAX_TOTAL_TOKENS = 16_000
DEFAULT_MAX_WALL_TIME_S = 180.0
DEFAULT_MAX_CONTEXT_TOKENS = 3_500


class BudgetConfig(BaseModel):
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, gt=0)
    # Failed post-edit verifications allowed; Phase 5 ablates this over {1, 3, 6}.
    max_edit_retries: int = Field(default=DEFAULT_MAX_EDIT_RETRIES, gt=0)
    max_total_tokens: int = Field(default=DEFAULT_MAX_TOTAL_TOKENS, gt=0)
    max_wall_time_s: float = Field(default=DEFAULT_MAX_WALL_TIME_S, gt=0)
    # Fits comfortably inside Ollama's default 4096 num_ctx on 6GB VRAM with ~500
    # tokens of headroom for completion generation.
    max_context_tokens: int = Field(default=DEFAULT_MAX_CONTEXT_TOKENS, gt=0)
    # Phase 4 loop guard caps.
    max_identical_actions: int = Field(default=DEFAULT_MAX_IDENTICAL_ACTIONS, ge=2)
    max_oscillations: int = Field(default=DEFAULT_MAX_OSCILLATIONS, ge=2)
    max_consecutive_edit_failures: int = Field(default=DEFAULT_MAX_CONSECUTIVE_EDIT_FAILURES, ge=2)
    max_consecutive_parse_errors: int = Field(default=DEFAULT_MAX_CONSECUTIVE_PARSE_ERRORS, ge=2)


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
        if self.total_tokens_used >= self.config.max_total_tokens:
            return (
                f"reached max_total_tokens={self.config.max_total_tokens} "
                f"(used {self.total_tokens_used})"
            )
        if self.elapsed_s >= self.config.max_wall_time_s:
            return f"reached max_wall_time_s={self.config.max_wall_time_s:.1f}s"
        return None

    def status_line(self, context_tokens_est: int) -> str:
        return (
            f"[Budget: step {self.steps_used}/{self.config.max_steps} | "
            f"retries {self.edit_retries_used}/{self.config.max_edit_retries} | "
            f"ctx ~{context_tokens_est}/{self.config.max_context_tokens} tok | "
            f"total {self.total_tokens_used}/{self.config.max_total_tokens} tok | "
            f"{self.elapsed_s:.0f}s/{self.config.max_wall_time_s:.0f}s]"
        )
