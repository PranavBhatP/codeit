"""Context window manager for the 6GB VRAM budget.

Owns token estimation, head/tail observation truncation, eviction of stale tool
results, and a compact running summary of evicted turns. Separating context
exhaustion from reasoning failure is one of the core measurements of the project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_MAX_OBS_CHARS = 4_000
# Rough default before the first server `usage.prompt_tokens` calibration arrives.
DEFAULT_CHARS_PER_TOKEN = 3.5
# Small fixed overhead per chat message for role/framing tokens.
_PER_MESSAGE_OVERHEAD_TOKENS = 4
# Watermarked epoch compaction thresholds (KV prefix-cache stability):
# stay strictly append-only until high_water, then compact in one batch down to
# low_water so subsequent turns get uninterrupted KV prefix cache hits instead of
# mutating the front summary message on every turn.
DEFAULT_HIGH_WATER_RATIO = 0.90
DEFAULT_LOW_WATER_RATIO = 0.60


def truncate_head_tail(
    text: str,
    max_chars: int = DEFAULT_MAX_OBS_CHARS,
    *,
    head_ratio: float = 0.4,
) -> str:
    """Truncate long observations keeping both head and tail.

    Head-only truncation drops the bottom of pytest output where the actual
    FAILED summary and AssertionError live; keeping 40% head + 60% tail preserves
    both the starting context and the final error.
    """
    if len(text) <= max_chars:
        return text
    if max_chars < 60:
        return text[:max_chars]

    # Reserve space for the omission marker so total output stays bounded.
    marker_budget = 48
    keep = max(max_chars - marker_budget, 20)
    head_len = max(1, int(keep * head_ratio))
    tail_len = max(1, keep - head_len)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [omitted {omitted} chars] ...\n{text[-tail_len:]}"


@dataclass
class TurnRecord:
    step: int
    assistant_content: str
    observation_content: str
    summary: str


class ContextManager:
    """Manages the chat message window within `max_context_tokens`."""

    def __init__(
        self,
        system_prompt: str,
        instruction: str,
        *,
        session_history: str | None = None,
        repo_map: str | None = None,
        repo_map_provider: Callable[[], str | None] | None = None,
        max_context_tokens: int = 3_500,
        max_obs_chars: int = DEFAULT_MAX_OBS_CHARS,
        high_water_ratio: float = DEFAULT_HIGH_WATER_RATIO,
        low_water_ratio: float = DEFAULT_LOW_WATER_RATIO,
    ) -> None:
        self.system_prompt = system_prompt
        self.instruction = instruction
        self.session_history = session_history
        self.repo_map = repo_map
        self._repo_map_provider = repo_map_provider
        self.max_context_tokens = max_context_tokens
        self.max_obs_chars = max_obs_chars
        self.high_water_ratio = high_water_ratio
        self.low_water_ratio = low_water_ratio
        self.chars_per_token = DEFAULT_CHARS_PER_TOKEN
        self.turns: list[TurnRecord] = []
        self.evicted_summaries: list[str] = []
        self._last_sent_chars: int = 0
        self.compaction_epochs: int = 0
        self.last_prefix_invalidated: bool = False

    def estimate_message_tokens(self, content: str) -> int:
        return _PER_MESSAGE_OVERHEAD_TOKENS + max(1, math.ceil(len(content) / self.chars_per_token))

    def estimate_tokens(self, messages: list[dict[str, str]]) -> int:
        return sum(self.estimate_message_tokens(m["content"]) for m in messages)

    def calibrate(self, actual_prompt_tokens: int | None) -> None:
        """Nudge chars_per_token using the server's reported prompt_tokens.

        Avoids pulling in heavy tokenizer libraries while staying accurate across
        both Ollama and vLLM models.
        """
        if not actual_prompt_tokens or actual_prompt_tokens <= 0 or self._last_sent_chars <= 0:
            return
        observed = self._last_sent_chars / actual_prompt_tokens
        clamped = min(6.0, max(2.0, observed))
        self.chars_per_token = 0.5 * self.chars_per_token + 0.5 * clamped

    def add_turn(
        self,
        *,
        step: int,
        assistant_content: str,
        observation_content: str,
        summary: str,
    ) -> None:
        truncated = truncate_head_tail(observation_content, self.max_obs_chars)
        self.turns.append(
            TurnRecord(
                step=step,
                assistant_content=assistant_content,
                observation_content=truncated,
                summary=summary,
            )
        )

    def set_repo_map(self, repo_map: str | None) -> None:
        self.repo_map = repo_map

    def _assemble(self) -> list[dict[str, str]]:
        # Pin session history and the initial repo map inside Turn 0 so every
        # subsequent step in the task stays strictly append-only for KV caching.
        turn0_parts = [self.instruction]
        if self.session_history:
            turn0_parts.append(self.session_history)
        if self.repo_map:
            turn0_parts.append(self.repo_map)
        first_user = "\n\n".join(turn0_parts)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": first_user},
        ]
        if self.evicted_summaries:
            summary_block = "Earlier steps (older outputs evicted to fit context):\n" + "\n".join(
                f"- {line}" for line in self.evicted_summaries
            )
            messages.append({"role": "user", "content": summary_block})
        for turn in self.turns:
            messages.append({"role": "assistant", "content": turn.assistant_content})
            messages.append({"role": "user", "content": turn.observation_content})
        return messages

    def build_messages(self) -> tuple[list[dict[str, str]], int, int, bool]:
        """Return (messages, estimated_tokens, evicted_now, context_exhausted).

        Uses watermarked epoch compaction to preserve KV prefix caching: stays
        strictly append-only until `high_water_ratio * max_context_tokens`, then
        evicts oldest turns in one batch down to `low_water_ratio * max_context_tokens`.
        Always keeps the most recent turn when possible so the model sees its latest
        tool/verification result; sets `last_prefix_invalidated=True` whenever a
        compaction batch mutates the prefix.
        """
        evicted_now = 0
        self.last_prefix_invalidated = False
        messages = self._assemble()
        est = self.estimate_tokens(messages)

        high_water = min(
            self.max_context_tokens, int(self.max_context_tokens * self.high_water_ratio)
        )
        low_water = min(high_water, int(self.max_context_tokens * self.low_water_ratio))

        if est > high_water and len(self.turns) > 1:
            while est > low_water and len(self.turns) > 1:
                oldest = self.turns.pop(0)
                self.evicted_summaries.append(oldest.summary)
                evicted_now += 1
                messages = self._assemble()
                est = self.estimate_tokens(messages)
            if evicted_now > 0:
                self.compaction_epochs += 1
                self.last_prefix_invalidated = True
                # Compaction already invalidated the prefix, so fold any structural
                # deltas into a fresh live `[Repo]` snapshot at Turn 0.
                if self._repo_map_provider is not None:
                    self.repo_map = self._repo_map_provider()
                    messages = self._assemble()
                    est = self.estimate_tokens(messages)

        context_exhausted = est > self.max_context_tokens
        self._last_sent_chars = sum(len(m["content"]) for m in messages)
        return messages, est, evicted_now, context_exhausted
