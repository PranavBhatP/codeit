"""Typed UI events and decoupled EventSink protocol.

Why an event seam instead of calling `rich` inside `harness/loop.py`:
Keeping `harness/` and `eval/` completely free of UI imports guarantees zero ANSI
escape codes ever leak into JSONL traces, keeps unit tests fast and silent, and lets
`cli.py` swap between `RichLoopUI` (interactive TTY) and plain output (`--plain` or
piped stdout) with one line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RunStarted:
    instruction: str
    repo_name: str
    head_sha: str | None
    backend: str
    model: str | None
    mode: str
    route_profile: str
    route_source: str
    route_confidence: float
    route_reason: str
    prompt_version: str
    edit_strategy: str
    retrieval: str
    max_steps: int
    max_edit_retries: int
    max_context_tokens: int
    context_limit_source: str = "default"
    read_only: bool = False


@dataclass(frozen=True)
class StepStarted:
    step: int
    max_steps: int
    est_context_tokens: int
    max_context_tokens: int
    prefix_invalidated: bool = False
    evicted_steps: int = 0
    is_answer: bool = False


@dataclass(frozen=True)
class TokenDelta:
    step: int
    delta: str


@dataclass(frozen=True)
class StepCompleted:
    step: int
    action_name: str | None
    action_summary: str
    thought: str | None
    tool_ok: bool
    tool_output: str
    diff_text: str | None
    verify_ok: bool | None
    verify_output: str | None
    guard_event: str | None
    guard_reason: str | None
    ttft_s: float | None
    decode_tok_s: float | None
    tokens_per_sec: float | None
    wall_time_s: float
    steps_used: int
    max_steps: int
    retries_used: int
    max_retries: int
    context_tokens_est: int
    max_context_tokens: int
    is_answer: bool = False


@dataclass(frozen=True)
class RunFinished:
    status: str
    error: str | None
    trace_path: str
    diff_stat: str
    total_steps: int
    total_tokens: int
    total_wall_s: float
    mean_ttft_s: float | None
    mean_decode_tok_s: float | None
    verified: bool | None = None
    read_only: bool = False


@dataclass(frozen=True)
class SweepProgress:
    completed: int
    total: int
    point_index: int
    total_points: int
    point_label: str
    task_id: str
    passed_so_far: int
    failed_so_far: int
    last_passed: bool | None = None
    last_task_id: str | None = None


UIEvent = RunStarted | StepStarted | TokenDelta | StepCompleted | RunFinished | SweepProgress


class EventSink(Protocol):
    def emit(self, event: UIEvent) -> None: ...
