import secrets
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

import codeit

# Every record is a Pydantic model so "well-formed" is checkable: the reader parses each
# line with the same models the writer used. A `type` tag on each model lets the reader
# pick the right one directly (a discriminated union) instead of guessing from which
# fields happen to be present.


class ToolResult(BaseModel):
    ok: bool
    output: str


class Header(BaseModel):
    type: Literal["header"] = "header"
    run_id: str
    start_time: datetime
    codeit_version: str
    # Model, backend, prompt version, etc. live here so new settings in later phases
    # don't change the schema.
    config: dict[str, Any] = Field(default_factory=dict)


class Step(BaseModel):
    type: Literal["step"] = "step"
    step: int
    # Known before the model call; None when there is no model (the Phase 0 stub).
    prompt_tokens: int | None = None
    # Kept raw alongside the parsed form: when parsing fails, parsed_action is None and
    # this is the only evidence of what the model actually said.
    raw_completion: str | None = None
    # A plain dict rather than a Phase 1 action model, so Phase 0 doesn't depend on it.
    parsed_action: dict[str, Any] | None = None
    tool_result: ToolResult | None = None
    # A duration from time.perf_counter() deltas, not a wall-clock timestamp: the monotonic
    # clock can't jump backwards under NTP adjustments.
    wall_time_s: float
    # Stored with tokens_per_sec so the rate can be recomputed and checked.
    completion_tokens: int | None = None
    tokens_per_sec: float | None = None
    # Which parse path produced parsed_action — Phase 5's constrained-decoding ablation
    # counts these. Optional so Phase 0 stub traces remain valid.
    parse_path: Literal["constrained", "unconstrained", "fallback", "failed"] | None = None
    # Phase 3: automatic post-edit verification result and context accounting.
    # Optional with defaults so Phase 0-2 trace files stay 100% readable.
    verify_result: ToolResult | None = None
    context_tokens_est: int | None = None
    evicted_steps: int = 0
    # Phase 4: loop-guard nudge/halt annotation (None when guard did not fire).
    guard_event: str | None = None
    # Phase 7: split prefill/decode telemetry, prefix cache stability, adaptive max_tokens.
    ttft_s: float | None = None
    decode_tok_s: float | None = None
    cached_tokens: int | None = None
    prefix_invalidated: bool = False
    turn_max_tokens: int | None = None


EndStatus = Literal["ok", "error", "budget_exhausted", "context_exhausted", "loop_detected"]


class End(BaseModel):
    type: Literal["end"] = "end"
    end_time: datetime
    status: EndStatus
    error: str | None = None
    # Phase 4: failure taxonomy category when the run ended in failure.
    failure_category: str | None = None


class EvalOutcome(BaseModel):
    """Oracle verification verdict appended to eval traces only.

    Keeping the oracle outcome inside the `.jsonl` trace makes every eval trace
    self-contained on disk so Phase 5's `--report-from` can reproduce every table
    without a separate manifest file that could drift.
    """

    type: Literal["eval"] = "eval"
    task_id: str
    category: str = "bug_fix"
    passed: bool
    verify_exit_code: int
    verify_output: str = ""


class CommitEvent(BaseModel):
    """Post-task LLM commit message generation and user review decision."""

    type: Literal["commit"] = "commit"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    prompt_version: str
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    wall_time_s: float = 0.0
    generated_subject: str | None = None
    final_subject: str | None = None
    decision: Literal["committed", "edited_and_committed", "rejected", "error"]
    commit_sha: str | None = None
    staged_files: list[str] = Field(default_factory=list)


TraceRecord = Annotated[
    Header | Step | End | EvalOutcome | CommitEvent, Field(discriminator="type")
]
_record_adapter: TypeAdapter[TraceRecord] = TypeAdapter(TraceRecord)


def _now() -> datetime:
    return datetime.now(UTC)


class Trace:
    """Writes one run as JSONL: a header, one record per step, then an end record."""

    def __init__(self, trace_dir: Path, config: dict[str, Any] | None = None) -> None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        # Timestamp sorts chronologically; the random suffix keeps concurrent eval runs
        # from colliding. Mode "x" fails instead of overwriting if a name is ever reused.
        stamp = _now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{secrets.token_hex(3)}"
        self.path = trace_dir / f"{self.run_id}.jsonl"
        self._file = self.path.open("x", encoding="utf-8")
        self._next_step = 0
        self._finished = False
        self._write(
            Header(
                run_id=self.run_id,
                start_time=_now(),
                codeit_version=codeit.__version__,
                config=config or {},
            )
        )

    def _write(self, record: Header | Step | End) -> None:
        self._file.write(record.model_dump_json() + "\n")
        # Flush per record: a crash then loses at most the line in flight. The cost is one
        # syscall per step, negligible next to a model call. No fsync: that would only
        # matter for an OS crash, not a killed process.
        self._file.flush()

    def log_step(self, **fields: Any) -> None:
        # The trace assigns the index so callers can't produce gaps or duplicates.
        self._write(Step(step=self._next_step, **fields))
        self._next_step += 1

    def finish(
        self,
        status: EndStatus = "ok",
        error: str | None = None,
        *,
        failure_category: str | None = None,
    ) -> None:
        if self._finished:
            return
        self._write(
            End(
                end_time=_now(),
                status=status,
                error=error,
                failure_category=failure_category,
            )
        )
        self._finished = True
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # A traceback escaping the loop is a bug (AGENTS.md), so record it in the trace
        # before it propagates. Returning None lets the exception continue.
        if exc is not None:
            self.finish(
                "error",
                f"{type(exc).__name__}: {exc}",
                failure_category="runtime_error",
            )
        else:
            self.finish("ok")


def append_eval_outcome(path: Path, outcome: EvalOutcome) -> None:
    """Append an `EvalOutcome` record to an already-closed eval trace file."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(outcome.model_dump_json() + "\n")
        fh.flush()


def append_commit_event(path: Path, event: CommitEvent) -> None:
    """Append a `CommitEvent` record to an already-closed trace file."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(event.model_dump_json() + "\n")
        fh.flush()


def read_trace(path: Path) -> list[Header | Step | End | EvalOutcome | CommitEvent]:
    """Parse a trace file. A truncated last line (a killed process) is dropped, but a
    malformed line anywhere else raises, because that means a real bug."""
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[Header | Step | End | EvalOutcome | CommitEvent] = []
    for i, line in enumerate(lines):
        try:
            records.append(_record_adapter.validate_json(line))
        except ValidationError:
            if i == len(lines) - 1:
                break
            raise
    return records
