"""Deterministic, trace-backed failure taxonomy classifier.

Every failed trace is tagged with one canonical category derived exclusively from the
JSONL trace records on disk (plus optional eval oracle pass/fail output). Keeping
classification deterministic and zero-LLM ensures Phase 5 benchmark tables are 100%
reproducible directly from `traces/*.jsonl`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from codeit.harness.guards import action_fingerprint, detect_loop_in_history
from codeit.harness.trace import End, EvalOutcome, Header, Step, read_trace

FailureCategory = Literal[
    "bad_edit_format",
    "context_exhausted",
    "wrong_file",
    "hallucinated_api",
    "gave_up_early",
    "loop",
    "wrong_logic",
    "runtime_error",
]

_EDIT_FORMAT_PATTERNS = (
    "old_string not found",
    "matched ",
    "old_string must not be empty",
    "no-op edit",
    "content must not be empty",
    "diff must not be empty",
    "udiff rejected",
    "udiff failed",
    "python syntax error",
)

_HALLUCINATED_API_RE = re.compile(r"\b(ImportError|ModuleNotFoundError|AttributeError|NameError)\b")


class FailureClassification(BaseModel):
    category: FailureCategory
    reason: str


def _has_historical_loop(steps: list[Step]) -> str | None:
    """Detect identical-action or oscillation loops in traces recorded without LoopGuard."""
    fps: list[tuple[str, str]] = []
    for step in steps:
        if step.parsed_action is None:
            continue
        fps.append(action_fingerprint(step.parsed_action))
        hit = detect_loop_in_history(fps)
        if hit is not None:
            return hit[1]
    return None


def _is_edit_format_failure(output: str) -> bool:
    lowered = output.lower()
    return any(pat in lowered for pat in _EDIT_FORMAT_PATTERNS)


def classify_trace(
    records: Sequence[Header | Step | End | EvalOutcome],
    *,
    passed: bool | None = None,
    verify_output: str | None = None,
) -> FailureClassification | None:
    """Classify a failed trace into a canonical `FailureCategory`, or `None` if it passed.

    Precedence is explicit and ordered from highest-signal harness terminations down to
    semantic test failures:
      1. context_exhausted
      2. loop (live `loop_detected` or historical identical/oscillation cycle)
      3. runtime_error (`end.status == "error"`)
      4. gave_up_early (`done` emitted with zero successful edits)
      5. bad_edit_format (parse failures or edit-format/syntax rejections)
      6. wrong_file (`file not found` on read/edit without any successful edit)
      7. hallucinated_api (`ImportError`/`AttributeError`/`NameError` in verify output)
      8. wrong_logic (edits applied cleanly, tests failed on logic/assertions)
    """
    end = next((r for r in reversed(records) if isinstance(r, End)), None)
    steps = [r for r in records if isinstance(r, Step)]

    if passed is True:
        return None
    if passed is None and end is not None and end.status == "ok":
        return None

    # 1. Context window exhaustion.
    if end is not None and end.status == "context_exhausted":
        return FailureClassification(
            category="context_exhausted",
            reason=end.error or "exceeded max_context_tokens",
        )

    # 2. Loop guard halt (distinguishing edit-format/parse thrashing from action loops).
    if end is not None and end.status == "loop_detected":
        if end.failure_category == "bad_edit_format":
            return FailureClassification(
                category="bad_edit_format",
                reason=end.error or "repeated edit/parse format failures",
            )
        return FailureClassification(
            category="loop",
            reason=end.error or "loop guard halted run",
        )

    # 3. Runtime / harness / backend error.
    if end is not None and end.status == "error":
        if end.failure_category == "bad_edit_format":
            return FailureClassification(
                category="bad_edit_format",
                reason=end.error or "failed to parse model action",
            )
        return FailureClassification(
            category="runtime_error",
            reason=end.error or "run terminated with error",
        )

    # Retroactive loop detection for traces recorded without LoopGuard (e.g. Phase 2–3).
    hist_loop = _has_historical_loop(steps)
    if hist_loop is not None:
        return FailureClassification(category="loop", reason=hist_loop)

    edit_steps = [
        s for s in steps if s.parsed_action and s.parsed_action.get("action") == "edit_file"
    ]
    successful_edits = [s for s in edit_steps if s.tool_result is not None and s.tool_result.ok]
    done_steps = [s for s in steps if s.parsed_action and s.parsed_action.get("action") == "done"]

    # 4. Gave up early: emitted `done` without ever applying a valid edit.
    if done_steps and not successful_edits:
        return FailureClassification(
            category="gave_up_early",
            reason="emitted done without applying any successful edit",
        )

    # 5. Bad edit format: parse errors or rejected edit blocks / syntax errors.
    parse_failures = [s for s in steps if s.parse_path == "failed"]
    format_edit_failures = [
        s
        for s in edit_steps
        if s.tool_result is not None
        and not s.tool_result.ok
        and _is_edit_format_failure(s.tool_result.output)
    ]
    if parse_failures and not successful_edits:
        return FailureClassification(
            category="bad_edit_format",
            reason=f"{len(parse_failures)} action parse failure(s) and no successful edit",
        )
    if format_edit_failures and (
        not successful_edits or (edit_steps and edit_steps[-1] in format_edit_failures)
    ):
        return FailureClassification(
            category="bad_edit_format",
            reason=f"{len(format_edit_failures)} edit_file call(s) rejected for format/syntax",
        )

    # 6. Wrong file: tried to read/edit non-existent files and never edited a valid file.
    missing_file_steps = [
        s
        for s in steps
        if s.parsed_action
        and s.parsed_action.get("action") in ("read_file", "edit_file")
        and s.tool_result is not None
        and not s.tool_result.ok
        and "file not found" in s.tool_result.output.lower()
    ]
    if missing_file_steps and not successful_edits:
        return FailureClassification(
            category="wrong_file",
            reason=f"targeted non-existent file(s) ({len(missing_file_steps)}x)",
        )

    # 7. Hallucinated API: verification failed with ImportError/AttributeError/NameError.
    verify_texts: list[str] = []
    for s in steps:
        if s.verify_result is not None and not s.verify_result.ok:
            verify_texts.append(s.verify_result.output)
    if verify_output:
        verify_texts.append(verify_output)
    combined_verify = "\n".join(verify_texts)
    api_match = _HALLUCINATED_API_RE.search(combined_verify)
    if api_match is not None:
        return FailureClassification(
            category="hallucinated_api",
            reason=f"verification raised {api_match.group(1)}",
        )

    # 8. Fallback: edits applied cleanly, but logic/assertions failed or budget ran out.
    if end is None:
        return FailureClassification(
            category="runtime_error",
            reason="trace is incomplete (missing end record)",
        )
    return FailureClassification(
        category="wrong_logic",
        reason=end.error or "verification failed after valid edits",
    )


def classify_trace_file(
    path: Path,
    *,
    passed: bool | None = None,
    verify_output: str | None = None,
) -> FailureClassification | None:
    """Read a JSONL trace from disk and classify it."""
    return classify_trace(read_trace(path), passed=passed, verify_output=verify_output)
