"""Loop guards for no-progress detection, oscillation detection, and failure thrashing.

Small local models frequently get stuck repeating the exact same failing action or
oscillating between `edit_file` (rejected) and `read_file` while slightly rephrasing
their `thought` field. Canonicalizing actions without `thought` catches these cycles
early instead of burning the remaining token/step budget.
"""

from __future__ import annotations

import json
import posixpath
from dataclasses import dataclass
from typing import Any, Literal

from codeit.actions.schema import Action

DEFAULT_MAX_IDENTICAL_ACTIONS = 3
DEFAULT_MAX_OSCILLATIONS = 2
DEFAULT_MAX_CONSECUTIVE_EDIT_FAILURES = 3
DEFAULT_MAX_CONSECUTIVE_PARSE_ERRORS = 3

GuardDecision = Literal["ok", "nudge", "halt"]


@dataclass(frozen=True)
class GuardVerdict:
    decision: GuardDecision
    event: str | None = None
    reason: str | None = None


def action_fingerprint(action: Action | dict[str, Any]) -> tuple[str, str]:
    """Canonical `(action_name, args_json)` key excluding `thought`.

    Normalizes surface-equivalent paths (`./a.py` == `a.py`), strips whitespace on
    search queries, and drops `None` optionals so minor formatting drift does not
    evade loop detection. Edit payloads (`old_string`, `new_string`, `content`, `diff`)
    are kept verbatim because whitespace is semantically significant in code.
    """
    data = action.model_dump() if hasattr(action, "model_dump") else dict(action)
    name = str(data.get("action", ""))
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        if k == "thought" or v is None:
            continue
        if k == "path" and isinstance(v, str):
            stripped = v.strip()
            v = posixpath.normpath(stripped) if stripped else ""
        elif k == "query" and isinstance(v, str):
            v = v.strip()
        cleaned[k] = v
    return name, json.dumps(cleaned, sort_keys=True, separators=(",", ":"))


def detect_loop_in_history(
    history: list[tuple[str, str]],
    *,
    max_identical: int = DEFAULT_MAX_IDENTICAL_ACTIONS,
    max_oscillations: int = DEFAULT_MAX_OSCILLATIONS,
) -> tuple[str, str] | None:
    """Return `(event, reason)` if trailing history shows a repeat or oscillation loop.

    Shared between live `LoopGuard` execution and retroactive trace classification in
    `codeit.eval.taxonomy`.
    """
    n = len(history)
    if n >= max_identical and len(set(history[-max_identical:])) == 1:
        action_name = history[-1][0]
        return (
            "halt:identical_action",
            f"repeated identical {action_name!r} action {max_identical} times in a row",
        )

    for period in (2, 3):
        window = period * max_oscillations
        if n < window:
            continue
        tail = history[-window:]
        unit = tail[:period]
        # Require at least 2 distinct actions in the cycle so pure repeats aren't double-labeled.
        if len(set(unit)) < 2:
            continue
        if all(tail[i : i + period] == unit for i in range(period, window, period)):
            cycle_names = " -> ".join(fp[0] for fp in unit)
            return (
                "halt:oscillation",
                f"detected {period}-step oscillation ({cycle_names}) "
                f"repeated {max_oscillations} times",
            )

    return None


class LoopGuard:
    """Tracks per-run action history to catch stuck/oscillating loops."""

    def __init__(
        self,
        *,
        max_identical_actions: int = DEFAULT_MAX_IDENTICAL_ACTIONS,
        max_oscillations: int = DEFAULT_MAX_OSCILLATIONS,
        max_consecutive_edit_failures: int = DEFAULT_MAX_CONSECUTIVE_EDIT_FAILURES,
        max_consecutive_parse_errors: int = DEFAULT_MAX_CONSECUTIVE_PARSE_ERRORS,
    ) -> None:
        self.max_identical_actions = max_identical_actions
        self.max_oscillations = max_oscillations
        self.max_consecutive_edit_failures = max_consecutive_edit_failures
        self.max_consecutive_parse_errors = max_consecutive_parse_errors
        self.history: list[tuple[str, str]] = []
        self.consecutive_edit_failures = 0
        self.consecutive_parse_errors = 0

    def record_parse_error(self) -> GuardVerdict:
        self.consecutive_parse_errors += 1
        if self.consecutive_parse_errors >= self.max_consecutive_parse_errors:
            return GuardVerdict(
                decision="halt",
                event="halt:parse_errors",
                reason=(
                    f"{self.consecutive_parse_errors} consecutive action parse failures; "
                    "halting loop"
                ),
            )
        return GuardVerdict(decision="ok")

    def record_action(self, action: Action, *, tool_ok: bool) -> GuardVerdict:
        self.consecutive_parse_errors = 0

        if action.action == "edit_file":
            if tool_ok:
                self.consecutive_edit_failures = 0
            else:
                self.consecutive_edit_failures += 1

        fp = action_fingerprint(action)
        self.history.append(fp)

        loop_hit = detect_loop_in_history(
            self.history,
            max_identical=self.max_identical_actions,
            max_oscillations=self.max_oscillations,
        )
        if loop_hit is not None:
            event, reason = loop_hit
            return GuardVerdict(decision="halt", event=event, reason=reason)

        if self.consecutive_edit_failures >= self.max_consecutive_edit_failures:
            return GuardVerdict(
                decision="halt",
                event="halt:edit_failures",
                reason=(
                    f"{self.consecutive_edit_failures} consecutive failed edit_file "
                    "attempts without a successful edit"
                ),
            )

        # Nudge once before halting on repeated identical actions so the model has
        # a cheap chance to course-correct.
        nudge_at = self.max_identical_actions - 1
        if (
            nudge_at >= 2
            and len(self.history) >= nudge_at
            and len(set(self.history[-nudge_at:])) == 1
        ):
            return GuardVerdict(
                decision="nudge",
                event="nudge:identical_action",
                reason=(
                    f"You just repeated the exact same {action.action!r} action. "
                    "Try a different action, file, or edit instead of repeating."
                ),
            )

        return GuardVerdict(decision="ok")
