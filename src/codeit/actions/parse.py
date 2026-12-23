"""Strict and fallback parsers for model action JSON.

Constrained decoding makes malformed output uncommon, not impossible (truncation,
backend ignoring the schema). The fallback exists so those cases are measurable,
not silently fatal — Phase 5 counts which path produced each step.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import ValidationError

from codeit.actions.schema import (
    DEFAULT_EDIT_STRATEGY,
    Action,
    EditStrategyName,
    parse_action_strict,
)

ParsePath = Literal["constrained", "unconstrained", "fallback", "failed"]

# Outermost {...} span; greedy so nested braces inside JSON values are kept intact.
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _try_strict(
    text: str,
    edit_strategy: EditStrategyName,
    *,
    read_only: bool = False,
) -> Action | None:
    try:
        return parse_action_strict(text, edit_strategy=edit_strategy, read_only=read_only)
    except (ValidationError, json.JSONDecodeError, ValueError):
        return None


def _extract_json_object(text: str) -> str | None:
    """Pull a JSON object out of markdown fences or surrounding prose."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence:
        return fence.group(1)
    match = _JSON_OBJECT.search(stripped)
    return match.group(0) if match else None


def parse_action(
    text: str,
    *,
    schema_constrained: bool,
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    read_only: bool = False,
) -> tuple[Action | None, ParsePath]:
    """Parse model text into an Action.

    Returns (action_or_none, path). `schema_constrained` is whether the backend
    was asked to constrain — that distinction is what the Phase 5 ablation needs,
    separate from whether fallback repair ran.
    """
    if not text or not text.strip():
        return None, "failed"

    action = _try_strict(text.strip(), edit_strategy, read_only=read_only)
    if action is not None:
        return action, "constrained" if schema_constrained else "unconstrained"

    extracted = _extract_json_object(text)
    if extracted is None:
        return None, "failed"

    action = _try_strict(extracted, edit_strategy, read_only=read_only)
    if action is not None:
        return action, "fallback"

    return None, "failed"
