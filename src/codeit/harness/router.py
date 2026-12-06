"""Task-specific request router (`--mode direct` vs. `--mode routed`).

Why route once before Turn 0 rather than swapping prompts mid-loop:
Swapping the system prompt between turns invalidates the KV prefix cache in vLLM
and Ollama, forcing a full prompt re-prefill. Classifying once upfront keeps the
chosen specialist prompt immutable across the entire run while tailoring edit
strategy, retrieval mode, and `max_tokens` to the task shape.

Why explicit CLI overrides always win over router presets:
Users retain full control when debugging or ablating a specific flag (e.g.
`--mode routed --edit-strategy udiff`), and low-confidence / failed classifications
fall back cleanly to the `general` preset (equivalent to `--mode direct`).
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from codeit.actions.parse import _extract_json_object
from codeit.actions.schema import DEFAULT_EDIT_STRATEGY, EditStrategyName
from codeit.llm.base import Backend
from codeit.prompts import load_prompt
from codeit.tools.retrieval import DEFAULT_RETRIEVAL_MODE, RetrievalMode

RunMode = Literal["direct", "routed"]
DEFAULT_RUN_MODE: RunMode = "direct"

RouterBackend = Literal["heuristic", "llm"]
DEFAULT_ROUTER_BACKEND: RouterBackend = "heuristic"

TaskProfile = Literal[
    "bug_fix",
    "type_hints",
    "helper_extract",
    "refactor",
    "api_docstring",
    "general",
]

DEFAULT_MIN_CONFIDENCE = 0.55
ROUTER_PROMPT_VERSION = "router_classify_v1"
GENERAL_PROMPT_VERSION = "system_v3"


class RoutePreset(BaseModel):
    """Execution parameters paired with one specialized task profile."""

    profile: TaskProfile
    prompt_version: str
    edit_strategy: EditStrategyName
    retrieval: RetrievalMode
    max_tokens: int


# Presets grounded in Phase 5 sweep results on 3B local models:
# - `type_hints`, `helper_extract`, `refactor`, and `api_docstring` frequently touch
#   multiple lines/signatures where `whole_file` + `max_tokens=1024` avoids `search_replace`
#   match failures and `512`-token mid-JSON truncation.
# - `bug_fix` defaults to `search_replace` for crisp minimal fixes; `general` matches
#   `--mode direct` so low-confidence fallbacks are never worse than baseline.
ROUTE_PRESETS: dict[TaskProfile, RoutePreset] = {
    "bug_fix": RoutePreset(
        profile="bug_fix",
        prompt_version="route_bug_fix_v1",
        edit_strategy="search_replace",
        retrieval="tree_sitter",
        max_tokens=512,
    ),
    "type_hints": RoutePreset(
        profile="type_hints",
        prompt_version="route_type_hints_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=1024,
    ),
    "helper_extract": RoutePreset(
        profile="helper_extract",
        prompt_version="route_helper_extract_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=1024,
    ),
    "refactor": RoutePreset(
        profile="refactor",
        prompt_version="route_refactor_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=1024,
    ),
    "api_docstring": RoutePreset(
        profile="api_docstring",
        prompt_version="route_api_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=1024,
    ),
    "general": RoutePreset(
        profile="general",
        prompt_version=GENERAL_PROMPT_VERSION,
        edit_strategy=DEFAULT_EDIT_STRATEGY,
        retrieval=DEFAULT_RETRIEVAL_MODE,
        max_tokens=512,
    ),
}


class _LlmRoutePayload(BaseModel):
    profile: TaskProfile
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class RouteDecision(BaseModel):
    profile: TaskProfile
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    source: Literal["direct", "heuristic", "llm", "fallback"]
    wall_time_s: float = 0.0


class ResolvedRoute(BaseModel):
    mode: RunMode
    decision: RouteDecision
    prompt_version: str
    edit_strategy: EditStrategyName
    retrieval: RetrievalMode
    max_tokens: int


# Weighted regex rules for zero-latency deterministic routing.
_HEURISTIC_RULES: dict[TaskProfile, list[tuple[re.Pattern[str], float, str]]] = {
    "type_hints": [
        (re.compile(r"\btype\s*(?:hint|annotation)s?\b", re.I), 3.0, "mentions type hints"),
        (re.compile(r"\bannotate\b", re.I), 2.0, "mentions annotate"),
        (re.compile(r"\breturn\s+type\s+annotation", re.I), 2.5, "mentions return type annotation"),
        (
            re.compile(r"\bparameter\s+and\s+return\s+type", re.I),
            3.0,
            "mentions param/return types",
        ),
    ],
    "helper_extract": [
        (re.compile(r"\bextract\b.*\bhelper\b", re.I), 3.5, "extract into helper"),
        (re.compile(r"\bextract\b.*\bduplicat", re.I), 3.5, "extract duplicated logic"),
        (re.compile(r"\bshared\s+helper\b", re.I), 2.5, "shared helper"),
        (re.compile(r"\bhelper\s+function\b", re.I), 2.0, "helper function"),
        (re.compile(r"\bdeduplicat", re.I), 2.5, "deduplicate logic"),
    ],
    "api_docstring": [
        (re.compile(r"\bdocstring\b", re.I), 3.0, "mentions docstring"),
        (re.compile(r"\boptional\b.*\bparam", re.I), 2.5, "optional parameter"),
        (re.compile(r"\bdefault\s+param", re.I), 2.0, "default parameter"),
        (re.compile(r"\bbackward[- ]compatib", re.I), 2.0, "backward compatibility"),
        (re.compile(r"\breturn\s+(?:a\s+)?[A-Z]\w*Result\b"), 2.5, "structured Result return"),
    ],
    "refactor": [
        (re.compile(r"\brename\b", re.I), 3.0, "symbol rename"),
        (re.compile(r"\brefactor\b", re.I), 3.0, "explicit refactor"),
        (re.compile(r"\bdispatch\s+(?:dict|table)\b", re.I), 3.5, "dispatch dict/table"),
        (re.compile(r"\bif\s*/\s*elif\b", re.I), 2.5, "replace if/elif chain"),
        (re.compile(r"\bcall\s+sites?\b", re.I), 2.0, "update call sites"),
        (re.compile(r"\bconvert\b.*\bdataclass\b", re.I), 3.5, "convert to dataclass"),
        (re.compile(r"\bdataclass\b", re.I), 1.5, "dataclass"),
    ],
    "bug_fix": [
        (re.compile(r"\bfix\b", re.I), 2.5, "mentions fix"),
        (re.compile(r"\bbug\b", re.I), 2.5, "mentions bug"),
        (re.compile(r"\boff[- ]by[- ]one\b", re.I), 3.0, "off-by-one bug"),
        (re.compile(r"\binstead\s+of\s+raising\b", re.I), 3.0, "avoid raising error"),
        (
            re.compile(r"\b(?:ZeroDivisionError|ValueError|TypeError|KeyError|IndexError)\b"),
            2.0,
            "exception",
        ),
        (
            re.compile(r"\bshared?\s+the\s+same\s+default\b|\bmutable\s+default\b", re.I),
            3.0,
            "mutable default",
        ),
        (re.compile(r"\bbreaking\s+ties?\b|\btie[- ]?break", re.I), 2.5, "sort tie-breaking"),
    ],
}


def route_heuristic(instruction: str) -> RouteDecision:
    """Classify an instruction deterministically with zero LLM calls."""
    start = time.perf_counter()
    scores: dict[TaskProfile, float] = {}
    matched_reasons: dict[TaskProfile, list[str]] = {}

    for profile, rules in _HEURISTIC_RULES.items():
        total = 0.0
        reasons: list[str] = []
        for pattern, weight, label in rules:
            if pattern.search(instruction):
                total += weight
                reasons.append(label)
        if total > 0:
            scores[profile] = total
            matched_reasons[profile] = reasons

    elapsed = time.perf_counter() - start
    if not scores:
        return RouteDecision(
            profile="general",
            confidence=0.0,
            reason="no specialist signal matched; falling back to general",
            source="fallback",
            wall_time_s=elapsed,
        )

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_profile, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # Ambiguous tie between two competing profiles -> fall back to `general` cleanly.
    if second_score > 0 and (best_score - second_score) < 0.5:
        return RouteDecision(
            profile="general",
            confidence=0.4,
            reason=(
                f"ambiguous tie between {best_profile} ({best_score:.1f}) and "
                f"{ranked[1][0]} ({second_score:.1f}); falling back to general"
            ),
            source="fallback",
            wall_time_s=elapsed,
        )

    # Map score + margin into [0.5, 0.98].
    margin_ratio = (best_score - second_score) / best_score if best_score > 0 else 0.0
    confidence = min(0.98, round(0.55 + 0.1 * best_score + 0.2 * margin_ratio, 2))
    reason = ", ".join(matched_reasons[best_profile][:3])
    return RouteDecision(
        profile=best_profile,
        confidence=confidence,
        reason=reason,
        source="heuristic",
        wall_time_s=elapsed,
    )


def route_with_llm(
    instruction: str,
    backend: Backend,
    *,
    constrain: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> RouteDecision:
    """Classify an instruction via one constrained-JSON call to the same local model."""
    system = load_prompt(ROUTER_PROMPT_VERSION)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]
    schema = _LlmRoutePayload.model_json_schema() if constrain else None
    completion = backend.complete(
        messages,
        schema=schema,
        temperature=0.0,
        max_tokens=128,
    )
    if not completion.ok or not completion.text:
        return RouteDecision(
            profile="general",
            confidence=0.0,
            reason=f"llm router error ({completion.error or 'empty'}); falling back to general",
            source="fallback",
            wall_time_s=completion.wall_time_s,
        )

    raw_text = completion.text.strip()
    payload: _LlmRoutePayload | None = None
    try:
        payload = _LlmRoutePayload.model_validate_json(raw_text)
    except ValidationError:
        extracted = _extract_json_object(raw_text)
        if extracted is not None:
            try:
                payload = _LlmRoutePayload.model_validate_json(extracted)
            except ValidationError:
                payload = None

    if payload is None:
        return RouteDecision(
            profile="general",
            confidence=0.0,
            reason="llm router output unparseable; falling back to general",
            source="fallback",
            wall_time_s=completion.wall_time_s,
        )

    if payload.profile == "general" or payload.confidence < min_confidence:
        return RouteDecision(
            profile="general",
            confidence=payload.confidence,
            reason=f"low confidence ({payload.confidence:.2f}) or general: {payload.reason}",
            source="fallback",
            wall_time_s=completion.wall_time_s,
        )

    return RouteDecision(
        profile=payload.profile,
        confidence=payload.confidence,
        reason=payload.reason,
        source="llm",
        wall_time_s=completion.wall_time_s,
    )


def resolve_route(
    instruction: str,
    *,
    mode: RunMode = DEFAULT_RUN_MODE,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    backend: Backend | None = None,
    constrain: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    default_prompt_version: str = GENERAL_PROMPT_VERSION,
    default_edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    default_retrieval: RetrievalMode = DEFAULT_RETRIEVAL_MODE,
    default_max_tokens: int = 512,
    prompt_version_override: str | None = None,
    edit_strategy_override: EditStrategyName | None = None,
    retrieval_override: RetrievalMode | None = None,
    max_tokens_override: int | None = None,
) -> ResolvedRoute:
    """Resolve the active prompt, edit strategy, retrieval mode, and max_tokens.

    In `direct` mode, returns the caller's exact defaults/overrides with no routing.
    In `routed` mode, classifies once upfront and applies the matching preset while
    still letting any explicit user CLI override take precedence.
    """
    if mode == "direct":
        return ResolvedRoute(
            mode="direct",
            decision=RouteDecision(
                profile="general",
                confidence=1.0,
                reason="direct mode (routing disabled)",
                source="direct",
            ),
            prompt_version=prompt_version_override or default_prompt_version,
            edit_strategy=edit_strategy_override or default_edit_strategy,
            retrieval=retrieval_override or default_retrieval,
            max_tokens=max_tokens_override
            if max_tokens_override is not None
            else default_max_tokens,
        )

    if router_backend == "llm":
        if backend is None:
            decision = RouteDecision(
                profile="general",
                confidence=0.0,
                reason="no backend supplied for llm router; falling back to general",
                source="fallback",
            )
        else:
            decision = route_with_llm(
                instruction,
                backend,
                constrain=constrain,
                min_confidence=min_confidence,
            )
    else:
        decision = route_heuristic(instruction)
        if decision.confidence < min_confidence and decision.profile != "general":
            decision = RouteDecision(
                profile="general",
                confidence=decision.confidence,
                reason=f"below min_confidence ({decision.confidence:.2f}); falling back to general",
                source="fallback",
                wall_time_s=decision.wall_time_s,
            )

    preset = ROUTE_PRESETS[decision.profile]
    return ResolvedRoute(
        mode="routed",
        decision=decision,
        prompt_version=prompt_version_override or preset.prompt_version,
        edit_strategy=edit_strategy_override or preset.edit_strategy,
        retrieval=retrieval_override or preset.retrieval,
        max_tokens=max_tokens_override if max_tokens_override is not None else preset.max_tokens,
    )
