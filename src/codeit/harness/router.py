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

import math
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from codeit.actions.parse import _extract_json_object
from codeit.actions.schema import DEFAULT_EDIT_STRATEGY, EditStrategyName
from codeit.harness.budget import DEFAULT_ADAPTIVE_MAX_TOKENS_CAP
from codeit.harness.context import DEFAULT_CHARS_PER_TOKEN
from codeit.llm.base import Backend
from codeit.prompts import load_prompt
from codeit.tools.retrieval import DEFAULT_RETRIEVAL_MODE, RetrievalMode
from codeit.tools.search import _iter_files
from codeit.tools.workspace import PathContainmentError, Workspace

RunMode = Literal["direct", "routed"]
DEFAULT_RUN_MODE: RunMode = "direct"

RouterBackend = Literal["heuristic", "llm"]
DEFAULT_ROUTER_BACKEND: RouterBackend = "heuristic"

TaskProfile = Literal[
    "ask",
    "bug_fix",
    "type_hints",
    "helper_extract",
    "refactor",
    "api_docstring",
    "create_file",
    "general",
]

DEFAULT_MIN_CONFIDENCE = 0.55
# High-precision bar for auto-routing into read-only `ask` so ambiguous edit requests
# never lose write tools accidentally.
ASK_MIN_CONFIDENCE = 0.70
# A whole_file edit appears twice in context (read_file + edit_file) plus JSON framing;
# keeping target files <= 25% of max_context_tokens guarantees comfortable headroom across
# any model/GPU context ceiling without hardcoding a magic line count.
DEFAULT_WHOLE_FILE_CTX_RATIO = 0.25
ROUTER_PROMPT_VERSION = "router_classify_v1"
GENERAL_PROMPT_VERSION = "system_v3"


class RoutePreset(BaseModel):
    """Execution parameters paired with one specialized task profile."""

    profile: TaskProfile
    prompt_version: str
    edit_strategy: EditStrategyName
    retrieval: RetrievalMode
    max_tokens: int
    # Optional step floor for multi-file profiles (only applied when max_steps is default).
    min_steps: int | None = None
    # True for read-only Q&A profiles routed into the two-stage `/ask` pipeline.
    read_only: bool = False


# Presets grounded in Phase 5 sweep results on 3B local models:
# - `whole_file` outperformed `search_replace` 53.3% vs 20.0% on 3B while avoiding
#   partial-line substring mismatches (e.g. stray trailing parens), so all specialist
#   presets default to `whole_file` with generous `max_tokens` (explicit `--edit-strategy`
#   still overrides any preset).
# - `general` matches `--mode direct` so low-confidence fallbacks never change baseline.
ROUTE_PRESETS: dict[TaskProfile, RoutePreset] = {
    "ask": RoutePreset(
        profile="ask",
        prompt_version="ask_v1",
        edit_strategy=DEFAULT_EDIT_STRATEGY,
        retrieval="tree_sitter",
        max_tokens=768,
        read_only=True,
    ),
    "bug_fix": RoutePreset(
        profile="bug_fix",
        prompt_version="route_bug_fix_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=768,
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
        min_steps=10,
    ),
    "api_docstring": RoutePreset(
        profile="api_docstring",
        prompt_version="route_api_v1",
        edit_strategy="whole_file",
        retrieval="tree_sitter",
        max_tokens=1024,
    ),
    "create_file": RoutePreset(
        profile="create_file",
        prompt_version="route_create_file_v1",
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
    min_steps: int | None = None
    read_only: bool = False


# Any imperative/mutation verb vetoes heuristic auto-routing to `ask` so edit prompts
# phrased politely as questions ("Can you fix...?", "Add a docstring explaining...")
# never get trapped in read-only mode. Users can always force `/ask` explicitly.
_EDIT_INTENT_VETO_RE = re.compile(
    r"\b(?:fix|edit|modify|update|change|add|create|write|implement|refactor|rename|"
    r"remove|delete|drop|replace|convert|extract|annotate|insert|append|patch|rewrite|"
    r"deduplicate|migrate|bump|revert|commit|make\s+\w+\s+return)\b",
    re.I,
)

# Read-only question signals (only evaluated when `_EDIT_INTENT_VETO_RE` does not match).
_ASK_HEURISTIC_RULES: list[tuple[re.Pattern[str], float, str]] = [
    (
        re.compile(r"\b(?:explain|describe|summarize|walk\s+(?:me\s+)?through|overview)\b", re.I),
        3.5,
        "read-only explanation request",
    ),
    (
        re.compile(
            r"^\s*(?:can\s+you\s+|could\s+you\s+|please\s+)?"
            r"(?:what|why|how|where|which|who|does|do|is|are)\b",
            re.I,
        ),
        3.0,
        "interrogative question",
    ),
    (
        re.compile(
            r"\b(?:what\s+(?:does|is|are|happens|files?)|how\s+(?:does|do|is|are)|"
            r"why\s+(?:does|do|is|are)|where\s+(?:is|are))\b",
            re.I,
        ),
        2.5,
        "code inquiry",
    ),
    (
        re.compile(r"\b(?:show\s+me|list\s+(?:all|the)|find\s+(?:all|where)|tell\s+me)\b", re.I),
        2.5,
        "read-only lookup",
    ),
    (re.compile(r"\?\s*$"), 1.0, "question mark"),
]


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
    "create_file": [
        (
            re.compile(r"\b(?:create|write|add)\s+(?:a\s+)?new\s+(?:file|script|module)\b", re.I),
            4.0,
            "create new file/module",
        ),
        (
            re.compile(r"\bcreate\s+[\w./-]+\.py\b", re.I),
            3.5,
            "create named python file",
        ),
        (
            re.compile(r"\bfrom\s+scratch\b", re.I),
            2.0,
            "from scratch",
        ),
    ],
}

_MENTIONED_FILE_RE = re.compile(r"\b([\w./-]+\.py)\b")


def select_edit_strategy_for_context(
    workspace: Workspace,
    instruction: str,
    *,
    max_context_tokens: int,
    max_tokens_cap: int = DEFAULT_ADAPTIVE_MAX_TOKENS_CAP,
    ctx_ratio: float = DEFAULT_WHOLE_FILE_CTX_RATIO,
) -> tuple[EditStrategyName, str]:
    """Choose `whole_file` vs. `search_replace` from target token size vs. context ceiling.

    Uses `whole_file` when target file(s) fit cleanly within `ctx_ratio * max_context_tokens`
    AND within a single completion (`max_tokens_cap`), otherwise falls back to `search_replace`
    so large files never blow the context window or truncate mid-JSON.
    """
    candidates: list[Path] = []
    for raw in _MENTIONED_FILE_RE.findall(instruction):
        try:
            resolved = workspace.resolve_path(raw)
        except PathContainmentError:
            continue
        if resolved.exists() and resolved.is_file():
            candidates.append(resolved)

    if not candidates:
        candidates = [p for p in _iter_files(workspace.root) if p.suffix == ".py"]

    if not candidates:
        return "whole_file", "no existing python files -> whole_file"

    max_file_tokens = 0
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        est = max(1, math.ceil(len(text) / DEFAULT_CHARS_PER_TOKEN))
        if est > max_file_tokens:
            max_file_tokens = est

    ctx_ceiling = int(max_context_tokens * ctx_ratio)
    fits_ctx = max_file_tokens <= ctx_ceiling
    fits_output = (int(max_file_tokens * 1.4) + 192) <= max_tokens_cap

    if fits_ctx and fits_output:
        return (
            "whole_file",
            f"target ~{max_file_tokens} tok <= {int(ctx_ratio * 100)}% of {max_context_tokens} ctx",
        )
    return (
        "search_replace",
        f"target ~{max_file_tokens} tok exceeds whole_file budget "
        f"(ctx cap {ctx_ceiling}, out cap {max_tokens_cap})",
    )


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

    # Only consider read-only `ask` when no mutation/edit verb appears anywhere in the
    # instruction, preventing false positives on polite edit requests ("Can you fix...?").
    if not _EDIT_INTENT_VETO_RE.search(instruction):
        ask_total = 0.0
        ask_reasons: list[str] = []
        for pattern, weight, label in _ASK_HEURISTIC_RULES:
            if pattern.search(instruction):
                ask_total += weight
                ask_reasons.append(label)
        # Require a clear read-only signal (a bare trailing '?' alone is not enough).
        if ask_total >= 2.5:
            scores["ask"] = ask_total
            matched_reasons["ask"] = ask_reasons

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

    if (
        payload.profile == "general"
        or payload.confidence < min_confidence
        or (payload.profile == "ask" and payload.confidence < ASK_MIN_CONFIDENCE)
    ):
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
    workspace: Workspace | None = None,
    max_context_tokens: int | None = None,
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
    sizing `whole_file` vs. `search_replace` against `max_context_tokens` when a
    workspace is provided. Any explicit user CLI override always takes precedence.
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
        required_conf = ASK_MIN_CONFIDENCE if decision.profile == "ask" else min_confidence
        if decision.confidence < required_conf and decision.profile != "general":
            decision = RouteDecision(
                profile="general",
                confidence=decision.confidence,
                reason=f"below min_confidence ({decision.confidence:.2f}); falling back to general",
                source="fallback",
                wall_time_s=decision.wall_time_s,
            )

    preset = ROUTE_PRESETS[decision.profile]
    chosen_strategy: EditStrategyName = preset.edit_strategy
    if (
        edit_strategy_override is None
        and workspace is not None
        and max_context_tokens is not None
        and not preset.read_only
        and decision.profile != "create_file"
    ):
        chosen_strategy, _ = select_edit_strategy_for_context(
            workspace,
            instruction,
            max_context_tokens=max_context_tokens,
            max_tokens_cap=max(preset.max_tokens, DEFAULT_ADAPTIVE_MAX_TOKENS_CAP),
        )

    return ResolvedRoute(
        mode="routed",
        decision=decision,
        prompt_version=prompt_version_override or preset.prompt_version,
        edit_strategy=edit_strategy_override or chosen_strategy,
        retrieval=retrieval_override or preset.retrieval,
        max_tokens=max_tokens_override if max_tokens_override is not None else preset.max_tokens,
        min_steps=preset.min_steps,
        read_only=preset.read_only,
    )
