"""Active-model git commit message generator.

Always uses the currently loaded active backend/model so 6GB VRAM cards never pay
a model-eviction + cold-reload penalty just to draft a 25-token commit message.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from codeit.harness.context import truncate_head_tail
from codeit.llm.base import Backend
from codeit.prompts import load_prompt

COMMIT_PROMPT_VERSION = "commit_msg_v1"
DEFAULT_COMMIT_DIFF_CHARS = 3_000
DEFAULT_COMMIT_MAX_TOKENS = 160

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class CommitMessage(BaseModel):
    subject: str = Field(..., min_length=1)
    body: str | None = None

    def format(self) -> str:
        subj = " ".join(self.subject.strip().splitlines()).strip().rstrip(".")
        if len(subj) > 72:
            subj = subj[:72].rstrip()
        body_clean = self.body.strip() if self.body and self.body.strip() else None
        if body_clean:
            return f"{subj}\n\n{body_clean}"
        return subj


@dataclass(frozen=True)
class CommitGenerationResult:
    ok: bool
    message: CommitMessage | None
    error: str | None
    prompt_version: str
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    wall_time_s: float


def _parse_commit_message(raw_text: str) -> CommitMessage | None:
    text = raw_text.strip()
    if not text:
        return None

    candidates = [text]
    for match in _FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(text[brace_start : brace_end + 1])

    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            try:
                return CommitMessage.model_validate(data)
            except ValidationError:
                continue

    # Plain-text fallback when unconstrained/small models emit a bare commit message.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    subject = lines[0].lstrip("-*# ").strip().strip('"').strip("'").rstrip(".")
    if not subject:
        return None
    body = "\n".join(lines[1:]).strip() or None
    return CommitMessage(subject=subject[:72], body=body)


def generate_commit_message(
    backend: Backend,
    *,
    diff_text: str,
    diff_stat: str,
    instruction: str,
    max_diff_chars: int = DEFAULT_COMMIT_DIFF_CHARS,
    constrain: bool = True,
    prompt_version: str = COMMIT_PROMPT_VERSION,
) -> CommitGenerationResult:
    """Draft a commit message using the active loaded model."""
    system = load_prompt(prompt_version)
    truncated_diff = truncate_head_tail(diff_text.strip(), max_chars=max_diff_chars)

    user_parts = [f"Task instruction:\n{instruction.strip() or '(no instruction recorded)'}"]
    if diff_stat.strip():
        user_parts.append(f"Diff summary:\n{diff_stat.strip()}")
    if truncated_diff:
        user_parts.append(f"Unified diff:\n{truncated_diff}")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    schema = CommitMessage.model_json_schema() if constrain else None
    comp = backend.complete(
        messages,
        schema=schema,
        temperature=0.0,
        max_tokens=DEFAULT_COMMIT_MAX_TOKENS,
        stream=False,
    )
    model_name = comp.model or getattr(backend, "model", None)
    if not comp.ok:
        return CommitGenerationResult(
            ok=False,
            message=None,
            error=comp.error or "commit message generation failed",
            prompt_version=prompt_version,
            model=model_name,
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            wall_time_s=comp.wall_time_s,
        )

    parsed = _parse_commit_message(comp.text or "")
    if parsed is None:
        return CommitGenerationResult(
            ok=False,
            message=None,
            error="failed to parse commit message from model output",
            prompt_version=prompt_version,
            model=model_name,
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            wall_time_s=comp.wall_time_s,
        )

    return CommitGenerationResult(
        ok=True,
        message=parsed,
        error=None,
        prompt_version=prompt_version,
        model=model_name,
        prompt_tokens=comp.prompt_tokens,
        completion_tokens=comp.completion_tokens,
        wall_time_s=comp.wall_time_s,
    )
