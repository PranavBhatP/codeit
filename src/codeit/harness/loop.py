"""Agent loop. Phase 1: one model turn that emits a schema-valid action (no tool exec)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from codeit.actions import action_json_schema, parse_action
from codeit.harness.trace import ToolResult, Trace
from codeit.llm import Backend
from codeit.prompts import load_prompt

PROMPT_VERSION = "system_v1"

# Canned (action, result) pairs standing in for model output when --backend stub.
_FAKE_STEPS = [
    ({"action": "read_file", "path": "example.py"}, "def f(): ..."),
    ({"action": "edit_file", "path": "example.py"}, "edit applied"),
    ({"action": "done"}, "finished"),
]


def run_stub_loop(
    instruction: str,
    trace_dir: Path,
    fail_at: int | None = None,
) -> Path:
    """Run a fake agent loop and return the path of its trace file.

    `fail_at` raises inside that step so the error path of the trace can be tested.
    """
    with Trace(trace_dir, config={"instruction": instruction, "backend": "stub"}) as trace:
        for i, (action, output) in enumerate(_FAKE_STEPS):
            start = time.perf_counter()
            if i == fail_at:
                raise RuntimeError(f"injected failure at step {i}")
            trace.log_step(
                parsed_action=action,
                tool_result=ToolResult(ok=True, output=output),
                wall_time_s=time.perf_counter() - start,
            )
    return trace.path


def run_model_loop(
    instruction: str,
    trace_dir: Path,
    backend: Backend,
    *,
    prompt_version: str = PROMPT_VERSION,
    constrain: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 512,
    config_extra: dict[str, Any] | None = None,
) -> Path:
    """One constrained (or unconstrained) completion → parse → trace. Tools stay Phase 2."""
    schema = action_json_schema() if constrain else None
    config: dict[str, Any] = {
        "instruction": instruction,
        "backend": getattr(backend, "name", type(backend).__name__),
        "model": getattr(backend, "model", None),
        "prompt_version": prompt_version,
        "constrain": constrain,
    }
    if config_extra:
        config.update(config_extra)

    system = load_prompt(prompt_version)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]

    with Trace(trace_dir, config=config) as trace:
        completion = backend.complete(
            messages,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not completion.ok:
            trace.log_step(
                prompt_tokens=completion.prompt_tokens,
                raw_completion=completion.text,
                parsed_action=None,
                tool_result=None,
                wall_time_s=completion.wall_time_s,
                completion_tokens=completion.completion_tokens,
                tokens_per_sec=completion.tokens_per_sec,
                parse_path="failed",
            )
            # finish() is also called by Trace.__exit__; call explicitly so the
            # error message is the backend failure, not a Python exception.
            trace.finish("error", completion.error)
            return trace.path

        action, parse_path = parse_action(
            completion.text or "",
            schema_constrained=completion.schema_constrained,
        )
        trace.log_step(
            prompt_tokens=completion.prompt_tokens,
            raw_completion=completion.text,
            parsed_action=action.model_dump() if action is not None else None,
            tool_result=None,  # Phase 1: emit only
            wall_time_s=completion.wall_time_s,
            completion_tokens=completion.completion_tokens,
            tokens_per_sec=completion.tokens_per_sec,
            parse_path=parse_path,
        )
        if action is None:
            trace.finish("error", "failed to parse action from model output")
    return trace.path
