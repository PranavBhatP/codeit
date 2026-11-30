"""Agent loop.

Phase 1 (`repo_dir=None`): one model turn that emits a schema-valid action (no tool exec).
Phase 2 (`repo_dir` set): bounded multi-turn loop executing real tools inside a clean
git working copy, logging every step to JSONL.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from codeit.actions import (
    DEFAULT_EDIT_STRATEGY,
    Done,
    EditStrategyName,
    action_json_schema,
    parse_action,
)
from codeit.harness.trace import ToolResult, Trace
from codeit.llm import Backend
from codeit.prompts import load_prompt
from codeit.tools import Workspace, dispatch_action, get_edit_strategy

PROMPT_VERSION = "system_v1"
PHASE2_PROMPT_VERSION = "system_v2"
DEFAULT_MAX_STEPS = 8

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
    repo_dir: Path | None = None,
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    prompt_version: str | None = None,
    constrain: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_steps: int = DEFAULT_MAX_STEPS,
    require_clean: bool = True,
    config_extra: dict[str, Any] | None = None,
) -> Path:
    """Run the model loop and return the path of its JSONL trace.

    When `repo_dir` is None, runs in Phase 1 emit-only single-turn mode.
    When `repo_dir` is provided, executes tools against that git working copy for up
    to `max_steps` turns until the model emits `done`.
    """
    strategy = get_edit_strategy(edit_strategy)
    resolved_prompt = prompt_version or (
        PHASE2_PROMPT_VERSION if repo_dir is not None else PROMPT_VERSION
    )
    schema = action_json_schema(edit_strategy=edit_strategy) if constrain else None

    workspace = Workspace(repo_dir) if repo_dir is not None else None
    config: dict[str, Any] = {
        "instruction": instruction,
        "backend": getattr(backend, "name", type(backend).__name__),
        "model": getattr(backend, "model", None),
        "prompt_version": resolved_prompt,
        "edit_strategy": edit_strategy,
        "constrain": constrain,
        "max_steps": max_steps if workspace is not None else 1,
    }
    if workspace is not None:
        config["repo_dir"] = str(workspace.root)
        config["head_sha"] = workspace.head_sha()
    if config_extra:
        config.update(config_extra)

    system = load_prompt(resolved_prompt, edit_file_spec=strategy.prompt_spec)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]

    with Trace(trace_dir, config=config) as trace:
        if workspace is not None and require_clean:
            if not workspace.is_git_repo():
                trace.finish("error", f"not a git repository: {workspace.root}")
                return trace.path
            if not workspace.is_clean():
                trace.finish(
                    "error",
                    f"working tree is not clean: {workspace.root} "
                    "(commit or stash changes before running codeit)",
                )
                return trace.path

        # Phase 1 emit-only path: single turn, no tool execution.
        if workspace is None:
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
                trace.finish("error", completion.error)
                return trace.path

            action, parse_path = parse_action(
                completion.text or "",
                schema_constrained=completion.schema_constrained,
                edit_strategy=edit_strategy,
            )
            trace.log_step(
                prompt_tokens=completion.prompt_tokens,
                raw_completion=completion.text,
                parsed_action=action.model_dump() if action is not None else None,
                tool_result=None,
                wall_time_s=completion.wall_time_s,
                completion_tokens=completion.completion_tokens,
                tokens_per_sec=completion.tokens_per_sec,
                parse_path=parse_path,
            )
            if action is None:
                trace.finish("error", "failed to parse action from model output")
            return trace.path

        # Phase 2 multi-turn tool-execution loop.
        for _ in range(max_steps):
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
                trace.finish("error", completion.error)
                return trace.path

            action, parse_path = parse_action(
                completion.text or "",
                schema_constrained=completion.schema_constrained,
                edit_strategy=edit_strategy,
            )
            if action is None:
                err_result = ToolResult(
                    ok=False,
                    output=(
                        "Failed to parse your response as a valid JSON action. "
                        "Emit exactly one valid JSON action object."
                    ),
                )
                trace.log_step(
                    prompt_tokens=completion.prompt_tokens,
                    raw_completion=completion.text,
                    parsed_action=None,
                    tool_result=err_result,
                    wall_time_s=completion.wall_time_s,
                    completion_tokens=completion.completion_tokens,
                    tokens_per_sec=completion.tokens_per_sec,
                    parse_path=parse_path,
                )
                messages.append({"role": "assistant", "content": completion.text or ""})
                messages.append({"role": "user", "content": err_result.output})
                continue

            tool_result = dispatch_action(workspace, action, edit_strategy=strategy)
            trace.log_step(
                prompt_tokens=completion.prompt_tokens,
                raw_completion=completion.text,
                parsed_action=action.model_dump(),
                tool_result=tool_result,
                wall_time_s=completion.wall_time_s,
                completion_tokens=completion.completion_tokens,
                tokens_per_sec=completion.tokens_per_sec,
                parse_path=parse_path,
            )
            if isinstance(action, Done):
                trace.finish("ok")
                return trace.path

            messages.append({"role": "assistant", "content": completion.text or ""})
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool result (ok={tool_result.ok}):\n{tool_result.output}",
                }
            )

        trace.finish("budget_exhausted", f"reached max_steps={max_steps}")
    return trace.path
