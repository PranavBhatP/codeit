"""Agent loop.

Phase 1 (`repo_dir=None`): one model turn that emits a schema-valid action (no tool exec).
Phase 2 (`repo_dir` set): bounded multi-turn loop executing real tools inside a clean
git working copy.
Phase 3: automatic post-edit verification, done gating, explicit multi-dimensional
budgets, ContextManager (token accounting + head/tail truncation + stale eviction),
and tree-sitter symbol retrieval.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from codeit.actions import (
    DEFAULT_EDIT_STRATEGY,
    Action,
    Done,
    EditFileSearchReplace,
    EditFileUdiff,
    EditFileWholeFile,
    EditStrategyName,
    ReadFile,
    RunCommand,
    Search,
    action_json_schema,
    parse_action,
)
from codeit.harness.budget import DEFAULT_MAX_STEPS, BudgetConfig, BudgetTracker
from codeit.harness.context import ContextManager
from codeit.harness.guards import LoopGuard
from codeit.harness.router import (
    DEFAULT_ROUTER_BACKEND,
    DEFAULT_RUN_MODE,
    RouterBackend,
    RunMode,
    resolve_route,
)
from codeit.harness.trace import ToolResult, Trace
from codeit.harness.verify import run_verification
from codeit.llm import Backend
from codeit.prompts import load_prompt
from codeit.tools import (
    DEFAULT_RETRIEVAL_MODE,
    RetrievalMode,
    Workspace,
    dispatch_action,
    get_edit_strategy,
)

PROMPT_VERSION = "system_v1"
PHASE2_PROMPT_VERSION = "system_v2"
PHASE3_PROMPT_VERSION = "system_v3"

# Canned (action, result) pairs standing in for model output when --backend stub.
_FAKE_STEPS = [
    ({"action": "read_file", "path": "example.py"}, "def f(): ..."),
    ({"action": "edit_file", "path": "example.py"}, "edit applied"),
    ({"action": "done"}, "finished"),
]


def _summarize_turn(
    step_idx: int,
    action: Action | None,
    tool_result: ToolResult,
    verify_result: ToolResult | None,
) -> str:
    if action is None:
        return f"step {step_idx}: parse_error"
    if isinstance(action, ReadFile):
        desc = f"read_file({action.path})"
    elif isinstance(action, Search):
        desc = f"search({action.query!r})"
    elif isinstance(action, (EditFileSearchReplace, EditFileWholeFile)):
        desc = f"edit_file({action.path})"
    elif isinstance(action, EditFileUdiff):
        desc = "edit_file(udiff)"
    elif isinstance(action, RunCommand):
        desc = f"run_command({action.argv[:2]})"
    elif isinstance(action, Done):
        desc = "done"
    else:
        desc = action.action
    status = "ok" if tool_result.ok else "fail"
    if verify_result is not None:
        v_status = "PASS" if verify_result.ok else "FAIL"
        return f"step {step_idx}: {desc} -> {status} | verify={v_status}"
    return f"step {step_idx}: {desc} -> {status}"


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
    mode: RunMode = DEFAULT_RUN_MODE,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    edit_strategy: EditStrategyName | None = None,
    retrieval: RetrievalMode | None = None,
    verify_argv: list[str] | None = None,
    prompt_version: str | None = None,
    constrain: bool = True,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    budget: BudgetConfig | None = None,
    require_clean: bool = True,
    revert_on_failure: bool = True,
    config_extra: dict[str, Any] | None = None,
) -> Path:
    """Run the model loop and return the path of its JSONL trace.

    When `repo_dir` is None, runs in Phase 1 emit-only single-turn mode.
    When `repo_dir` is provided, executes tools against that git working copy with
    explicit budgets, context management, optional task routing (`mode="routed"`),
    and optional automatic verification.
    """
    workspace = Workspace(repo_dir) if repo_dir is not None else None
    has_instruction = bool(instruction and instruction.strip())
    # Never invoke an LLM router if the instruction is blank or workspace is absent
    # (Phase 1 single-turn mode) — also preserves KV prefix stability by routing once
    # upfront before Turn 0.
    effective_mode: RunMode = mode if (workspace is not None and has_instruction) else "direct"
    resolved = resolve_route(
        instruction,
        mode=effective_mode,
        router_backend=router_backend,
        backend=backend,
        constrain=constrain,
        default_prompt_version=PHASE3_PROMPT_VERSION if workspace is not None else PROMPT_VERSION,
        default_edit_strategy=DEFAULT_EDIT_STRATEGY,
        default_retrieval=DEFAULT_RETRIEVAL_MODE,
        default_max_tokens=512,
        prompt_version_override=prompt_version,
        edit_strategy_override=edit_strategy,
        retrieval_override=retrieval,
        max_tokens_override=max_tokens,
    )

    active_strategy = resolved.edit_strategy
    active_retrieval = resolved.retrieval
    active_prompt = resolved.prompt_version
    active_max_tokens = resolved.max_tokens

    strategy = get_edit_strategy(active_strategy)
    schema = action_json_schema(edit_strategy=active_strategy) if constrain else None
    budget_cfg = budget or BudgetConfig(max_steps=max_steps)

    config: dict[str, Any] = {
        "instruction": instruction,
        "backend": getattr(backend, "name", type(backend).__name__),
        "model": getattr(backend, "model", None),
        "mode": resolved.mode,
        "router_backend": router_backend if mode == "routed" else None,
        "route_profile": resolved.decision.profile,
        "route_source": resolved.decision.source,
        "route_confidence": resolved.decision.confidence,
        "route_reason": resolved.decision.reason,
        "route_wall_time_s": round(resolved.decision.wall_time_s, 6),
        "prompt_version": active_prompt,
        "edit_strategy": active_strategy,
        "retrieval": active_retrieval,
        "constrain": constrain,
        "max_tokens": active_max_tokens,
        "max_steps": budget_cfg.max_steps if workspace is not None else 1,
        "max_edit_retries": budget_cfg.max_edit_retries,
        "max_total_tokens": budget_cfg.max_total_tokens,
        "max_wall_time_s": budget_cfg.max_wall_time_s,
        "max_context_tokens": budget_cfg.max_context_tokens,
    }
    if verify_argv:
        config["verify_argv"] = verify_argv
    if workspace is not None:
        config["repo_dir"] = str(workspace.root)
        config["head_sha"] = workspace.head_sha()
    if config_extra:
        config.update(config_extra)

    system = load_prompt(active_prompt, edit_file_spec=strategy.prompt_spec)

    with Trace(trace_dir, config=config) as trace:
        if not instruction or not instruction.strip():
            trace.finish(
                "error",
                "instruction must not be empty",
                failure_category="runtime_error",
            )
            return trace.path

        if workspace is not None and require_clean:
            if not workspace.is_git_repo():
                trace.finish(
                    "error",
                    f"not a git repository: {workspace.root}",
                    failure_category="runtime_error",
                )
                return trace.path
            if not workspace.is_clean():
                trace.finish(
                    "error",
                    f"working tree is not clean: {workspace.root} "
                    "(commit or stash changes before running codeit)",
                    failure_category="runtime_error",
                )
                return trace.path

        # Phase 1 emit-only path: single turn, no tool execution.
        if workspace is None:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": instruction},
            ]
            completion = backend.complete(
                messages,
                schema=schema,
                temperature=temperature,
                max_tokens=active_max_tokens,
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
                trace.finish("error", completion.error, failure_category="runtime_error")
                return trace.path

            action, parse_path = parse_action(
                completion.text or "",
                schema_constrained=completion.schema_constrained,
                edit_strategy=active_strategy,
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
                trace.finish(
                    "error",
                    "failed to parse action from model output",
                    failure_category="bad_edit_format",
                )
            return trace.path

        # Phase 3–4 verification, context-managed, loop-guarded multi-turn loop.
        tracker = BudgetTracker(budget_cfg)
        ctx = ContextManager(
            system,
            instruction,
            max_context_tokens=budget_cfg.max_context_tokens,
        )
        guard = LoopGuard(
            max_identical_actions=budget_cfg.max_identical_actions,
            max_oscillations=budget_cfg.max_oscillations,
            max_consecutive_edit_failures=budget_cfg.max_consecutive_edit_failures,
            max_consecutive_parse_errors=budget_cfg.max_consecutive_parse_errors,
        )
        last_verify_passed = False
        succeeded = False

        # Run-level rollback guarantee: if the loop terminates in any non-"ok" state
        # (budget/context exhaustion, loop guard halt, backend error, or exception),
        # revert the working copy so no partial edits are left behind.
        try:
            while True:
                exhausted = tracker.exhausted_reason()
                if exhausted is not None:
                    trace.finish("budget_exhausted", exhausted)
                    return trace.path

                messages, est_tokens, evicted_now, ctx_exhausted = ctx.build_messages()
                if ctx_exhausted:
                    trace.finish(
                        "context_exhausted",
                        f"context ~{est_tokens} tokens exceeds "
                        f"max_context_tokens={budget_cfg.max_context_tokens}",
                        failure_category="context_exhausted",
                    )
                    return trace.path

                step_idx = tracker.steps_used
                completion = backend.complete(
                    messages,
                    schema=schema,
                    temperature=temperature,
                    max_tokens=active_max_tokens,
                )
                ctx.calibrate(completion.prompt_tokens)
                tracker.record_step(completion.prompt_tokens, completion.completion_tokens)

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
                        context_tokens_est=est_tokens,
                        evicted_steps=evicted_now,
                    )
                    trace.finish("error", completion.error, failure_category="runtime_error")
                    return trace.path

                action, parse_path = parse_action(
                    completion.text or "",
                    schema_constrained=completion.schema_constrained,
                    edit_strategy=active_strategy,
                )
                if action is None:
                    err_result = ToolResult(
                        ok=False,
                        output=(
                            "Failed to parse your response as a valid JSON action. "
                            "Emit exactly one valid JSON action object."
                        ),
                    )
                    verdict = guard.record_parse_error()
                    trace.log_step(
                        prompt_tokens=completion.prompt_tokens,
                        raw_completion=completion.text,
                        parsed_action=None,
                        tool_result=err_result,
                        wall_time_s=completion.wall_time_s,
                        completion_tokens=completion.completion_tokens,
                        tokens_per_sec=completion.tokens_per_sec,
                        parse_path=parse_path,
                        context_tokens_est=est_tokens,
                        evicted_steps=evicted_now,
                        guard_event=verdict.event,
                    )
                    if verdict.decision == "halt":
                        trace.finish(
                            "loop_detected",
                            verdict.reason,
                            failure_category="bad_edit_format",
                        )
                        return trace.path
                    obs = f"{err_result.output}\n\n{tracker.status_line(est_tokens)}"
                    ctx.add_turn(
                        step=step_idx,
                        assistant_content=completion.text or "",
                        observation_content=obs,
                        summary=_summarize_turn(step_idx, None, err_result, None),
                    )
                    continue

                tool_result = dispatch_action(
                    workspace,
                    action,
                    edit_strategy=strategy,
                    retrieval=active_retrieval,
                )
                verify_result: ToolResult | None = None

                # Auto-verify after any successful edit so the model gets immediate test feedback.
                if (
                    isinstance(action, (EditFileSearchReplace, EditFileUdiff, EditFileWholeFile))
                    and tool_result.ok
                    and verify_argv
                ):
                    verify_result = run_verification(workspace, verify_argv)
                    last_verify_passed = verify_result.ok
                    if not verify_result.ok:
                        tracker.record_failed_verify()

                # Gate `done` on verification when verify_argv is configured — prevents premature
                # exits (e.g. emitting done without editing or after a broken edit).
                if isinstance(action, Done):
                    if not verify_argv or last_verify_passed:
                        trace.log_step(
                            prompt_tokens=completion.prompt_tokens,
                            raw_completion=completion.text,
                            parsed_action=action.model_dump(),
                            tool_result=tool_result,
                            wall_time_s=completion.wall_time_s,
                            completion_tokens=completion.completion_tokens,
                            tokens_per_sec=completion.tokens_per_sec,
                            parse_path=parse_path,
                            verify_result=verify_result,
                            context_tokens_est=est_tokens,
                            evicted_steps=evicted_now,
                        )
                        succeeded = True
                        trace.finish("ok")
                        return trace.path

                    verify_result = run_verification(workspace, verify_argv)
                    last_verify_passed = verify_result.ok
                    if verify_result.ok:
                        trace.log_step(
                            prompt_tokens=completion.prompt_tokens,
                            raw_completion=completion.text,
                            parsed_action=action.model_dump(),
                            tool_result=tool_result,
                            wall_time_s=completion.wall_time_s,
                            completion_tokens=completion.completion_tokens,
                            tokens_per_sec=completion.tokens_per_sec,
                            parse_path=parse_path,
                            verify_result=verify_result,
                            context_tokens_est=est_tokens,
                            evicted_steps=evicted_now,
                        )
                        succeeded = True
                        trace.finish("ok")
                        return trace.path

                    tracker.record_failed_verify()
                    tool_result = ToolResult(
                        ok=False,
                        output=(
                            "Cannot finish yet: verification failed. "
                            "Inspect the error, revise your edit, and retry."
                        ),
                    )

                verdict = guard.record_action(action, tool_ok=tool_result.ok)
                trace.log_step(
                    prompt_tokens=completion.prompt_tokens,
                    raw_completion=completion.text,
                    parsed_action=action.model_dump(),
                    tool_result=tool_result,
                    wall_time_s=completion.wall_time_s,
                    completion_tokens=completion.completion_tokens,
                    tokens_per_sec=completion.tokens_per_sec,
                    parse_path=parse_path,
                    verify_result=verify_result,
                    context_tokens_est=est_tokens,
                    evicted_steps=evicted_now,
                    guard_event=verdict.event,
                )

                if verdict.decision == "halt":
                    cat = "bad_edit_format" if verdict.event == "halt:edit_failures" else "loop"
                    trace.finish("loop_detected", verdict.reason, failure_category=cat)
                    return trace.path

                obs_parts = [f"Tool result (ok={tool_result.ok}):\n{tool_result.output}"]
                if verify_result is not None:
                    v_label = "PASSED" if verify_result.ok else "FAILED"
                    obs_parts.append(f"Verification ({v_label}):\n{verify_result.output}")
                if verdict.decision == "nudge" and verdict.reason:
                    obs_parts.append(f"[Loop guard: {verdict.reason}]")
                obs_parts.append(tracker.status_line(est_tokens))
                ctx.add_turn(
                    step=step_idx,
                    assistant_content=completion.text or "",
                    observation_content="\n\n".join(obs_parts),
                    summary=_summarize_turn(step_idx, action, tool_result, verify_result),
                )
        finally:
            if revert_on_failure and not succeeded:
                workspace.revert()
