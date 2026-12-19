"""Agent loop.

Phase 1 (`repo_dir=None`): one model turn that emits a schema-valid action (no tool exec).
Phase 2 (`repo_dir` set): bounded multi-turn loop executing real tools inside a clean
git working copy.
Phase 3: automatic post-edit verification, done gating, explicit multi-dimensional
budgets, ContextManager (token accounting + head/tail truncation + stale eviction),
and tree-sitter symbol retrieval.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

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
from codeit.harness.budget import (
    DEFAULT_MAX_STEPS,
    BudgetConfig,
    BudgetTracker,
    compute_turn_max_tokens,
    resolve_context_limit,
)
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
    PathContainmentError,
    RetrievalMode,
    Workspace,
    dispatch_action,
    get_edit_strategy,
)
from codeit.tools.edits.whole_file import WholeFileStrategy
from codeit.ui.events import (
    EventSink,
    RunFinished,
    RunStarted,
    StepCompleted,
    StepStarted,
    TokenDelta,
)

PROMPT_VERSION = "system_v1"
PHASE2_PROMPT_VERSION = "system_v2"
PHASE3_PROMPT_VERSION = "system_v3"

# Blanket default is `done`: run verification once the model finishes all edits
# (multi-file or multi-hunk) and emits `done`, avoiding premature failures between edits.
VerifyMode = Literal["done", "edit"]
DEFAULT_VERIFY_MODE: VerifyMode = "done"

# Allow whole_file to remove/rename top-level symbols only when the task asks for it.
_ALLOW_SYMBOL_REMOVAL_RE = re.compile(
    r"\b(?:rename|remove|delete|drop|replace|convert)\b",
    re.I,
)


# Canned (action, result) pairs standing in for model output when --backend stub.
_FAKE_STEPS = [
    ({"action": "read_file", "path": "example.py"}, "def f(): ..."),
    ({"action": "edit_file", "path": "example.py"}, "edit applied"),
    ({"action": "done"}, "finished"),
]


def _action_summary(action: Action | None) -> str:
    if action is None:
        return ""
    if isinstance(action, ReadFile):
        if action.start_line or action.end_line:
            s = action.start_line or 1
            e = action.end_line or "EOF"
            return f"{action.path}:{s}-{e}"
        return action.path
    if isinstance(action, Search):
        loc = f" in {action.path}" if action.path else ""
        return f"{action.query!r}{loc}"
    if isinstance(action, (EditFileSearchReplace, EditFileWholeFile)):
        return action.path
    if isinstance(action, EditFileUdiff):
        return "(udiff)"
    if isinstance(action, RunCommand):
        return " ".join(action.argv)
    if isinstance(action, Done):
        return action.summary or ""
    return ""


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
    verify_on: VerifyMode = DEFAULT_VERIFY_MODE,
    prompt_version: str | None = None,
    constrain: bool = True,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    auto_context_limit: bool = False,
    on_token: Callable[[str], None] | None = None,
    sink: EventSink | None = None,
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
    optional dynamic context sizing (`auto_context_limit=True`), and optional
    automatic verification.
    """
    workspace = Workspace(repo_dir) if repo_dir is not None else None
    has_instruction = bool(instruction and instruction.strip())

    # Resolve context ceiling BEFORE routing so routed edit-strategy selection
    # (whole_file vs. search_replace) scales directly with max_context_tokens.
    budget_cfg = budget or BudgetConfig(max_steps=max_steps)
    if workspace is not None and auto_context_limit:
        probed_ctx, ctx_source = resolve_context_limit(
            backend,
            explicit_limit=None,
            auto_probe=True,
            completion_reserve=max(max_tokens or 512, 1_024),
            default_limit=budget_cfg.max_context_tokens,
        )
        budget_cfg = budget_cfg.model_copy(update={"max_context_tokens": probed_ctx})
    else:
        ctx_source = "default"

    # Never invoke an LLM router if the instruction is blank or workspace is absent
    # (Phase 1 single-turn mode) — also preserves KV prefix stability by routing once
    # upfront before Turn 0.
    effective_mode: RunMode = mode if (workspace is not None and has_instruction) else "direct"
    resolved = resolve_route(
        instruction,
        mode=effective_mode,
        router_backend=router_backend,
        backend=backend,
        workspace=workspace,
        max_context_tokens=budget_cfg.max_context_tokens,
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

    if active_strategy == "whole_file":
        allow_removal = resolved.decision.profile == "refactor" or bool(
            _ALLOW_SYMBOL_REMOVAL_RE.search(instruction or "")
        )
        strategy = WholeFileStrategy(allow_symbol_removal=allow_removal)
    else:
        strategy = get_edit_strategy(active_strategy)
    schema = action_json_schema(edit_strategy=active_strategy) if constrain else None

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
        "stream": stream,
        "adaptive_max_tokens": adaptive_max_tokens,
        "max_tokens": active_max_tokens,
        "max_steps": budget_cfg.max_steps if workspace is not None else 1,
        "max_edit_retries": budget_cfg.max_edit_retries,
        "max_total_tokens": budget_cfg.effective_max_total_tokens,
        "max_wall_time_s": budget_cfg.max_wall_time_s,
        "max_context_tokens": budget_cfg.max_context_tokens,
        "context_limit_source": ctx_source,
    }
    if verify_argv:
        config["verify_argv"] = verify_argv
        config["verify_mode"] = verify_on
    if workspace is not None:
        config["repo_dir"] = str(workspace.root)
        config["head_sha"] = workspace.head_sha()
    if config_extra:
        config.update(config_extra)

    system = load_prompt(active_prompt, edit_file_spec=strategy.prompt_spec)

    if sink is not None and workspace is not None:
        sink.emit(
            RunStarted(
                instruction=instruction,
                repo_name=workspace.root.name,
                head_sha=config.get("head_sha"),
                backend=str(config["backend"]),
                model=config.get("model"),
                mode=resolved.mode,
                route_profile=resolved.decision.profile,
                route_source=resolved.decision.source,
                route_confidence=resolved.decision.confidence,
                route_reason=resolved.decision.reason,
                prompt_version=active_prompt,
                edit_strategy=active_strategy,
                retrieval=active_retrieval,
                max_steps=budget_cfg.max_steps,
                max_edit_retries=budget_cfg.max_edit_retries,
                max_context_tokens=budget_cfg.max_context_tokens,
                context_limit_source=ctx_source,
            )
        )

    with Trace(trace_dir, config=config) as trace:
        if not instruction or not instruction.strip():
            err = "instruction must not be empty"
            trace.finish("error", err, failure_category="runtime_error")
            if sink is not None:
                sink.emit(
                    RunFinished(
                        status="error",
                        error=err,
                        trace_path=str(trace.path),
                        diff_stat="",
                        total_steps=0,
                        total_tokens=0,
                        total_wall_s=0.0,
                        mean_ttft_s=None,
                        mean_decode_tok_s=None,
                    )
                )
            return trace.path

        if workspace is not None and require_clean:
            if not workspace.is_git_repo():
                err = f"not a git repository: {workspace.root}"
                trace.finish("error", err, failure_category="runtime_error")
                if sink is not None:
                    sink.emit(
                        RunFinished(
                            status="error",
                            error=err,
                            trace_path=str(trace.path),
                            diff_stat="",
                            total_steps=0,
                            total_tokens=0,
                            total_wall_s=0.0,
                            mean_ttft_s=None,
                            mean_decode_tok_s=None,
                        )
                    )
                return trace.path
            if not workspace.is_clean():
                err = (
                    f"working tree is not clean: {workspace.root} "
                    "(commit or stash changes before running codeit)"
                )
                trace.finish("error", err, failure_category="runtime_error")
                if sink is not None:
                    sink.emit(
                        RunFinished(
                            status="error",
                            error=err,
                            trace_path=str(trace.path),
                            diff_stat="",
                            total_steps=0,
                            total_tokens=0,
                            total_wall_s=0.0,
                            mean_ttft_s=None,
                            mean_decode_tok_s=None,
                        )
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
                stream=stream,
                on_token=on_token,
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
                    ttft_s=completion.ttft_s,
                    decode_tok_s=completion.decode_tok_s,
                    cached_tokens=completion.cached_tokens,
                    turn_max_tokens=active_max_tokens,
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
                ttft_s=completion.ttft_s,
                decode_tok_s=completion.decode_tok_s,
                cached_tokens=completion.cached_tokens,
                turn_max_tokens=active_max_tokens,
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
        has_unverified_edits = False
        read_files: set[Path] = set()
        succeeded = False
        max_read_tokens = 0
        final_status = "error"
        final_error: str | None = None
        ttft_samples: list[float] = []
        decode_samples: list[float] = []

        # Run-level rollback guarantee: if the loop terminates in any non-"ok" state
        # (budget/context exhaustion, loop guard halt, backend error, or exception),
        # revert the working copy so no partial edits are left behind.
        try:
            while True:
                exhausted = tracker.exhausted_reason()
                if exhausted is not None:
                    # Under deferred verification (`verify_mode="done"`), if the model finished
                    # its final edit on the last allowed step without a turn left to emit `done`,
                    # run one authoritative verification before reverting a potentially passing fix.
                    if (
                        verify_argv
                        and verify_on == "done"
                        and has_unverified_edits
                        and not last_verify_passed
                        and exhausted.startswith("reached max_steps")
                    ):
                        final_verify = run_verification(workspace, verify_argv)
                        has_unverified_edits = False
                        trace.log_step(
                            prompt_tokens=None,
                            raw_completion=None,
                            parsed_action={"action": "done", "summary": "auto-verify at max_steps"},
                            tool_result=ToolResult(
                                ok=final_verify.ok,
                                output="auto-verified unverified edits at max_steps",
                            ),
                            wall_time_s=0.0,
                            verify_result=final_verify,
                            context_tokens_est=0,
                            evicted_steps=0,
                        )
                        if final_verify.ok:
                            succeeded = True
                            final_status, final_error = "ok", None
                            trace.finish("ok")
                            return trace.path
                    final_status, final_error = "budget_exhausted", exhausted
                    trace.finish("budget_exhausted", exhausted)
                    return trace.path

                messages, est_tokens, evicted_now, ctx_exhausted = ctx.build_messages()
                prefix_invalidated = ctx.last_prefix_invalidated
                if ctx_exhausted:
                    final_status = "context_exhausted"
                    final_error = (
                        f"context ~{est_tokens} tokens exceeds "
                        f"max_context_tokens={budget_cfg.max_context_tokens}"
                    )
                    trace.finish(
                        "context_exhausted",
                        final_error,
                        failure_category="context_exhausted",
                    )
                    return trace.path

                step_idx = tracker.steps_used
                if sink is not None:
                    sink.emit(
                        StepStarted(
                            step=step_idx,
                            max_steps=budget_cfg.max_steps,
                            est_context_tokens=est_tokens,
                            max_context_tokens=budget_cfg.max_context_tokens,
                            prefix_invalidated=prefix_invalidated,
                            evicted_steps=evicted_now,
                        )
                    )

                def _emit_delta(
                    delta: str,
                    _step: int = step_idx,
                ) -> None:
                    if on_token is not None:
                        on_token(delta)
                    if sink is not None:
                        sink.emit(TokenDelta(step=_step, delta=delta))

                turn_max_tokens = compute_turn_max_tokens(
                    base_max_tokens=active_max_tokens,
                    edit_strategy=active_strategy,
                    last_read_tokens=max_read_tokens,
                    adaptive=adaptive_max_tokens,
                )
                completion = backend.complete(
                    messages,
                    schema=schema,
                    temperature=temperature,
                    max_tokens=turn_max_tokens,
                    stream=stream,
                    on_token=_emit_delta if (on_token is not None or sink is not None) else None,
                )
                ctx.calibrate(completion.prompt_tokens)
                tracker.record_step(completion.prompt_tokens, completion.completion_tokens)
                if completion.ttft_s is not None:
                    ttft_samples.append(completion.ttft_s)
                if completion.decode_tok_s is not None:
                    decode_samples.append(completion.decode_tok_s)

                if not completion.ok:
                    final_status, final_error = "error", completion.error
                    trace.log_step(
                        prompt_tokens=completion.prompt_tokens,
                        raw_completion=completion.text,
                        parsed_action=None,
                        tool_result=None,
                        wall_time_s=completion.wall_time_s,
                        completion_tokens=completion.completion_tokens,
                        tokens_per_sec=completion.tokens_per_sec,
                        ttft_s=completion.ttft_s,
                        decode_tok_s=completion.decode_tok_s,
                        cached_tokens=completion.cached_tokens,
                        prefix_invalidated=prefix_invalidated,
                        turn_max_tokens=turn_max_tokens,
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
                        ttft_s=completion.ttft_s,
                        decode_tok_s=completion.decode_tok_s,
                        cached_tokens=completion.cached_tokens,
                        prefix_invalidated=prefix_invalidated,
                        turn_max_tokens=turn_max_tokens,
                        parse_path=parse_path,
                        context_tokens_est=est_tokens,
                        evicted_steps=evicted_now,
                        guard_event=verdict.event,
                    )
                    if sink is not None:
                        sink.emit(
                            StepCompleted(
                                step=step_idx,
                                action_name=None,
                                action_summary="",
                                thought=None,
                                tool_ok=False,
                                tool_output=err_result.output,
                                diff_text=None,
                                verify_ok=None,
                                verify_output=None,
                                guard_event=verdict.event,
                                guard_reason=verdict.reason,
                                ttft_s=completion.ttft_s,
                                decode_tok_s=completion.decode_tok_s,
                                tokens_per_sec=completion.tokens_per_sec,
                                wall_time_s=completion.wall_time_s,
                                steps_used=tracker.steps_used,
                                max_steps=budget_cfg.max_steps,
                                retries_used=tracker.edit_retries_used,
                                max_retries=budget_cfg.max_edit_retries,
                                context_tokens_est=est_tokens,
                                max_context_tokens=budget_cfg.max_context_tokens,
                            )
                        )
                    if verdict.decision == "halt":
                        final_status, final_error = "loop_detected", verdict.reason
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

                # Guard against blind whole_file overwrites of existing files that haven't been
                # read in this session. New-file creation (target does not exist) is allowed.
                unread_whole_file_err: ToolResult | None = None
                if isinstance(action, EditFileWholeFile):
                    try:
                        target_path = workspace.resolve_path(action.path)
                    except PathContainmentError:
                        target_path = None
                    if (
                        target_path is not None
                        and target_path.exists()
                        and target_path.is_file()
                        and target_path not in read_files
                    ):
                        unread_whole_file_err = ToolResult(
                            ok=False,
                            output=(
                                f"edit rejected: read '{action.path}' with read_file before "
                                "overwriting an existing file (file was not modified)"
                            ),
                        )

                if unread_whole_file_err is not None:
                    tool_result = unread_whole_file_err
                else:
                    tool_result = dispatch_action(
                        workspace,
                        action,
                        edit_strategy=strategy,
                        retrieval=active_retrieval,
                    )
                if isinstance(action, ReadFile) and tool_result.ok:
                    try:
                        read_files.add(workspace.resolve_path(action.path))
                    except PathContainmentError:
                        pass
                    max_read_tokens = max(
                        max_read_tokens, ctx.estimate_message_tokens(tool_result.output)
                    )

                edit_diff: str | None = None
                is_edit = isinstance(
                    action, (EditFileSearchReplace, EditFileUdiff, EditFileWholeFile)
                )
                if is_edit and tool_result.ok:
                    if isinstance(action, (EditFileSearchReplace, EditFileWholeFile)):
                        try:
                            read_files.add(workspace.resolve_path(action.path))
                        except PathContainmentError:
                            pass
                    if sink is not None:
                        edit_path = (
                            action.path
                            if isinstance(action, (EditFileSearchReplace, EditFileWholeFile))
                            else None
                        )
                        edit_diff = workspace.diff(edit_path)

                verify_result: ToolResult | None = None

                # Post-edit verification: eager (`edit`) runs immediately after each edit;
                # deferred (`done`) waits until the model emits `done` so multi-file tasks
                # don't burn retries or derail on expected intermediate failures.
                if is_edit and tool_result.ok:
                    last_verify_passed = False
                    if verify_argv:
                        if verify_on == "edit":
                            verify_result = run_verification(workspace, verify_argv)
                            last_verify_passed = verify_result.ok
                            has_unverified_edits = False
                            if not verify_result.ok:
                                tracker.record_failed_verify()
                        else:
                            has_unverified_edits = True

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
                            ttft_s=completion.ttft_s,
                            decode_tok_s=completion.decode_tok_s,
                            cached_tokens=completion.cached_tokens,
                            prefix_invalidated=prefix_invalidated,
                            turn_max_tokens=turn_max_tokens,
                            parse_path=parse_path,
                            verify_result=verify_result,
                            context_tokens_est=est_tokens,
                            evicted_steps=evicted_now,
                        )
                        if sink is not None:
                            sink.emit(
                                StepCompleted(
                                    step=step_idx,
                                    action_name=action.action,
                                    action_summary=_action_summary(action),
                                    thought=action.thought,
                                    tool_ok=tool_result.ok,
                                    tool_output=tool_result.output,
                                    diff_text=None,
                                    verify_ok=verify_result.ok if verify_result else None,
                                    verify_output=verify_result.output if verify_result else None,
                                    guard_event=None,
                                    guard_reason=None,
                                    ttft_s=completion.ttft_s,
                                    decode_tok_s=completion.decode_tok_s,
                                    tokens_per_sec=completion.tokens_per_sec,
                                    wall_time_s=completion.wall_time_s,
                                    steps_used=tracker.steps_used,
                                    max_steps=budget_cfg.max_steps,
                                    retries_used=tracker.edit_retries_used,
                                    max_retries=budget_cfg.max_edit_retries,
                                    context_tokens_est=est_tokens,
                                    max_context_tokens=budget_cfg.max_context_tokens,
                                )
                            )
                        succeeded = True
                        final_status, final_error = "ok", None
                        trace.finish("ok")
                        return trace.path

                    verify_result = run_verification(workspace, verify_argv)
                    last_verify_passed = verify_result.ok
                    has_unverified_edits = False
                    if verify_result.ok:
                        trace.log_step(
                            prompt_tokens=completion.prompt_tokens,
                            raw_completion=completion.text,
                            parsed_action=action.model_dump(),
                            tool_result=tool_result,
                            wall_time_s=completion.wall_time_s,
                            completion_tokens=completion.completion_tokens,
                            tokens_per_sec=completion.tokens_per_sec,
                            ttft_s=completion.ttft_s,
                            decode_tok_s=completion.decode_tok_s,
                            cached_tokens=completion.cached_tokens,
                            prefix_invalidated=prefix_invalidated,
                            turn_max_tokens=turn_max_tokens,
                            parse_path=parse_path,
                            verify_result=verify_result,
                            context_tokens_est=est_tokens,
                            evicted_steps=evicted_now,
                        )
                        if sink is not None:
                            sink.emit(
                                StepCompleted(
                                    step=step_idx,
                                    action_name=action.action,
                                    action_summary=_action_summary(action),
                                    thought=action.thought,
                                    tool_ok=tool_result.ok,
                                    tool_output=tool_result.output,
                                    diff_text=None,
                                    verify_ok=True,
                                    verify_output=verify_result.output,
                                    guard_event=None,
                                    guard_reason=None,
                                    ttft_s=completion.ttft_s,
                                    decode_tok_s=completion.decode_tok_s,
                                    tokens_per_sec=completion.tokens_per_sec,
                                    wall_time_s=completion.wall_time_s,
                                    steps_used=tracker.steps_used,
                                    max_steps=budget_cfg.max_steps,
                                    retries_used=tracker.edit_retries_used,
                                    max_retries=budget_cfg.max_edit_retries,
                                    context_tokens_est=est_tokens,
                                    max_context_tokens=budget_cfg.max_context_tokens,
                                )
                            )
                        succeeded = True
                        final_status, final_error = "ok", None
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
                    ttft_s=completion.ttft_s,
                    decode_tok_s=completion.decode_tok_s,
                    cached_tokens=completion.cached_tokens,
                    prefix_invalidated=prefix_invalidated,
                    turn_max_tokens=turn_max_tokens,
                    parse_path=parse_path,
                    verify_result=verify_result,
                    context_tokens_est=est_tokens,
                    evicted_steps=evicted_now,
                    guard_event=verdict.event,
                )
                if sink is not None:
                    sink.emit(
                        StepCompleted(
                            step=step_idx,
                            action_name=action.action,
                            action_summary=_action_summary(action),
                            thought=action.thought,
                            tool_ok=tool_result.ok,
                            tool_output=tool_result.output,
                            diff_text=edit_diff,
                            verify_ok=verify_result.ok if verify_result else None,
                            verify_output=verify_result.output if verify_result else None,
                            guard_event=verdict.event,
                            guard_reason=verdict.reason,
                            ttft_s=completion.ttft_s,
                            decode_tok_s=completion.decode_tok_s,
                            tokens_per_sec=completion.tokens_per_sec,
                            wall_time_s=completion.wall_time_s,
                            steps_used=tracker.steps_used,
                            max_steps=budget_cfg.max_steps,
                            retries_used=tracker.edit_retries_used,
                            max_retries=budget_cfg.max_edit_retries,
                            context_tokens_est=est_tokens,
                            max_context_tokens=budget_cfg.max_context_tokens,
                        )
                    )

                if verdict.decision == "halt":
                    final_status, final_error = "loop_detected", verdict.reason
                    cat = "bad_edit_format" if verdict.event == "halt:edit_failures" else "loop"
                    trace.finish("loop_detected", verdict.reason, failure_category=cat)
                    return trace.path

                obs_parts = [f"Tool result (ok={tool_result.ok}):\n{tool_result.output}"]
                if verify_result is not None:
                    v_label = "PASSED" if verify_result.ok else "FAILED"
                    obs_parts.append(f"Verification ({v_label}):\n{verify_result.output}")
                elif is_edit and tool_result.ok and verify_argv and verify_on == "done":
                    obs_parts.append(
                        "Edit applied. Verification is deferred until all edits are complete — "
                        "continue editing remaining files, or emit done to run verification."
                    )
                elif is_edit and tool_result.ok and not verify_argv:
                    obs_parts.append(
                        "No automated verification command is configured. Your edit passed "
                        "syntax validation — emit done now if the task is complete "
                        "(do not run pytest unless test files exist)."
                    )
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
            if sink is not None:
                sink.emit(
                    RunFinished(
                        status=final_status,
                        error=final_error,
                        trace_path=str(trace.path),
                        diff_stat=workspace.diff_stat() if succeeded else "",
                        total_steps=tracker.steps_used,
                        total_tokens=tracker.total_tokens_used,
                        total_wall_s=tracker.elapsed_s,
                        mean_ttft_s=(
                            sum(ttft_samples) / len(ttft_samples) if ttft_samples else None
                        ),
                        mean_decode_tok_s=(
                            sum(decode_samples) / len(decode_samples) if decode_samples else None
                        ),
                    )
                )
