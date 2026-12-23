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
    DEFAULT_REPO_MAP_CTX_RATIO,
    DEFAULT_REPO_MAP_MAX_CHARS,
    DEFAULT_RETRIEVAL_MODE,
    PathContainmentError,
    RetrievalMode,
    Workspace,
    WorkspaceCheckpoint,
    diff_repo_snapshots,
    dispatch_action,
    get_edit_strategy,
    render_repo_map,
    snapshot_repo,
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
ASK_PROMPT_VERSION = "ask_v1"
ASK_ANSWER_PROMPT_VERSION = "ask_answer_v1"

# Cap malformed/truncated completions fed back into ContextManager so a single
# greedy repetition loop can never poison subsequent turns or blow context.
_FAILED_PARSE_CONTENT_MAX_CHARS = 160
# Mild sampling for Stage-2 unconstrained `/ask` Markdown synthesis and recovery
# turns after parse/loop glitches (normal Stage-1 & edit turns stay deterministic at 0.0).
_ASK_ANSWER_TEMPERATURE = 0.2
_RECOVERY_TEMPERATURE = 0.25
_RECOVERY_FREQUENCY_PENALTY = 0.25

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


def _record_read_range(
    read_ranges: dict[Path, list[tuple[int, int]]],
    target: Path,
    start_line: int | None,
    end_line: int | None,
    tool_output: str,
) -> None:
    """Record the 1-indexed line range actually returned by a successful `read_file`."""
    try:
        total = len(target.read_text(encoding="utf-8").splitlines())
    except (UnicodeDecodeError, OSError):
        return
    if total == 0:
        read_ranges.setdefault(target, []).append((1, 0))
        return
    start = 1 if start_line is None else start_line
    if "[truncated at " in tool_output:
        # Find the last line number actually shown before the truncation marker.
        actual_end = start - 1
        for line in tool_output.splitlines():
            if line.startswith("... [truncated at "):
                break
            prefix, sep, _ = line.partition(":")
            if sep and prefix.isdigit():
                actual_end = int(prefix)
        if actual_end < start:
            return
    else:
        actual_end = total if end_line is None else min(end_line, total)
    read_ranges.setdefault(target, []).append((start, actual_end))


def _has_full_read(target: Path, read_ranges: dict[Path, list[tuple[int, int]]]) -> bool:
    """True when recorded `read_file` ranges cover every line of `target` (1..total)."""
    ranges = read_ranges.get(target)
    if not ranges:
        return False
    try:
        total = len(target.read_text(encoding="utf-8").splitlines())
    except (UnicodeDecodeError, OSError):
        return True
    if total == 0:
        return True
    covered_end = 0
    for s, e in sorted(ranges):
        if s > covered_end + 1:
            return False
        covered_end = max(covered_end, e)
        if covered_end >= total:
            return True
    return covered_end >= total


def _mark_fully_read(read_ranges: dict[Path, list[tuple[int, int]]], target: Path) -> None:
    try:
        total = len(target.read_text(encoding="utf-8").splitlines())
    except (UnicodeDecodeError, OSError):
        total = 0
    read_ranges[target] = [(1, total)]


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
    checkpoint: WorkspaceCheckpoint | None = None,
    session_context: str | None = None,
    read_only: bool = False,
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
            allow_warmup=True,
            completion_reserve=max(max_tokens or 512, 1_024),
            default_limit=budget_cfg.max_context_tokens,
        )
        budget_cfg = budget_cfg.model_copy(update={"max_context_tokens": probed_ctx})
    else:
        ctx_source = "default"

    # Never invoke an LLM router if the instruction is blank, workspace is absent
    # (Phase 1 single-turn mode), or explicit read-only `/ask` mode was forced —
    # also preserves KV prefix stability by routing once upfront before Turn 0.
    effective_mode: RunMode = (
        mode if (workspace is not None and has_instruction and not read_only) else "direct"
    )
    effective_prompt_override = (
        (prompt_version or ASK_PROMPT_VERSION) if read_only else prompt_version
    )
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
        default_max_tokens=768 if read_only else 512,
        prompt_version_override=effective_prompt_override,
        edit_strategy_override=edit_strategy,
        retrieval_override=retrieval,
        max_tokens_override=max_tokens,
    )

    # Activate the read-only two-stage pipeline either when forced explicitly (`/ask`)
    # OR when the router confidently classified the prompt into the `ask` profile.
    read_only = read_only or resolved.read_only
    if read_only:
        verify_argv = None
        require_clean = False
        revert_on_failure = False
        checkpoint = None

    active_strategy = resolved.edit_strategy
    active_retrieval = resolved.retrieval
    active_prompt = resolved.prompt_version
    active_max_tokens = resolved.max_tokens

    # Multi-file profiles (e.g. `refactor`) need slightly more turns than the 8-step
    # single-file default; only apply the floor when the caller did not pin a custom max_steps.
    if (
        workspace is not None
        and not read_only
        and resolved.min_steps is not None
        and budget_cfg.max_steps == DEFAULT_MAX_STEPS
        and resolved.min_steps > budget_cfg.max_steps
    ):
        budget_cfg = budget_cfg.model_copy(update={"max_steps": resolved.min_steps})

    if active_strategy == "whole_file":
        allow_removal = resolved.decision.profile == "refactor" or bool(
            _ALLOW_SYMBOL_REMOVAL_RE.search(instruction or "")
        )
        strategy = WholeFileStrategy(allow_symbol_removal=allow_removal)
    else:
        strategy = get_edit_strategy(active_strategy)
    schema = (
        action_json_schema(edit_strategy=active_strategy, read_only=read_only)
        if constrain
        else None
    )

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
    if read_only:
        config["read_only"] = True
    if verify_argv:
        config["verify_argv"] = verify_argv
        config["verify_mode"] = verify_on
    repo_snapshot = snapshot_repo(workspace) if workspace is not None else None
    repo_map_max_chars = min(
        DEFAULT_REPO_MAP_MAX_CHARS,
        max(300, int(budget_cfg.max_context_tokens * DEFAULT_REPO_MAP_CTX_RATIO * 3.5)),
    )
    repo_map_text = (
        render_repo_map(repo_snapshot, max_chars=repo_map_max_chars, instruction=instruction)
        if repo_snapshot is not None
        else None
    )

    if workspace is not None:
        config["repo_dir"] = str(workspace.root)
        config["head_sha"] = workspace.head_sha()
        if repo_snapshot is not None and repo_map_text is not None:
            config["repo_map_files"] = len(repo_snapshot.files)
            config["repo_map_chars"] = len(repo_map_text)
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
                read_only=read_only,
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
                read_only=read_only,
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
            session_history=session_context,
            repo_map=repo_map_text,
            repo_map_provider=(
                lambda: (
                    render_repo_map(
                        repo_snapshot, max_chars=repo_map_max_chars, instruction=instruction
                    )
                    if repo_snapshot is not None
                    else None
                )
            ),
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
        edits_applied = 0
        read_ranges: dict[Path, list[tuple[int, int]]] = {}
        succeeded = False
        max_read_tokens = 0
        final_status = "error"
        final_error: str | None = None
        ttft_samples: list[float] = []
        decode_samples: list[float] = []
        recovery_next_turn = False
        gathered_read_evidence = False

        def _synthesize_ask_answer() -> bool:
            """Stage 2 of `/ask`: unconstrained Markdown answer on the same KV prefix."""
            nonlocal succeeded, final_status, final_error
            ans_messages, ans_est, ans_evicted, ans_exhausted = ctx.build_messages()
            ans_prefix_inv = ctx.last_prefix_invalidated
            if ans_exhausted:
                final_status = "context_exhausted"
                final_error = (
                    f"context ~{ans_est} tokens exceeds "
                    f"max_context_tokens={budget_cfg.max_context_tokens}"
                )
                trace.finish("context_exhausted", final_error, failure_category="context_exhausted")
                return False

            answer_prompt = load_prompt(ASK_ANSWER_PROMPT_VERSION)
            ans_messages = [*ans_messages, {"role": "user", "content": answer_prompt}]
            ans_step_idx = tracker.steps_used
            if sink is not None:
                sink.emit(
                    StepStarted(
                        step=ans_step_idx,
                        max_steps=max(budget_cfg.max_steps, ans_step_idx + 1),
                        est_context_tokens=ans_est,
                        max_context_tokens=budget_cfg.max_context_tokens,
                        prefix_invalidated=ans_prefix_inv,
                        evicted_steps=ans_evicted,
                        is_answer=True,
                    )
                )

            def _emit_ans_delta(delta: str, _step: int = ans_step_idx) -> None:
                if on_token is not None:
                    on_token(delta)
                if sink is not None:
                    sink.emit(TokenDelta(step=_step, delta=delta))

            ans_max_tokens = max(active_max_tokens, 768)
            ans_comp = backend.complete(
                ans_messages,
                schema=None,
                temperature=max(temperature, _ASK_ANSWER_TEMPERATURE),
                max_tokens=ans_max_tokens,
                stream=stream,
                on_token=_emit_ans_delta if (on_token is not None or sink is not None) else None,
            )
            tracker.record_step(ans_comp.prompt_tokens, ans_comp.completion_tokens)
            if ans_comp.ttft_s is not None:
                ttft_samples.append(ans_comp.ttft_s)
            if ans_comp.decode_tok_s is not None:
                decode_samples.append(ans_comp.decode_tok_s)

            if not ans_comp.ok:
                final_status, final_error = "error", ans_comp.error
                trace.log_step(
                    prompt_tokens=ans_comp.prompt_tokens,
                    raw_completion=ans_comp.text,
                    parsed_action=None,
                    tool_result=None,
                    wall_time_s=ans_comp.wall_time_s,
                    completion_tokens=ans_comp.completion_tokens,
                    tokens_per_sec=ans_comp.tokens_per_sec,
                    ttft_s=ans_comp.ttft_s,
                    decode_tok_s=ans_comp.decode_tok_s,
                    cached_tokens=ans_comp.cached_tokens,
                    prefix_invalidated=ans_prefix_inv,
                    turn_max_tokens=ans_max_tokens,
                    parse_path="failed",
                    context_tokens_est=ans_est,
                    evicted_steps=ans_evicted,
                )
                trace.finish("error", ans_comp.error, failure_category="runtime_error")
                return False

            answer_text = (ans_comp.text or "").strip()
            ans_action = {"action": "done", "summary": answer_text}
            ans_tool_res = ToolResult(ok=True, output=answer_text or "done")
            trace.log_step(
                prompt_tokens=ans_comp.prompt_tokens,
                raw_completion=ans_comp.text,
                parsed_action=ans_action,
                tool_result=ans_tool_res,
                wall_time_s=ans_comp.wall_time_s,
                completion_tokens=ans_comp.completion_tokens,
                tokens_per_sec=ans_comp.tokens_per_sec,
                ttft_s=ans_comp.ttft_s,
                decode_tok_s=ans_comp.decode_tok_s,
                cached_tokens=ans_comp.cached_tokens,
                prefix_invalidated=ans_prefix_inv,
                turn_max_tokens=ans_max_tokens,
                parse_path="unconstrained",
                context_tokens_est=ans_est,
                evicted_steps=ans_evicted,
            )
            if sink is not None:
                sink.emit(
                    StepCompleted(
                        step=ans_step_idx,
                        action_name="done",
                        action_summary="(synthesized answer)",
                        thought=None,
                        tool_ok=True,
                        tool_output=answer_text,
                        diff_text=None,
                        verify_ok=None,
                        verify_output=None,
                        guard_event=None,
                        guard_reason=None,
                        ttft_s=ans_comp.ttft_s,
                        decode_tok_s=ans_comp.decode_tok_s,
                        tokens_per_sec=ans_comp.tokens_per_sec,
                        wall_time_s=ans_comp.wall_time_s,
                        steps_used=tracker.steps_used,
                        max_steps=max(budget_cfg.max_steps, tracker.steps_used),
                        retries_used=tracker.edit_retries_used,
                        max_retries=budget_cfg.max_edit_retries,
                        context_tokens_est=ans_est,
                        max_context_tokens=budget_cfg.max_context_tokens,
                        is_answer=True,
                    )
                )
            succeeded = True
            final_status, final_error = "ok", None
            trace.finish("ok")
            return True

        # Run-level rollback guarantee: if the loop terminates in any non-"ok" state
        # (budget/context exhaustion, loop guard halt, backend error, or exception),
        # revert the working copy so no partial edits are left behind.
        try:
            while True:
                exhausted = tracker.exhausted_reason()
                if exhausted is not None:
                    # In read-only `/ask` mode, if Stage 1 already inspected files before
                    # reaching max_steps, synthesize the final answer from what was read.
                    if (
                        read_only
                        and gathered_read_evidence
                        and exhausted.startswith("reached max_steps")
                    ):
                        _synthesize_ask_answer()
                        return trace.path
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
                            last_verify_passed = True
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
                if recovery_next_turn:
                    turn_temperature = max(temperature, _RECOVERY_TEMPERATURE)
                    turn_freq_penalty: float | None = _RECOVERY_FREQUENCY_PENALTY
                    recovery_next_turn = False
                else:
                    turn_temperature = temperature
                    turn_freq_penalty = None
                completion = backend.complete(
                    messages,
                    schema=schema,
                    temperature=turn_temperature,
                    frequency_penalty=turn_freq_penalty,
                    max_tokens=turn_max_tokens,
                    stream=stream,
                    on_token=_emit_delta if (on_token is not None or sink is not None) else None,
                )
                ctx.calibrate(completion.prompt_tokens)
                # Fallback cold-start refresh: if Turn 0 ran with default 3500 (e.g. a server
                # that ignored preload), re-probe once the first completion loaded the model.
                if (
                    step_idx == 0
                    and completion.ok
                    and auto_context_limit
                    and ctx_source == "default"
                ):
                    post_ctx, post_src = resolve_context_limit(
                        backend,
                        explicit_limit=None,
                        auto_probe=True,
                        allow_warmup=False,
                        completion_reserve=max(active_max_tokens, 1_024),
                        default_limit=budget_cfg.max_context_tokens,
                    )
                    if post_src != "default" and post_ctx != budget_cfg.max_context_tokens:
                        budget_cfg = budget_cfg.model_copy(update={"max_context_tokens": post_ctx})
                        tracker.config = budget_cfg
                        ctx.max_context_tokens = post_ctx
                        ctx_source = post_src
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
                    read_only=read_only,
                )
                if action is None:
                    if completion.finish_reason == "length":
                        kind_label = "read_file, search, or done" if read_only else "valid"
                        parse_err_msg = (
                            f"Your response hit max_tokens ({turn_max_tokens}) before closing "
                            f"the JSON object. Be concise and emit one complete {kind_label} "
                            "JSON action object."
                        )
                    elif read_only:
                        parse_err_msg = (
                            "Failed to parse your response as a valid read-only JSON action. "
                            "Emit exactly one read_file, search, or done JSON object."
                        )
                    else:
                        parse_err_msg = (
                            "Failed to parse your response as a valid JSON action. "
                            "Emit exactly one valid JSON action object."
                        )
                    err_result = ToolResult(ok=False, output=parse_err_msg)
                    recovery_next_turn = True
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
                    raw_bad = completion.text or ""
                    if len(raw_bad) > _FAILED_PARSE_CONTENT_MAX_CHARS:
                        raw_bad = (
                            raw_bad[:_FAILED_PARSE_CONTENT_MAX_CHARS]
                            + "... [truncated malformed output]"
                        )
                    ctx.add_turn(
                        step=step_idx,
                        assistant_content=raw_bad,
                        observation_content=obs,
                        summary=_summarize_turn(step_idx, None, err_result, None),
                    )
                    continue

                # Guard against blind or partial-read whole_file overwrites of existing files:
                # overwriting after reading only e.g. lines 18..53 can silently drop imports or
                # top-of-file code. New-file creation (target does not exist) is always allowed.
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
                        and not _has_full_read(target_path, read_ranges)
                    ):
                        if target_path in read_ranges:
                            msg = (
                                f"edit rejected: you only partially read '{action.path}'; "
                                "call read_file from line 1 to end before overwriting the whole "
                                "file (file was not modified)"
                            )
                        else:
                            msg = (
                                f"edit rejected: read '{action.path}' with read_file before "
                                "overwriting an existing file (file was not modified)"
                            )
                        unread_whole_file_err = ToolResult(ok=False, output=msg)

                if unread_whole_file_err is not None:
                    tool_result = unread_whole_file_err
                else:
                    tool_result = dispatch_action(
                        workspace,
                        action,
                        edit_strategy=strategy,
                        retrieval=active_retrieval,
                        read_only=read_only,
                    )
                if isinstance(action, ReadFile) and tool_result.ok:
                    gathered_read_evidence = True
                    try:
                        _record_read_range(
                            read_ranges,
                            workspace.resolve_path(action.path),
                            action.start_line,
                            action.end_line,
                            tool_result.output,
                        )
                    except PathContainmentError:
                        pass
                    max_read_tokens = max(
                        max_read_tokens, ctx.estimate_message_tokens(tool_result.output)
                    )
                elif isinstance(action, Search) and tool_result.ok:
                    gathered_read_evidence = True

                edit_diff: str | None = None
                is_edit = isinstance(
                    action, (EditFileSearchReplace, EditFileUdiff, EditFileWholeFile)
                )
                if is_edit and tool_result.ok:
                    if isinstance(action, (EditFileSearchReplace, EditFileWholeFile)):
                        try:
                            _mark_fully_read(read_ranges, workspace.resolve_path(action.path))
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
                    edits_applied += 1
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
                    if read_only:
                        trace.log_step(
                            prompt_tokens=completion.prompt_tokens,
                            raw_completion=completion.text,
                            parsed_action=action.model_dump(),
                            tool_result=ToolResult(ok=True, output="ready to synthesize answer"),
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
                        )
                        _synthesize_ask_answer()
                        return trace.path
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
                    if edits_applied == 0:
                        done_err = (
                            "Cannot finish yet: you have not edited any files yet, and "
                            "verification failed. Use edit_file to fix the code before "
                            "emitting done."
                        )
                    else:
                        done_err = (
                            "Cannot finish yet: verification failed. "
                            "Inspect the error, revise your edit, and retry."
                        )
                    tool_result = ToolResult(ok=False, output=done_err)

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
                    # In read-only `/ask` mode, if the model already read files and then
                    # oscillated on redundant searches, synthesize the answer from what it read.
                    if read_only and gathered_read_evidence:
                        _synthesize_ask_answer()
                        return trace.path
                    final_status, final_error = "loop_detected", verdict.reason
                    cat = "bad_edit_format" if verdict.event == "halt:edit_failures" else "loop"
                    trace.finish("loop_detected", verdict.reason, failure_category=cat)
                    return trace.path

                repo_delta: str | None = None
                if (is_edit or isinstance(action, RunCommand)) and repo_snapshot is not None:
                    new_snapshot = snapshot_repo(workspace)
                    repo_delta = diff_repo_snapshots(repo_snapshot, new_snapshot)
                    repo_snapshot = new_snapshot

                obs_parts = [f"Tool result (ok={tool_result.ok}):\n{tool_result.output}"]
                if repo_delta is not None:
                    obs_parts.append(repo_delta)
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
                        "No automated --verify command is configured. Your edit passed syntax "
                        "validation. If you still need to edit other files or verify the behavior "
                        "with run_command (e.g. running the script directly; only run pytest if "
                        "test files exist), do so now; otherwise emit done."
                    )
                if verdict.decision == "nudge" and verdict.reason:
                    obs_parts.append(f"[Loop guard: {verdict.reason}]")
                    recovery_next_turn = True
                obs_parts.append(tracker.status_line(est_tokens))
                ctx.add_turn(
                    step=step_idx,
                    assistant_content=completion.text or "",
                    observation_content="\n\n".join(obs_parts),
                    summary=_summarize_turn(step_idx, action, tool_result, verify_result),
                )
        except KeyboardInterrupt:
            final_status, final_error = "cancelled", "cancelled by user"
            trace.finish("error", "cancelled by user", failure_category="runtime_error")
            return trace.path
        finally:
            if revert_on_failure and not succeeded:
                if checkpoint is not None:
                    # Never delete the run's own trace directory if the caller placed
                    # `--trace-dir` inside an un-gitignored target repo.
                    preserve: list[str] = []
                    resolved_trace_dir = trace_dir.resolve()
                    if resolved_trace_dir.is_relative_to(workspace.root):
                        rel = resolved_trace_dir.relative_to(workspace.root).as_posix()
                        if rel and rel != ".":
                            preserve.append(rel)
                    workspace.restore_checkpoint(checkpoint, preserve_prefixes=preserve)
                else:
                    workspace.revert()
            if sink is not None:
                diff_stat = ""
                if succeeded:
                    diff_stat = (
                        workspace.diff_stat_from_checkpoint(checkpoint)
                        if checkpoint is not None
                        else workspace.diff_stat()
                    )
                verified_state = last_verify_passed if verify_argv else None
                verified_state = last_verify_passed if verify_argv else None
                sink.emit(
                    RunFinished(
                        status=final_status,
                        error=final_error,
                        trace_path=str(trace.path),
                        diff_stat=diff_stat,
                        total_steps=tracker.steps_used,
                        total_tokens=tracker.total_tokens_used,
                        total_wall_s=tracker.elapsed_s,
                        mean_ttft_s=(
                            sum(ttft_samples) / len(ttft_samples) if ttft_samples else None
                        ),
                        mean_decode_tok_s=(
                            sum(decode_samples) / len(decode_samples) if decode_samples else None
                        ),
                        verified=verified_state,
                        read_only=read_only,
                    )
                )
