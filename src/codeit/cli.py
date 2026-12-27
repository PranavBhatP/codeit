import argparse
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console

from codeit import __version__
from codeit.eval import (
    ablation_sweep_points,
    default_sweep_dir,
    discover_tasks,
    format_report,
    format_sweep_report,
    run_ablation_sweep,
    run_eval,
    run_model_sweep,
    run_router_sweep,
)
from codeit.harness.budget import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_EDIT_RETRIES,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_WALL_TIME_S,
    BudgetConfig,
)
from codeit.harness.loop import run_model_loop, run_stub_loop
from codeit.harness.router import DEFAULT_ROUTER_BACKEND, DEFAULT_RUN_MODE
from codeit.harness.session import default_sessions_dir
from codeit.llm import (
    OllamaBackend,
    VllmBackend,
    default_ollama_model,
    default_ollama_url,
    default_vllm_model,
    default_vllm_url,
)
from codeit.ui import RichEvalUI, RichLoopUI
from codeit.ui.interactive import default_interactive_trace_dir, run_interactive_session

_EDIT_STRATEGIES = ("search_replace", "udiff", "whole_file")
_RETRIEVAL_MODES = ("tree_sitter", "grep")
_RUN_MODES = ("direct", "routed")
_ROUTER_BACKENDS = ("heuristic", "llm")


def default_trace_dir() -> Path:
    """Resolve default trace output dir from `CODEIT_TRACE_DIR` or `./traces`.

    In containers where `WORKDIR` is a bind-mounted target repo, setting
    `CODEIT_TRACE_DIR=/state/traces` keeps batch `edit`/`eval` traces out of the repo.
    """
    raw = os.environ.get("CODEIT_TRACE_DIR", "").strip()
    return Path(raw).expanduser() if raw else Path("traces")


def _add_backend_args(
    parser: argparse.ArgumentParser,
    *,
    allow_stub: bool,
    default_mode: str = DEFAULT_RUN_MODE,
    auto_context_default: bool = False,
) -> None:
    choices = ("stub", "ollama", "vllm") if allow_stub else ("ollama", "vllm")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument(
        "--backend",
        choices=choices,
        default="ollama",
        help="model backend to use",
    )
    parser.add_argument("--model", default=None, help="override the backend's default model id")
    parser.add_argument("--base-url", default=None, help="override the backend's base URL")
    parser.add_argument(
        "--mode",
        choices=_RUN_MODES,
        default=default_mode,
        help=(
            f"execution mode (default: {default_mode}): 'direct' uses the general-purpose "
            "system prompt and explicit defaults; 'routed' classifies the task once before "
            "Turn 0 and picks a specialist prompt + context-aware edit strategy "
            "(explicit CLI flags always override)"
        ),
    )
    parser.add_argument(
        "--router-backend",
        choices=_ROUTER_BACKENDS,
        default=DEFAULT_ROUTER_BACKEND,
        help="classifier used when --mode routed (heuristic [default] or llm)",
    )
    parser.add_argument(
        "--edit-strategy",
        choices=_EDIT_STRATEGIES,
        default=None,
        help="edit_file format (direct default: search_replace; overrides routed preset if set)",
    )
    parser.add_argument(
        "--retrieval",
        choices=_RETRIEVAL_MODES,
        default=None,
        help="search backend (direct default: tree_sitter; overrides routed preset if set)",
    )
    parser.add_argument(
        "--no-constrain",
        action="store_true",
        help="do not send a JSON schema (fallback parser still runs)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="disable SSE streaming (turns off split TTFT/decode telemetry)",
    )
    parser.add_argument(
        "--no-adaptive-max-tokens",
        action="store_true",
        help="disable dynamic max_tokens scaling for whole_file edits",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="disable Rich terminal UI and print plain pipe-friendly output / raw Markdown",
    )
    parser.add_argument("--prompt-version", default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="max completion tokens per turn (direct default: 512; overrides routed preset if set)",
    )
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--max-edit-retries", type=int, default=DEFAULT_MAX_EDIT_RETRIES)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help=(
            "hard cumulative token cap across all turns "
            "(default: max_steps * 0.75 * max_context_tokens)"
        ),
    )
    parser.add_argument("--max-wall-time", type=float, default=DEFAULT_MAX_WALL_TIME_S)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None if auto_context_default else DEFAULT_MAX_CONTEXT_TOKENS,
        help=(
            "per-turn context window cap "
            + (
                "(default: auto-probed from server, falling back to 3500)"
                if auto_context_default
                else f"(default: {DEFAULT_MAX_CONTEXT_TOKENS})"
            )
        ),
    )


def _budget_from_args(args: argparse.Namespace) -> BudgetConfig:
    return BudgetConfig(
        max_steps=args.max_steps,
        max_edit_retries=args.max_edit_retries,
        max_total_tokens=args.max_total_tokens,
        max_wall_time_s=args.max_wall_time,
        max_context_tokens=args.max_context_tokens or DEFAULT_MAX_CONTEXT_TOKENS,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codeit",
        description="A lightweight agentic coding harness for local LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"codeit {__version__}")
    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser(
        "chat",
        help="start an interactive codeit session (also launched by bare `codeit` in a TTY)",
    )
    chat.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="target git repository (default: current directory)",
    )
    chat.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help=f"directory for interactive traces (default: {default_interactive_trace_dir()})",
    )
    chat.add_argument(
        "--sessions-dir",
        type=Path,
        default=None,
        help=f"directory for saved chat sessions (default: {default_sessions_dir()})",
    )
    chat.add_argument(
        "--resume",
        action="store_true",
        help="resume the most recent saved chat session for --repo",
    )
    chat.add_argument(
        "--backend",
        choices=("ollama", "vllm"),
        default=None,
        help="override saved backend",
    )
    chat.add_argument("--model", default=None, help="override saved model ID")
    chat.add_argument("--base-url", default=None, help="override backend base URL")
    chat.add_argument(
        "--verify",
        default=None,
        help='override verification command (e.g. --verify "pytest -q")',
    )

    edit = sub.add_parser("edit", help="run the agent on a single instruction")
    edit.add_argument("instruction")
    edit.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="target git repository (default: current directory)",
    )
    edit.add_argument(
        "--verify",
        default=None,
        help='verification command run after edits, e.g. --verify "pytest -q"',
    )
    edit.add_argument(
        "--verify-on",
        choices=("done", "edit"),
        default="done",
        help=(
            "when to run --verify: 'done' (default: verify once edits are complete and model "
            "emits done) or 'edit' (verify eagerly after every edit_file)"
        ),
    )
    _add_backend_args(edit, allow_stub=True, default_mode="routed", auto_context_default=True)

    ev = sub.add_parser("eval", help="run the benchmark suite and print a trace-backed report")
    _add_backend_args(ev, allow_stub=False, default_mode="direct", auto_context_default=False)
    ev.add_argument(
        "--auto-context",
        action="store_true",
        help="probe server runtime context length instead of using fixed --max-context-tokens",
    )
    ev.add_argument(
        "--tasks-dir",
        type=Path,
        default=None,
        help="override the directory of benchmark task fixtures",
    )
    ev.add_argument(
        "--tasks",
        default=None,
        help="comma-separated subset of task IDs to run (default: all)",
    )
    ev.add_argument(
        "--sweep",
        nargs="?",
        const="ablation",
        choices=("ablation", "models", "router"),
        default=None,
        help="run a sweep (ablation [default], models, or router) and print all tables",
    )
    ev.add_argument(
        "--sweep-dir",
        type=Path,
        default=None,
        help="directory for sweep traces (reusable across sequential single-GPU runs)",
    )
    ev.add_argument(
        "--resume",
        action="store_true",
        help="skip (backend, model, config, task) runs already completed in --sweep-dir",
    )
    ev.add_argument(
        "--report-from",
        type=Path,
        default=None,
        help="regenerate every sweep/ablation table purely from traces in this directory",
    )
    return parser


def _make_backend(args: argparse.Namespace) -> OllamaBackend | VllmBackend:
    if args.backend == "ollama":
        return OllamaBackend(
            model=args.model or default_ollama_model(),
            base_url=args.base_url or default_ollama_url(),
        )
    return VllmBackend(
        model=args.model or default_vllm_model(),
        base_url=args.base_url or default_vllm_url(),
    )


# main takes argv and returns an exit code instead of reading sys.argv and calling
# sys.exit itself, so tests can call it directly without spawning a subprocess.
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "chat":
        return run_interactive_session(
            repo_dir=args.repo,
            trace_dir=args.trace_dir,
            sessions_dir=args.sessions_dir,
            resume=args.resume,
            backend=args.backend,
            model=args.model,
            base_url=args.base_url,
            verify_cmd=args.verify,
        )
    if args.command == "edit":
        trace_dir = args.trace_dir if args.trace_dir is not None else default_trace_dir()
        if args.backend == "stub":
            print(run_stub_loop(args.instruction, trace_dir))
            return 0
        backend = _make_backend(args)
        verify_argv = shlex.split(args.verify) if args.verify else None
        console = Console()
        use_rich = (not args.plain) and console.is_terminal
        sink = RichLoopUI(console=console) if use_rich else None
        try:
            path = run_model_loop(
                args.instruction,
                trace_dir,
                backend,
                repo_dir=args.repo,
                mode=args.mode,
                router_backend=args.router_backend,
                edit_strategy=args.edit_strategy,
                retrieval=args.retrieval,
                verify_argv=verify_argv,
                verify_on=args.verify_on,
                prompt_version=args.prompt_version,
                constrain=not args.no_constrain,
                stream=not args.no_stream,
                adaptive_max_tokens=not args.no_adaptive_max_tokens,
                auto_context_limit=(args.max_context_tokens is None),
                sink=sink,
                max_tokens=args.max_tokens,
                max_steps=args.max_steps,
                budget=_budget_from_args(args),
            )
        finally:
            backend.close()
        if not use_rich:
            print(path)
    elif args.command == "eval":
        trace_dir = args.trace_dir if args.trace_dir is not None else default_trace_dir()
        eval_ui = RichEvalUI(plain=args.plain)
        if args.report_from is not None:
            eval_ui.print_report(format_sweep_report(args.report_from))
            return 0
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
        task_count = len(discover_tasks(args.tasks_dir, task_ids=task_ids))
        backend = _make_backend(args)
        try:
            if args.sweep is not None:
                sweep_dir = args.sweep_dir or default_sweep_dir(trace_dir, args.sweep)
                if args.sweep == "ablation":
                    eval_ui.start(len(ablation_sweep_points()) * task_count, "Ablation sweep")
                    run_ablation_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        prompt_version=args.prompt_version,
                        stream=not args.no_stream,
                        adaptive_max_tokens=not args.no_adaptive_max_tokens,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                        sink=eval_ui,
                    )
                elif args.sweep == "router":
                    eval_ui.start(2 * task_count, "Router sweep")
                    run_router_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        router_backend=args.router_backend,
                        prompt_version=args.prompt_version,
                        stream=not args.no_stream,
                        adaptive_max_tokens=not args.no_adaptive_max_tokens,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                        sink=eval_ui,
                    )
                else:
                    eval_ui.start(task_count, "Model sweep")
                    run_model_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        mode=args.mode,
                        router_backend=args.router_backend,
                        prompt_version=args.prompt_version,
                        stream=not args.no_stream,
                        adaptive_max_tokens=not args.no_adaptive_max_tokens,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                        sink=eval_ui,
                    )
                eval_ui.print_report(format_sweep_report(sweep_dir))
                return 0

            eval_ui.start(task_count, "Evaluating")
            results = run_eval(
                backend=backend,
                trace_dir=trace_dir,
                tasks_dir=args.tasks_dir,
                task_ids=task_ids,
                mode=args.mode,
                router_backend=args.router_backend,
                edit_strategy=args.edit_strategy,
                retrieval=args.retrieval,
                prompt_version=args.prompt_version,
                constrain=not args.no_constrain,
                stream=not args.no_stream,
                adaptive_max_tokens=not args.no_adaptive_max_tokens,
                auto_context_limit=args.auto_context,
                max_tokens=args.max_tokens,
                max_steps=args.max_steps,
                budget=_budget_from_args(args),
                sink=eval_ui,
            )
        finally:
            eval_ui.stop()
            backend.close()
        eval_ui.print_report(format_report(results))
    else:
        if sys.stdin.isatty() and sys.stdout.isatty():
            return run_interactive_session()
        parser.print_help()
    return 0
