import argparse
import shlex
from collections.abc import Sequence
from pathlib import Path

from codeit import __version__
from codeit.eval import (
    default_sweep_dir,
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
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_MAX_WALL_TIME_S,
    BudgetConfig,
)
from codeit.harness.loop import run_model_loop, run_stub_loop
from codeit.harness.router import DEFAULT_ROUTER_BACKEND, DEFAULT_RUN_MODE
from codeit.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    OllamaBackend,
    VllmBackend,
)

_EDIT_STRATEGIES = ("search_replace", "udiff", "whole_file")
_RETRIEVAL_MODES = ("tree_sitter", "grep")
_RUN_MODES = ("direct", "routed")
_ROUTER_BACKENDS = ("heuristic", "llm")


def _add_backend_args(parser: argparse.ArgumentParser, *, allow_stub: bool) -> None:
    choices = ("stub", "ollama", "vllm") if allow_stub else ("ollama", "vllm")
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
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
        default=DEFAULT_RUN_MODE,
        help=(
            "execution mode: 'direct' uses the general-purpose system prompt and explicit "
            "defaults; 'routed' classifies the task once before Turn 0 and picks a "
            "specialist prompt + preset (explicit CLI flags still override the preset)"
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
    parser.add_argument("--prompt-version", default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="max completion tokens per turn (direct default: 512; overrides routed preset if set)",
    )
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--max-edit-retries", type=int, default=DEFAULT_MAX_EDIT_RETRIES)
    parser.add_argument("--max-total-tokens", type=int, default=DEFAULT_MAX_TOTAL_TOKENS)
    parser.add_argument("--max-wall-time", type=float, default=DEFAULT_MAX_WALL_TIME_S)
    parser.add_argument("--max-context-tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)


def _budget_from_args(args: argparse.Namespace) -> BudgetConfig:
    return BudgetConfig(
        max_steps=args.max_steps,
        max_edit_retries=args.max_edit_retries,
        max_total_tokens=args.max_total_tokens,
        max_wall_time_s=args.max_wall_time,
        max_context_tokens=args.max_context_tokens,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codeit",
        description="A lightweight agentic coding harness for local LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"codeit {__version__}")
    sub = parser.add_subparsers(dest="command")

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
    _add_backend_args(edit, allow_stub=True)

    ev = sub.add_parser("eval", help="run the benchmark suite and print a trace-backed report")
    _add_backend_args(ev, allow_stub=False)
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
            model=args.model or DEFAULT_OLLAMA_MODEL,
            base_url=args.base_url or DEFAULT_OLLAMA_URL,
        )
    return VllmBackend(
        model=args.model or DEFAULT_VLLM_MODEL,
        base_url=args.base_url or DEFAULT_VLLM_URL,
    )


# main takes argv and returns an exit code instead of reading sys.argv and calling
# sys.exit itself, so tests can call it directly without spawning a subprocess.
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "edit":
        if args.backend == "stub":
            print(run_stub_loop(args.instruction, args.trace_dir))
            return 0
        backend = _make_backend(args)
        verify_argv = shlex.split(args.verify) if args.verify else None
        try:
            path = run_model_loop(
                args.instruction,
                args.trace_dir,
                backend,
                repo_dir=args.repo,
                mode=args.mode,
                router_backend=args.router_backend,
                edit_strategy=args.edit_strategy,
                retrieval=args.retrieval,
                verify_argv=verify_argv,
                prompt_version=args.prompt_version,
                constrain=not args.no_constrain,
                max_tokens=args.max_tokens,
                max_steps=args.max_steps,
                budget=_budget_from_args(args),
            )
        finally:
            backend.close()
        print(path)
    elif args.command == "eval":
        if args.report_from is not None:
            print(format_sweep_report(args.report_from))
            return 0
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
        backend = _make_backend(args)
        try:
            if args.sweep is not None:
                sweep_dir = args.sweep_dir or default_sweep_dir(args.trace_dir, args.sweep)
                if args.sweep == "ablation":
                    run_ablation_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        prompt_version=args.prompt_version,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                    )
                elif args.sweep == "router":
                    run_router_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        router_backend=args.router_backend,
                        prompt_version=args.prompt_version,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                    )
                else:
                    run_model_sweep(
                        backend=backend,
                        sweep_dir=sweep_dir,
                        tasks_dir=args.tasks_dir,
                        task_ids=task_ids,
                        mode=args.mode,
                        router_backend=args.router_backend,
                        prompt_version=args.prompt_version,
                        max_tokens=args.max_tokens,
                        budget=_budget_from_args(args),
                        resume=args.resume,
                    )
                print(format_sweep_report(sweep_dir))
                return 0

            results = run_eval(
                backend=backend,
                trace_dir=args.trace_dir,
                tasks_dir=args.tasks_dir,
                task_ids=task_ids,
                mode=args.mode,
                router_backend=args.router_backend,
                edit_strategy=args.edit_strategy,
                retrieval=args.retrieval,
                prompt_version=args.prompt_version,
                constrain=not args.no_constrain,
                max_tokens=args.max_tokens,
                max_steps=args.max_steps,
                budget=_budget_from_args(args),
            )
        finally:
            backend.close()
        print(format_report(results))
    else:
        parser.print_help()
    return 0
