import argparse
import shlex
from collections.abc import Sequence
from pathlib import Path

from codeit import __version__
from codeit.actions import DEFAULT_EDIT_STRATEGY
from codeit.eval import format_report, run_eval
from codeit.harness.budget import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_EDIT_RETRIES,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_MAX_WALL_TIME_S,
    BudgetConfig,
)
from codeit.harness.loop import DEFAULT_MAX_STEPS, run_model_loop, run_stub_loop
from codeit.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    OllamaBackend,
    VllmBackend,
)
from codeit.tools import DEFAULT_RETRIEVAL_MODE

_EDIT_STRATEGIES = ("search_replace", "udiff", "whole_file")
_RETRIEVAL_MODES = ("tree_sitter", "grep")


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
        "--edit-strategy",
        choices=_EDIT_STRATEGIES,
        default=DEFAULT_EDIT_STRATEGY,
        help="edit_file format (search_replace, udiff, or whole_file)",
    )
    parser.add_argument(
        "--retrieval",
        choices=_RETRIEVAL_MODES,
        default=DEFAULT_RETRIEVAL_MODE,
        help="search backend (tree_sitter symbol search or plain grep)",
    )
    parser.add_argument(
        "--no-constrain",
        action="store_true",
        help="do not send a JSON schema (fallback parser still runs)",
    )
    parser.add_argument("--prompt-version", default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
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
        backend = _make_backend(args)
        try:
            results = run_eval(
                backend=backend,
                trace_dir=args.trace_dir,
                tasks_dir=args.tasks_dir,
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
