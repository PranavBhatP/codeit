import argparse
from collections.abc import Sequence
from pathlib import Path

from codeit import __version__
from codeit.harness.loop import run_model_loop, run_stub_loop
from codeit.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    OllamaBackend,
    VllmBackend,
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
    edit.add_argument("--trace-dir", type=Path, default=Path("traces"))
    edit.add_argument(
        "--backend",
        choices=("stub", "ollama", "vllm"),
        default="ollama",
        help="stub keeps the Phase 0 canned loop; ollama/vllm call a local server",
    )
    edit.add_argument("--model", default=None, help="override the backend's default model id")
    edit.add_argument("--base-url", default=None, help="override the backend's base URL")
    edit.add_argument(
        "--no-constrain",
        action="store_true",
        help="do not send a JSON schema (fallback parser still runs)",
    )
    edit.add_argument("--prompt-version", default="system_v1")
    edit.add_argument("--max-tokens", type=int, default=512)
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
        try:
            path = run_model_loop(
                args.instruction,
                args.trace_dir,
                backend,
                prompt_version=args.prompt_version,
                constrain=not args.no_constrain,
                max_tokens=args.max_tokens,
            )
        finally:
            backend.close()
        print(path)
    else:
        parser.print_help()
    return 0
