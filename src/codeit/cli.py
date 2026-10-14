import argparse
from collections.abc import Sequence
from pathlib import Path

from codeit import __version__
from codeit.harness.loop import run_stub_loop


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
    return parser


# main takes argv and returns an exit code instead of reading sys.argv and calling
# sys.exit itself, so tests can call it directly without spawning a subprocess.
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "edit":
        # Phase 0: this runs the stub loop. Phase 1 swaps in the real model-backed loop.
        print(run_stub_loop(args.instruction, args.trace_dir))
    else:
        parser.print_help()
    return 0
