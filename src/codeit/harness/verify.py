"""Automatic post-edit verification helper.

Reuses `run_command` (no shell, pinned cwd, scrubbed env with venv PATH, timeout)
and applies head/tail truncation so pytest failure summaries at the bottom of output
are preserved for the model's next retry turn.
"""

from __future__ import annotations

from pathlib import Path

from codeit.harness.context import DEFAULT_MAX_OBS_CHARS, truncate_head_tail
from codeit.harness.trace import ToolResult
from codeit.tools.run import DEFAULT_TIMEOUT_S, run_command
from codeit.tools.workspace import Workspace


def _enhance_verify_argv(verify_argv: list[str]) -> list[str]:
    """Ensure pytest verification prints full assertion diffs without noisy session headers.

    `pytest -q` truncates dict/type assertion diffs with `... use -vv to show`, hiding
    the exact mismatch (e.g. `typing.List[str]` vs `list[str]`) from every model size.
    Replacing `-q`/`--quiet` with `-vv --tb=short --no-header` gives full diffs while
    staying compact for the 6GB VRAM budget.
    """
    if not verify_argv:
        return verify_argv
    head = Path(verify_argv[0]).name
    is_pytest = head == "pytest" or (
        len(verify_argv) >= 3
        and head.startswith("python")
        and verify_argv[1] == "-m"
        and verify_argv[2] == "pytest"
    )
    if not is_pytest:
        return verify_argv

    # Keep any caller-supplied explicit verbosity flag untouched; only upgrade quiet/default runs.
    has_verbose = any(
        arg in ("-v", "-vv", "-vvv", "--verbose") or arg.startswith("--verbosity")
        for arg in verify_argv
    )
    if has_verbose:
        return verify_argv

    argv = [arg for arg in verify_argv if arg not in ("-q", "--quiet")]
    argv.append("-vv")
    if not any(arg.startswith("--tb") for arg in argv):
        argv.append("--tb=short")
    if "--no-header" not in argv:
        argv.append("--no-header")
    return argv


def run_verification(
    workspace: Workspace,
    verify_argv: list[str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_chars: int = DEFAULT_MAX_OBS_CHARS,
) -> ToolResult:
    # Capture a larger window from run_command before applying head/tail truncation
    # so the tail (pytest's FAILED summary & AssertionError) is not lost first.
    effective_argv = _enhance_verify_argv(verify_argv)
    raw = run_command(
        workspace,
        effective_argv,
        timeout_s=timeout_s,
        max_output_chars=max_chars * 4,
    )
    return ToolResult(
        ok=raw.ok,
        output=truncate_head_tail(raw.output, max_chars=max_chars),
    )
