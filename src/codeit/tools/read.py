"""read_file tool with 1-indexed line windowing and a hard output cap."""

from __future__ import annotations

from pathlib import Path

from codeit.harness.trace import ToolResult
from codeit.tools.search import _iter_files
from codeit.tools.workspace import PathContainmentError, Workspace

# 6GB VRAM budget: cap every observation so one big file read cannot crowd out
# the rest of the loop's context window.
DEFAULT_MAX_READ_CHARS = 8_000
_MAX_MISSING_HINTS = 5


def _suggest_similar_files(workspace: Workspace, rel_path: str) -> list[str]:
    """Return up to `_MAX_MISSING_HINTS` plausible existing repo paths for a missing file."""
    wanted_name = Path(rel_path).name.lower()
    wanted_parent = Path(rel_path).parent
    same_name: list[str] = []
    same_dir: list[str] = []
    for candidate in _iter_files(workspace.root):
        rel = candidate.relative_to(workspace.root)
        rel_str = rel.as_posix()
        if wanted_name and candidate.name.lower() == wanted_name:
            same_name.append(rel_str)
        elif rel.parent == wanted_parent:
            same_dir.append(rel_str)
    combined = same_name + [p for p in same_dir if p not in same_name]
    return combined[:_MAX_MISSING_HINTS]


def read_file(
    workspace: Workspace,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    max_chars: int = DEFAULT_MAX_READ_CHARS,
) -> ToolResult:
    try:
        target = workspace.resolve_path(path)
    except PathContainmentError as exc:
        return ToolResult(ok=False, output=str(exc))

    if not target.exists():
        hints = _suggest_similar_files(workspace, path)
        if hints:
            hint_list = ", ".join(hints)
            return ToolResult(
                ok=False,
                output=f"file not found: {path} (did you mean: {hint_list}?)",
            )
        return ToolResult(ok=False, output=f"file not found: {path}")
    if not target.is_file():
        return ToolResult(ok=False, output=f"not a regular file: {path}")

    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ToolResult(ok=False, output=f"cannot read binary or non-UTF-8 file: {path}")
    except OSError as exc:
        return ToolResult(ok=False, output=f"failed to read {path}: {exc}")

    lines = text.splitlines()
    total = len(lines)
    start = 1 if start_line is None else start_line
    end = total if end_line is None else min(end_line, total)

    if start < 1:
        return ToolResult(ok=False, output=f"start_line must be >= 1, got {start}")
    if end_line is not None and end_line < start:
        return ToolResult(ok=False, output=f"end_line ({end_line}) must be >= start_line ({start})")
    if total == 0:
        return ToolResult(ok=True, output=f"{path} (empty file)")
    if start > total:
        return ToolResult(
            ok=False,
            output=f"start_line ({start}) exceeds file length ({total} lines)",
        )

    selected = lines[start - 1 : end]
    formatted = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start=start))

    if len(formatted) > max_chars:
        formatted = (
            formatted[:max_chars]
            + f"\n... [truncated at {max_chars} chars; file has {total} lines, "
            "request a narrower start_line/end_line range]"
        )

    return ToolResult(ok=True, output=formatted)
