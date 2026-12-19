"""Grep-based search tool with hard match and character caps.

Pure Python rather than shelling out to `rg`/`grep` so behavior is identical across
environments and cannot leak outside Workspace containment. Phase 3 replaces this
with tree-sitter symbol retrieval as an eval axis.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from codeit.harness.trace import ToolResult
from codeit.tools.workspace import PathContainmentError, Workspace

DEFAULT_MAX_MATCHES = 50
DEFAULT_MAX_SEARCH_CHARS = 8_000

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        ".mypy_cache",
    }
)


def _iter_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in place so os.walk does not descend into them.
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            found.append(Path(dirpath) / name)
    return found


def search(
    workspace: Workspace,
    query: str,
    path: str | None = None,
    *,
    max_matches: int = DEFAULT_MAX_MATCHES,
    max_chars: int = DEFAULT_MAX_SEARCH_CHARS,
) -> ToolResult:
    if not query or not query.strip():
        return ToolResult(ok=False, output="query must not be empty")

    if path:
        try:
            search_root = workspace.resolve_path(path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))
        if not search_root.exists():
            return ToolResult(ok=False, output=f"search path not found: {path}")
    else:
        search_root = workspace.root

    # Treat query as regex when valid; fall back to literal match so searching for
    # code fragments like `foo(` works instead of failing with a regex syntax error.
    try:
        pattern = re.compile(query)
    except re.error:
        pattern = re.compile(re.escape(query))

    hits: list[str] = []
    truncated = False

    for file_path in _iter_files(search_root):
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = file_path.relative_to(workspace.root).as_posix()
        for lineno, line in enumerate(content.splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{rel}:{lineno}: {line.rstrip()}")
                if len(hits) >= max_matches:
                    truncated = True
                    break
        if truncated:
            break

    if not hits:
        # Fallback: match relative filenames when content search finds nothing (e.g. searching
        # for a script name like `expenses.py` or `csv`).
        file_hits: list[str] = []
        for file_path in _iter_files(search_root):
            rel = file_path.relative_to(workspace.root).as_posix()
            if pattern.search(rel) or query.lower() in rel.lower():
                file_hits.append(f"[file] {rel}")
                if len(file_hits) >= max_matches:
                    break
        if file_hits:
            return ToolResult(ok=True, output="\n".join(file_hits))
        return ToolResult(ok=True, output="No matches found.")

    output = "\n".join(hits)
    if len(output) > max_chars:
        output = output[:max_chars] + f"\n... [truncated at {max_chars} chars]"
    elif truncated:
        output += f"\n... [capped at {max_matches} matches; narrow your query or path]"

    return ToolResult(ok=True, output=output)
