"""Shared pre-apply validation and per-file rollback helpers for edit strategies.

Why stdlib `ast.parse` instead of tree-sitter for Python syntax checks:
`ast.parse` validates against the exact CPython 3.12 grammar that will execute the
code and reports crisp line-numbered `SyntaxError` messages without grammar skew.

Why per-file rollback instead of `workspace.revert()` inside a strategy:
In multi-file edits across turns, a failed edit on file B must not wipe out a valid
edit applied to file A in an earlier turn. Run-level rollback (`workspace.revert()`)
is owned by the loop when the overall run fails.
"""

from __future__ import annotations

import ast
from pathlib import Path


def validate_python_syntax(rel_path: str, content: str) -> str | None:
    """Return an error message if `rel_path` is a `.py` file that fails to parse."""
    if Path(rel_path).suffix != ".py":
        return None
    try:
        ast.parse(content, filename=rel_path)
    except SyntaxError as exc:
        lineno = f" (line {exc.lineno})" if exc.lineno is not None else ""
        msg = exc.msg or "invalid syntax"
        return f"python syntax error in {rel_path}{lineno}: {msg}"
    return None


def snapshot_files(paths: list[Path]) -> dict[Path, bytes | None]:
    """Capture pre-edit bytes for each path (`None` if the file did not exist)."""
    snap: dict[Path, bytes | None] = {}
    for path in paths:
        if path.exists() and path.is_file():
            snap[path] = path.read_bytes()
        else:
            snap[path] = None
    return snap


def restore_snapshot(snapshot: dict[Path, bytes | None], *, workspace_root: Path) -> None:
    """Restore files from a pre-edit snapshot and prune empty newly-created parent dirs."""
    for path, previous in snapshot.items():
        if previous is None:
            if path.exists() and path.is_file():
                path.unlink()
            # Prune empty parent directories created by this failed edit, stopping at root.
            parent = path.parent
            while parent != workspace_root and parent.is_relative_to(workspace_root):
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(previous)
