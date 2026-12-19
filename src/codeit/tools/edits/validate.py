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

_CODE_LINE_PREFIXES = ("import ", "from ", "def ", "class ", "async ", "@")


def _syntax_error_hint(
    rel_path: str,
    lines: list[str],
    exc: SyntaxError,
    offending_line: str | None,
) -> str:
    """Return a general diagnostic hint for common JSON-encoding Python syntax mistakes."""
    msg_lower = (exc.msg or "").lower()
    if offending_line is not None and "line continuation character" in msg_lower:
        if "\\n" in offending_line or "\\t" in offending_line:
            return (
                " Hint: offending line contains literal '\\n'/'\\t' text instead of real "
                "newlines/tabs; emit actual whitespace (single-escaped in JSON)."
            )

    if exc.lineno == 1 and offending_line is not None:
        stripped = offending_line.strip()
        if (
            stripped
            and not stripped.startswith(("#", '"', "'"))
            and not stripped.startswith(_CODE_LINE_PREFIXES)
        ):
            # Only suggest a docstring wrapper if quoting line 1 makes the entire module valid.
            quote = '"""' if '"""' not in stripped else "'''"
            if quote not in stripped:
                candidate = "\n".join([f"{quote}{stripped}{quote}", *lines[1:]])
                try:
                    ast.parse(candidate, filename=rel_path)
                except SyntaxError:
                    return ""
                return (
                    " Hint: line 1 looks like unquoted prose — if it is a module docstring, "
                    "wrap it in triple quotes ('''...''' or \"\"\"...\"\"\"), or prefix with '#'."
                )
    return ""


def validate_python_syntax(rel_path: str, content: str) -> str | None:
    """Return an error message if `rel_path` is a `.py` file that fails to parse."""
    if Path(rel_path).suffix != ".py":
        return None
    try:
        ast.parse(content, filename=rel_path)
    except SyntaxError as exc:
        lineno = f" (line {exc.lineno})" if exc.lineno is not None else ""
        msg = exc.msg or "invalid syntax"
        offending = ""
        offending_line: str | None = None
        lines = content.splitlines()
        if exc.lineno is not None and 1 <= exc.lineno <= len(lines):
            offending_line = lines[exc.lineno - 1]
            offending = f" -> {offending_line!r}"
        hint = _syntax_error_hint(rel_path, lines, exc, offending_line)
        base = (
            f"python syntax error in {rel_path}{lineno}: {msg}{offending} (file was not modified)"
        )
        return f"{base}.{hint}" if hint else base
    return None


def _top_level_symbols(source: str, filename: str) -> set[str] | None:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return None
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _top_level_assigned_names(source: str, filename: str) -> set[str]:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def validate_python_symbol_preservation(
    rel_path: str,
    existing: str,
    content: str,
) -> str | None:
    """Reject whole_file rewrites that silently drop existing top-level classes/functions.

    Small models often treat `whole_file` as a partial patch and emit only the function(s)
    they changed, erasing untouched classes/helpers from the working copy. Once written,
    subsequent `read_file` calls return the corrupted file and the model loses its reference.
    """
    if Path(rel_path).suffix != ".py":
        return None
    old_syms = _top_level_symbols(existing, rel_path)
    new_syms = _top_level_symbols(content, rel_path)
    if not old_syms or new_syms is None:
        return None
    dropped = sorted(old_syms - new_syms)
    if not dropped:
        return None

    # Distinguish rewriting `def foo` into `foo = lambda ...` from dropping `foo` completely
    # so the error tells the model the exact fix instead of a confusing "dropped symbol" error.
    assigned = _top_level_assigned_names(content, rel_path)
    reassigned = [name for name in dropped if name in assigned]
    missing = [name for name in dropped if name not in assigned]
    if reassigned and not missing:
        return (
            f"whole_file rewrite replaced top-level def/class {reassigned} with "
            f"assignment/lambda in {rel_path}; keep them as proper def/class definitions "
            "(file was not modified)"
        )
    if reassigned and missing:
        return (
            f"whole_file rewrite dropped top-level symbol(s) {missing} and replaced "
            f"{reassigned} with assignment/lambda in {rel_path}; emit the complete file "
            "keeping all existing def/class definitions intact (file was not modified)"
        )
    return (
        f"whole_file rewrite dropped existing top-level symbol(s) {dropped} from {rel_path}; "
        "emit the complete file including all untouched classes, functions, and imports "
        "(file was not modified)"
    )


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
