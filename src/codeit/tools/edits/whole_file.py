"""Whole-file rewrite edit strategy.

The simplest baseline: replaces the entire file with `content`. Costs more output
tokens than search_replace or udiff, but eliminates matching and line-number errors —
often competitive on 3B–7B models.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from codeit.actions.schema import EditFileWholeFile, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.edits.validate import (
    restore_snapshot,
    snapshot_files,
    validate_python_symbol_preservation,
    validate_python_syntax,
)
from codeit.tools.workspace import PathContainmentError, Workspace

_LINE_PREFIX_RE = re.compile(r"^(\d+): ?(.*)$")


def _strip_read_file_line_numbers(content: str) -> tuple[str, bool]:
    """Strip copied `1: `, `2: `, ... prefixes emitted by `read_file` when every line matches.

    Small models occasionally echo `read_file`'s line-number gutter verbatim into
    `whole_file` rewrites. Requiring >= 2 lines with strictly sequential numbering
    starting at 1 avoids ever touching legitimate source files.
    """
    lines = content.splitlines()
    if len(lines) < 2:
        return content, False
    stripped: list[str] = []
    for expected, line in enumerate(lines, start=1):
        m = _LINE_PREFIX_RE.match(line)
        if m is None or int(m.group(1)) != expected:
            return content, False
        stripped.append(m.group(2))
    trailing_nl = "\n" if content.endswith("\n") else ""
    return "\n".join(stripped) + trailing_nl, True


class WholeFileStrategy:
    name: EditStrategyName = "whole_file"
    action_model: type[BaseModel] = EditFileWholeFile
    prompt_spec: str = (
        "rewrite the entire file with the new contents (no line-number prefixes)\n"
        '   {"action":"edit_file","path":"...","content":"full file text...","thought":"..."}'
    )

    def __init__(self, *, allow_symbol_removal: bool = False) -> None:
        self.allow_symbol_removal = allow_symbol_removal

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileWholeFile):
            return ToolResult(ok=False, output="expected whole_file edit action")

        if not action.content or not action.content.strip():
            return ToolResult(ok=False, output="content must not be empty or whitespace-only")

        content, stripped_prefixes = _strip_read_file_line_numbers(action.content)

        try:
            target = workspace.resolve_path(action.path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists() and not target.is_file():
            return ToolResult(ok=False, output=f"not a regular file: {action.path}")

        existing: str | None = None
        if target.exists():
            try:
                existing = target.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                existing = None
            if existing is not None and existing == content:
                return ToolResult(
                    ok=False,
                    output=f"no-op edit: new content is identical to existing {action.path}",
                )

        # Validate Python syntax before creating parent directories or writing to disk.
        syntax_err = validate_python_syntax(action.path, content)
        if syntax_err is not None:
            return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")

        # Prevent partial-snippet whole_file overwrites from silently erasing untouched symbols.
        if existing is not None and not self.allow_symbol_removal:
            sym_err = validate_python_symbol_preservation(action.path, existing, content)
            if sym_err is not None:
                return ToolResult(ok=False, output=f"edit rejected: {sym_err}")

        snap = snapshot_files([target])
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            restore_snapshot(snap, workspace_root=workspace.root)
            return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")

        note = ", stripped line-number prefixes" if stripped_prefixes else ""
        return ToolResult(ok=True, output=f"wrote {action.path} (whole_file{note})")
