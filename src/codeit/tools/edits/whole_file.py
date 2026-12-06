"""Whole-file rewrite edit strategy.

The simplest baseline: replaces the entire file with `content`. Costs more output
tokens than search_replace or udiff, but eliminates matching and line-number errors —
often competitive on 3B–7B models.
"""

from __future__ import annotations

from pydantic import BaseModel

from codeit.actions.schema import EditFileWholeFile, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.edits.validate import (
    restore_snapshot,
    snapshot_files,
    validate_python_syntax,
)
from codeit.tools.workspace import PathContainmentError, Workspace


class WholeFileStrategy:
    name: EditStrategyName = "whole_file"
    action_model: type[BaseModel] = EditFileWholeFile
    prompt_spec: str = (
        "rewrite the entire file with the new contents\n"
        '   {"action":"edit_file","path":"...","content":"full file text...","thought":"..."}'
    )

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileWholeFile):
            return ToolResult(ok=False, output="expected whole_file edit action")

        if not action.content or not action.content.strip():
            return ToolResult(ok=False, output="content must not be empty or whitespace-only")

        try:
            target = workspace.resolve_path(action.path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists() and not target.is_file():
            return ToolResult(ok=False, output=f"not a regular file: {action.path}")

        if target.exists():
            try:
                existing = target.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                existing = None
            if existing is not None and existing == action.content:
                return ToolResult(
                    ok=False,
                    output=f"no-op edit: new content is identical to existing {action.path}",
                )

        # Validate Python syntax before creating parent directories or writing to disk.
        syntax_err = validate_python_syntax(action.path, action.content)
        if syntax_err is not None:
            return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")

        snap = snapshot_files([target])
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(action.content, encoding="utf-8")
        except OSError as exc:
            restore_snapshot(snap, workspace_root=workspace.root)
            return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")

        return ToolResult(ok=True, output=f"wrote {action.path} (whole_file)")
