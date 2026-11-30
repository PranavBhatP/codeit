"""Whole-file rewrite edit strategy.

The simplest baseline: replaces the entire file with `content`. Costs more output
tokens than search_replace or udiff, but eliminates matching and line-number errors —
often competitive on 3B–7B models.
"""

from __future__ import annotations

from pydantic import BaseModel

from codeit.actions.schema import EditFileWholeFile, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.workspace import PathContainmentError, Workspace


class WholeFileStrategy:
    name: EditStrategyName = "whole_file"
    action_model: type[BaseModel] = EditFileWholeFile
    prompt_spec: str = (
        'rewrite the entire file with the new contents\n'
        '   {"action":"edit_file","path":"...","content":"full file text...","thought":"..."}'
    )

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileWholeFile):
            return ToolResult(ok=False, output="expected whole_file edit action")

        if not action.content:
            return ToolResult(ok=False, output="content must not be empty")

        try:
            target = workspace.resolve_path(action.path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists() and not target.is_file():
            return ToolResult(ok=False, output=f"not a regular file: {action.path}")

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(action.content, encoding="utf-8")
        except OSError as exc:
            workspace.revert()
            return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")

        return ToolResult(ok=True, output=f"wrote {action.path} (whole_file)")
