"""Dispatches a validated Action to the corresponding tool.

Tool failures are returned as `ToolResult(ok=False, ...)` data so the model can
read the error and adjust on the next turn; exceptions are reserved for harness bugs.
"""

from __future__ import annotations

from codeit.actions.schema import (
    Action,
    Done,
    EditFileSearchReplace,
    EditFileUdiff,
    EditFileWholeFile,
    ReadFile,
    RunCommand,
    Search,
)
from codeit.harness.trace import ToolResult
from codeit.tools.edits import EditStrategy, get_edit_strategy
from codeit.tools.read import read_file
from codeit.tools.run import run_command
from codeit.tools.search import search
from codeit.tools.workspace import Workspace


def dispatch_action(
    workspace: Workspace,
    action: Action,
    *,
    edit_strategy: EditStrategy | None = None,
) -> ToolResult:
    if isinstance(action, ReadFile):
        return read_file(
            workspace,
            action.path,
            start_line=action.start_line,
            end_line=action.end_line,
        )
    if isinstance(action, Search):
       return search(workspace, action.query, path=action.path)
    if isinstance(action, (EditFileSearchReplace, EditFileUdiff, EditFileWholeFile)):
        strategy = edit_strategy or get_edit_strategy()
        return strategy.apply(workspace, action)
    if isinstance(action, RunCommand):
        return run_command(workspace, action.argv)
    if isinstance(action, Done):
        return ToolResult(ok=True, output=action.summary or "done")
    return ToolResult(ok=False, output=f"unsupported action: {type(action).__name__}")
