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
from codeit.tools.retrieval import RetrievalMode, search_symbols
from codeit.tools.run import run_command
from codeit.tools.search import search
from codeit.tools.workspace import Workspace


def dispatch_action(
    workspace: Workspace,
    action: Action,
    *,
    edit_strategy: EditStrategy | None = None,
    retrieval: RetrievalMode = "grep",
    read_only: bool = False,
) -> ToolResult:
    if isinstance(action, ReadFile):
        return read_file(
            workspace,
            action.path,
            start_line=action.start_line,
            end_line=action.end_line,
        )
    if isinstance(action, Search):
        if retrieval == "tree_sitter":
            return search_symbols(workspace, action.query, path=action.path)
        return search(workspace, action.query, path=action.path)
    if isinstance(action, (EditFileSearchReplace, EditFileUdiff, EditFileWholeFile)):
        if read_only:
            return ToolResult(
                ok=False,
                output=(
                    "read-only mode: edit_file is disabled; "
                    "use read_file, search, or done to answer the question"
                ),
            )
        strategy = edit_strategy or get_edit_strategy()
        return strategy.apply(workspace, action)
    if isinstance(action, RunCommand):
        if read_only:
            return ToolResult(
                ok=False,
                output=(
                    "read-only mode: run_command is disabled; "
                    "use read_file, search, or done to answer the question"
                ),
            )
        return run_command(workspace, action.argv)
    if isinstance(action, Done):
        return ToolResult(ok=True, output=action.summary or "done")
    return ToolResult(ok=False, output=f"unsupported action: {type(action).__name__}")
