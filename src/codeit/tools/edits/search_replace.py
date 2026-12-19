"""Exact-match search/replace edit strategy (default).

Requires `old_string` to appear exactly once in the target file. Rejecting 0 or >1
matches avoids silent mis-edits without making the model compute line numbers.
"""

from __future__ import annotations

from pydantic import BaseModel

from codeit.actions.schema import EditFileSearchReplace, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.edits.validate import (
    restore_snapshot,
    snapshot_files,
    validate_python_syntax,
)
from codeit.tools.workspace import PathContainmentError, Workspace


class SearchReplaceStrategy:
    name: EditStrategyName = "search_replace"
    action_model: type[BaseModel] = EditFileSearchReplace
    prompt_spec: str = (
        "exact search/replace in one file (old_string must match uniquely)\n"
        '   {"action":"edit_file","path":"...","old_string":"...",'
        '"new_string":"...","thought":"..."}'
    )

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileSearchReplace):
            return ToolResult(ok=False, output="expected search_replace edit action")

        try:
            target = workspace.resolve_path(action.path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))

        # Allow creating a brand-new file when `old_string == ""` on a non-existent path
        # (small models naturally attempt this when asked to create a file). Existing files
        # still require a non-empty `old_string` so accidental wipes remain impossible.
        if not target.exists():
            if not action.old_string:
                if not action.new_string or not action.new_string.strip():
                    return ToolResult(
                        ok=False,
                        output="new_string must not be empty when creating a new file",
                    )
                syntax_err = validate_python_syntax(action.path, action.new_string)
                if syntax_err is not None:
                    return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")
                snap = snapshot_files([target])
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(action.new_string, encoding="utf-8")
                except OSError as exc:
                    restore_snapshot(snap, workspace_root=workspace.root)
                    return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")
                return ToolResult(ok=True, output=f"created {action.path} (search_replace)")
            return ToolResult(ok=False, output=f"file not found: {action.path}")

        if not action.old_string:
            return ToolResult(ok=False, output="old_string must not be empty")
        if action.old_string == action.new_string:
            return ToolResult(
                ok=False,
                output="no-op edit: old_string and new_string are identical",
            )

        if not target.is_file():
            return ToolResult(ok=False, output=f"not a regular file: {action.path}")

        try:
            original = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            return ToolResult(ok=False, output=f"failed to read {action.path}: {exc}")

        count = original.count(action.old_string)
        if count == 0:
            return ToolResult(
                ok=False,
                output=f"old_string not found in {action.path}; read the file to verify exact text",
            )
        if count > 1:
            return ToolResult(
                ok=False,
                output=(
                    f"old_string matched {count} times in {action.path}; "
                    "include more surrounding lines so it matches uniquely"
                ),
            )

        updated = original.replace(action.old_string, action.new_string, 1)
        syntax_err = validate_python_syntax(action.path, updated)
        if syntax_err is not None:
            return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")

        snap = snapshot_files([target])
        try:
            target.write_text(updated, encoding="utf-8")
        except OSError as exc:
            restore_snapshot(snap, workspace_root=workspace.root)
            return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")

        return ToolResult(ok=True, output=f"applied search_replace edit to {action.path}")
