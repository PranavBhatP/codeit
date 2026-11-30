"""Unified diff edit strategy applied via `git apply`.

Runs `git apply --check` first so invalid hunks or bad line numbers fail cleanly
without touching any files on disk.
"""

from __future__ import annotations

import subprocess

from pydantic import BaseModel

from codeit.actions.schema import EditFileUdiff, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.workspace import PathContainmentError, Workspace


def _validate_diff_paths(workspace: Workspace, diff_text: str) -> str | None:
    """Reject diff headers that attempt to reference paths outside the workspace."""
    for line in diff_text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            if raw.startswith(("a/", "b/")):
                raw = raw[2:]
            try:
                workspace.resolve_path(raw)
            except PathContainmentError as exc:
                return str(exc)
    return None


class UdiffStrategy:
    name: EditStrategyName = "udiff"
    action_model: type[BaseModel] = EditFileUdiff
    prompt_spec: str = (
        "unified diff (git diff format with --- a/path, +++ b/path, and @@ hunk headers)\n"
        '   {"action":"edit_file","diff":"--- a/file.py\\n+++ b/file.py\\n'
        '@@ -1,2 +1,2 @@\\n-old\\n+new\\n","thought":"..."}'
    )

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileUdiff):
            return ToolResult(ok=False, output="expected udiff edit action")

        diff_text = action.diff
        if not diff_text or not diff_text.strip():
            return ToolResult(ok=False, output="diff must not be empty")

        path_err = _validate_diff_paths(workspace, diff_text)
        if path_err is not None:
            return ToolResult(ok=False, output=path_err)

        # git apply expects a trailing newline on the patch stream.
        if not diff_text.endswith("\n"):
            diff_text += "\n"

        check = subprocess.run(
            ["git", "apply", "--check", "-"],
            cwd=workspace.root,
            input=diff_text,
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode != 0:
            err = (check.stderr or check.stdout).strip() or "git apply --check failed"
            return ToolResult(ok=False, output=f"udiff rejected: {err}")

        applied = subprocess.run(
            ["git", "apply", "-"],
            cwd=workspace.root,
            input=diff_text,
            capture_output=True,
            text=True,
            check=False,
        )
        if applied.returncode != 0:
            workspace.revert()
            err = (applied.stderr or applied.stdout).strip() or "git apply failed"
            return ToolResult(ok=False, output=f"udiff failed to apply: {err}")

        return ToolResult(ok=True, output="applied udiff patch")
