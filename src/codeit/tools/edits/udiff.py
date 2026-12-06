"""Unified diff edit strategy applied via `git apply`.

Runs `git apply --check` first so invalid hunks or bad line numbers fail cleanly
without touching any files on disk. For Python targets, snapshots touched files
before applying and rolls back only those files if any modified `.py` file fails
to parse — keeping multi-file patches atomic without clobbering edits from earlier turns.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel

from codeit.actions.schema import EditFileUdiff, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.edits.validate import (
    restore_snapshot,
    snapshot_files,
    validate_python_syntax,
)
from codeit.tools.workspace import PathContainmentError, Workspace


def _strip_diff_prefix(raw: str) -> str:
    if raw.startswith(("a/", "b/")):
        return raw[2:]
    return raw


def _validate_and_collect_diff(
    workspace: Workspace, diff_text: str
) -> tuple[list[tuple[str, Path]], str | None]:
    """Validate diff headers/hunks stay inside the workspace and return touched paths."""
    touched: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    has_hunk = False
    has_change_line = False
    in_hunk = False

    def _record(raw_path: str) -> str | None:
        if raw_path == "/dev/null":
            return None
        rel = _strip_diff_prefix(raw_path)
        try:
            resolved = workspace.resolve_path(rel)
        except PathContainmentError as exc:
            return str(exc)
        if resolved not in seen:
            seen.add(resolved)
            touched.append((rel, resolved))
        return None

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
            parts = line.split()
            if len(parts) >= 4:
                for token in (parts[2], parts[3]):
                    err = _record(token)
                    if err is not None:
                        return [], err
        elif line.startswith(("--- ", "+++ ")):
            in_hunk = False
            raw = line[4:].split("\t", 1)[0].strip()
            err = _record(raw)
            if err is not None:
                return [], err
        elif line.startswith("@@ "):
            has_hunk = True
            in_hunk = True
        elif in_hunk and line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            has_change_line = True

    if not touched:
        return [], "udiff rejected: no target file headers found"
    if not has_hunk or not has_change_line:
        return [], "udiff rejected: diff contains no changes"
    return touched, None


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

        touched, diff_err = _validate_and_collect_diff(workspace, diff_text)
        if diff_err is not None:
            return ToolResult(ok=False, output=diff_err)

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

        snap = snapshot_files([resolved for _, resolved in touched])
        applied = subprocess.run(
            ["git", "apply", "-"],
            cwd=workspace.root,
            input=diff_text,
            capture_output=True,
            text=True,
            check=False,
        )
        if applied.returncode != 0:
            restore_snapshot(snap, workspace_root=workspace.root)
            err = (applied.stderr or applied.stdout).strip() or "git apply failed"
            return ToolResult(ok=False, output=f"udiff failed to apply: {err}")

        # Post-apply Python syntax check: if any touched .py file fails to parse, roll back
        # every file touched by this patch atomically.
        for rel, resolved in touched:
            if resolved.exists() and resolved.is_file() and resolved.suffix == ".py":
                try:
                    content = resolved.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                syntax_err = validate_python_syntax(rel, content)
                if syntax_err is not None:
                    restore_snapshot(snap, workspace_root=workspace.root)
                    return ToolResult(ok=False, output=f"udiff rejected: {syntax_err}")

        return ToolResult(ok=True, output="applied udiff patch")
