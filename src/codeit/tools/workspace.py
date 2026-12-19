"""Workspace path containment and git working-copy helpers.

All file and command tools operate through Workspace so path traversal checks and
git rollback live in one place rather than being re-implemented per tool.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class PathContainmentError(ValueError):
    """Raised when a requested path escapes the workspace root or targets .git."""


class Workspace:
    """A git-tracked working copy that tools are pinned to."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace root is not a directory: {self.root}")

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a user/model path and ensure it stays inside the workspace root.

        Rejects `..` escapes, symlinks pointing outside the repo, and `.git/` internals.
        """
        if not rel_path or not rel_path.strip():
            raise PathContainmentError("path must not be empty")
        candidate = (self.root / rel_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise PathContainmentError(f"path escapes workspace root: {rel_path!r}")
        git_dir = self.root / ".git"
        if candidate == git_dir or candidate.is_relative_to(git_dir):
            raise PathContainmentError(f"path inside .git is not allowed: {rel_path!r}")
        return candidate

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )

    def is_git_repo(self) -> bool:
        proc = self._git("rev-parse", "--is-inside-work-tree")
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def is_clean(self) -> bool:
        """True when there are no staged, unstaged, or untracked files."""
        proc = self._git("status", "--porcelain")
        return proc.returncode == 0 and proc.stdout.strip() == ""

    def head_sha(self) -> str | None:
        proc = self._git("rev-parse", "--short", "HEAD")
        return proc.stdout.strip() if proc.returncode == 0 else None

    def diff(self, path: str | None = None) -> str:
        args = ["diff", "--", path] if path else ["diff"]
        proc = self._git(*args)
        return proc.stdout if proc.returncode == 0 else ""

    def diff_stat(self) -> str:
        proc = self._git("diff", "--stat")
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def revert(self) -> None:
        """Restore tracked files and remove untracked files created during a failed edit."""
        if not self.is_git_repo():
            return
        self._git("checkout", "--", ".")
        self._git("clean", "-fd")
