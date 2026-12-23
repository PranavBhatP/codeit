"""Workspace path containment and git working-copy helpers.

All file and command tools operate through Workspace so path traversal checks,
git checkpoints/rollback, and session-scoped commits live in one place rather
than being re-implemented per tool.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# Git's well-known empty tree object SHA-1 (used when a repo working tree has zero files).
_EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class PathContainmentError(ValueError):
    """Raised when a requested path escapes the workspace root or targets .git."""


@dataclass(frozen=True)
class WorkspaceCheckpoint:
    """Immutable git tree snapshot of a working copy (tracked + non-ignored untracked files).

    Why a temporary `GIT_INDEX_FILE` + `git write-tree` instead of `git stash`:
    `git stash` mutates the user's stash list and working tree; a temporary index
    captures an exact tree SHA completely invisibly so multi-turn interactive runs
    can diff, revert, or undo a single task without disturbing earlier uncommitted
    work or the user's real staging area.
    """

    tree_sha: str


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

    def _git(
        self,
        *args: str,
        env_extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, **env_extra} if env_extra else None
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
            env=env,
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

    def status_paths(self) -> list[tuple[str, str]]:
        """Return `(xy_status, rel_path)` pairs for modified, staged, or untracked files."""
        proc = self._git("status", "--porcelain", "-uall", "-z")
        if proc.returncode != 0 or not proc.stdout:
            return []
        out: list[tuple[str, str]] = []
        entries = proc.stdout.split("\x00")
        i = 0
        while i < len(entries):
            entry = entries[i]
            if not entry:
                i += 1
                continue
            status = entry[:2]
            rel_path = entry[3:]
            # Renames/copies emit an extra NUL-terminated original path right after.
            if status[0] in ("R", "C") or status[1] in ("R", "C"):
                i += 2
            else:
                i += 1
            if rel_path:
                out.append((status, rel_path))
        return out

    def create_checkpoint(self) -> WorkspaceCheckpoint:
        """Snapshot the current working tree (including non-ignored untracked files)."""
        if not self.is_git_repo():
            raise RuntimeError(f"not a git repository: {self.root}")
        with tempfile.TemporaryDirectory(prefix="codeit-idx-") as tmpdir:
            idx = Path(tmpdir) / "index"
            env = {"GIT_INDEX_FILE": str(idx)}
            add_proc = self._git("add", "-A", env_extra=env)
            if add_proc.returncode != 0:
                raise RuntimeError(f"git checkpoint add failed: {add_proc.stderr.strip()}")
            if not idx.exists():
                return WorkspaceCheckpoint(tree_sha=_EMPTY_TREE_SHA)
            tree_proc = self._git("write-tree", env_extra=env)
            if tree_proc.returncode != 0:
                raise RuntimeError(f"git write-tree failed: {tree_proc.stderr.strip()}")
            return WorkspaceCheckpoint(tree_sha=tree_proc.stdout.strip())

    def _list_tree_paths(self, tree_sha: str) -> set[str]:
        if tree_sha == _EMPTY_TREE_SHA:
            return set()
        proc = self._git("ls-tree", "-r", "--name-only", "-z", tree_sha)
        if proc.returncode != 0:
            return set()
        return {p for p in proc.stdout.split("\x00") if p}

    @staticmethod
    def _matches_prefix(rel_path: str, prefixes: Sequence[str]) -> bool:
        for raw in prefixes:
            prefix = raw.strip("/")
            if not prefix:
                continue
            if rel_path == prefix or rel_path.startswith(f"{prefix}/"):
                return True
        return False

    def restore_checkpoint(
        self,
        checkpoint: WorkspaceCheckpoint,
        *,
        preserve_prefixes: Sequence[str] = (),
    ) -> None:
        """Restore the working copy to `checkpoint` without altering the real git index."""
        if not self.is_git_repo():
            return
        current = self.create_checkpoint()
        if current.tree_sha == checkpoint.tree_sha:
            return

        target_paths = self._list_tree_paths(checkpoint.tree_sha)
        current_paths = self._list_tree_paths(current.tree_sha)

        # Remove files added after the checkpoint (leaving pre-existing untracked
        # files, .gitignored files, and any preserved prefixes such as an in-repo
        # trace directory completely intact).
        for rel in sorted(current_paths - target_paths, reverse=True):
            if preserve_prefixes and self._matches_prefix(rel, preserve_prefixes):
                continue
            try:
                full = self.resolve_path(rel)
            except PathContainmentError:
                continue
            if full.is_file() or full.is_symlink():
                full.unlink(missing_ok=True)
                parent = full.parent
                while parent != self.root and parent.is_dir():
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent

        if target_paths:
            with tempfile.TemporaryDirectory(prefix="codeit-idx-") as tmpdir:
                idx = Path(tmpdir) / "index"
                env = {"GIT_INDEX_FILE": str(idx)}
                self._git("read-tree", checkpoint.tree_sha, env_extra=env)
                self._git("checkout-index", "-a", "-f", env_extra=env)

    def diff_from_checkpoint(
        self,
        checkpoint: WorkspaceCheckpoint,
        *,
        paths: Sequence[str] | None = None,
    ) -> str:
        """Unified diff from `checkpoint` to the live working tree (includes new files)."""
        if not self.is_git_repo():
            return ""
        current = self.create_checkpoint()
        args = ["diff", checkpoint.tree_sha, current.tree_sha]
        if paths:
            args.extend(["--", *paths])
        proc = self._git(*args)
        return proc.stdout if proc.returncode == 0 else ""

    def diff_stat_from_checkpoint(
        self,
        checkpoint: WorkspaceCheckpoint,
        *,
        paths: Sequence[str] | None = None,
    ) -> str:
        """`git diff --stat` from `checkpoint` to the live working tree (includes new files)."""
        if not self.is_git_repo():
            return ""
        current = self.create_checkpoint()
        args = ["diff", "--stat", checkpoint.tree_sha, current.tree_sha]
        if paths:
            args.extend(["--", *paths])
        proc = self._git(*args)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def changed_files_since(
        self,
        checkpoint: WorkspaceCheckpoint,
        *,
        ignore_prefixes: Sequence[str] = (),
    ) -> list[str]:
        """Relative paths created, modified, or deleted since `checkpoint`."""
        if not self.is_git_repo():
            return []
        current = self.create_checkpoint()
        proc = self._git("diff", "--name-only", "-z", checkpoint.tree_sha, current.tree_sha)
        if proc.returncode != 0 or not proc.stdout:
            return []
        paths = {p for p in proc.stdout.split("\x00") if p}
        if ignore_prefixes:
            paths = {p for p in paths if not self._matches_prefix(p, ignore_prefixes)}
        return sorted(paths)

    def diff_paths_against_head(self, paths: Sequence[str]) -> str:
        """Unified diff of specific session-touched paths against HEAD (includes new files)."""
        if not self.is_git_repo() or not paths:
            return ""
        current = self.create_checkpoint()
        head = self._git("rev-parse", "--verify", "HEAD^{tree}")
        base_tree = head.stdout.strip() if head.returncode == 0 else _EMPTY_TREE_SHA
        proc = self._git("diff", base_tree, current.tree_sha, "--", *paths)
        return proc.stdout if proc.returncode == 0 else ""

    def diff_stat_paths_against_head(self, paths: Sequence[str]) -> str:
        """`git diff --stat` of specific session-touched paths against HEAD (includes new files)."""
        if not self.is_git_repo() or not paths:
            return ""
        current = self.create_checkpoint()
        head = self._git("rev-parse", "--verify", "HEAD^{tree}")
        base_tree = head.stdout.strip() if head.returncode == 0 else _EMPTY_TREE_SHA
        proc = self._git("diff", "--stat", base_tree, current.tree_sha, "--", *paths)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def stage_and_commit(
        self,
        message: str,
        *,
        paths: Sequence[str],
    ) -> tuple[bool, str]:
        """Stage ONLY `paths` (additions, edits, deletions) and create a git commit.

        Returns `(True, short_sha)` on success or `(False, error_message)` on failure.
        """
        if not self.is_git_repo():
            return False, f"not a git repository: {self.root}"
        cleaned_msg = message.strip()
        if not cleaned_msg:
            return False, "commit message must not be empty"

        unique_paths: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            rel = raw.strip()
            if not rel or rel in seen:
                continue
            try:
                self.resolve_path(rel)
            except PathContainmentError as exc:
                return False, str(exc)
            seen.add(rel)
            unique_paths.append(rel)

        if not unique_paths:
            return False, "no session-modified files to commit"

        add_proc = self._git("add", "-A", "--", *unique_paths)
        if add_proc.returncode != 0:
            err = add_proc.stderr.strip() or add_proc.stdout.strip() or "git add failed"
            return False, err

        # Confirm the specified paths actually staged a diff against HEAD.
        cached = self._git("diff", "--cached", "--quiet", "--", *unique_paths)
        if cached.returncode == 0:
            return False, "no staged changes to commit"

        lines = cleaned_msg.splitlines()
        subject = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        commit_args = ["commit", "-m", subject]
        if body:
            commit_args.extend(["-m", body])
        # Restrict commit strictly to `unique_paths` (`--only`) when HEAD exists so
        # pre-existing unrelated staged changes are never swept into a codeit commit.
        if self.head_sha() is not None:
            commit_args.extend(["--only", "--", *unique_paths])

        commit_proc = self._git(*commit_args)
        if commit_proc.returncode != 0:
            err = commit_proc.stderr.strip() or commit_proc.stdout.strip() or "git commit failed"
            return False, err

        return True, self.head_sha() or "committed"

    def stash_paths(
        self,
        label: str,
        *,
        paths: Sequence[str],
    ) -> tuple[bool, str]:
        """Stash ONLY `paths` (including newly created untracked files) with a label.

        Used by the interactive dirty-tree switch guard when switching chat sessions
        without sweeping unrelated untracked files into the stash.
        """
        if not self.is_git_repo():
            return False, f"not a git repository: {self.root}"
        unique_paths: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            rel = raw.strip()
            if not rel or rel in seen:
                continue
            try:
                self.resolve_path(rel)
            except PathContainmentError as exc:
                return False, str(exc)
            seen.add(rel)
            unique_paths.append(rel)
        if not unique_paths:
            return False, "no session-modified files to stash"

        msg = label.strip() or "codeit session stash"
        proc = self._git("stash", "push", "-u", "-m", msg, "--", *unique_paths)
        if proc.returncode != 0:
            err = proc.stderr.strip() or proc.stdout.strip() or "git stash failed"
            return False, err
        out = proc.stdout.strip() or f"stashed {len(unique_paths)} file(s)"
        return True, out

    def revert(self) -> None:
        """Restore tracked files and remove untracked files created during a failed edit."""
        if not self.is_git_repo():
            return
        self._git("checkout", "--", ".")
        self._git("clean", "-fd")
