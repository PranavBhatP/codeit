"""Offline unit tests for index-neutral git checkpoints and session-scoped commits."""

from __future__ import annotations

import subprocess
from pathlib import Path

from codeit.tools.workspace import Workspace


def _init_repo(repo: Path, files: dict[str, str]) -> Workspace:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return Workspace(repo)


def test_checkpoint_restore_preserves_prior_edits_and_preexisting_untracked(
    tmp_path: Path,
) -> None:
    ws = _init_repo(tmp_path / "repo", {"app.py": "x = 1\n", "other.py": "y = 1\n"})

    # User already has an unrelated untracked file + accepted Task 1 edit.
    (ws.root / "scratch.txt").write_text("do not touch\n", encoding="utf-8")
    (ws.root / "app.py").write_text("x = 2\n", encoding="utf-8")

    # Checkpoint before Task 2 must not pollute git stash or real index.
    cp2 = ws.create_checkpoint()
    stash_list = subprocess.run(
        ["git", "stash", "list"], cwd=ws.root, capture_output=True, text=True, check=True
    ).stdout
    assert stash_list == ""

    # Task 2 mutates app.py, deletes other.py, and creates a new file inside a subdir.
    (ws.root / "app.py").write_text("x = 999\n", encoding="utf-8")
    (ws.root / "other.py").unlink()
    new_file = ws.root / "pkg" / "bad.py"
    new_file.parent.mkdir(parents=True, exist_ok=True)
    new_file.write_text("broken = True\n", encoding="utf-8")

    assert ws.changed_files_since(cp2) == ["app.py", "other.py", "pkg/bad.py"]
    diff_t2 = ws.diff_from_checkpoint(cp2)
    assert "pkg/bad.py" in diff_t2
    assert "+broken = True" in diff_t2

    # Restoring cp2 reverts ONLY Task 2 while keeping Task 1 and scratch.txt intact.
    ws.restore_checkpoint(cp2)
    assert (ws.root / "app.py").read_text(encoding="utf-8") == "x = 2\n"
    assert (ws.root / "other.py").read_text(encoding="utf-8") == "y = 1\n"
    assert (ws.root / "scratch.txt").read_text(encoding="utf-8") == "do not touch\n"
    assert not new_file.exists()
    assert not new_file.parent.exists()


def test_stage_and_commit_only_commits_session_paths(tmp_path: Path) -> None:
    ws = _init_repo(tmp_path / "repo", {"calc.py": "def add(a, b): return a - b\n"})

    # Stray untracked file must never be staged or committed.
    (ws.root / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    # Session edits calc.py and creates helper.py.
    (ws.root / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (ws.root / "helper.py").write_text("VAL = 42\n", encoding="utf-8")

    ok, sha = ws.stage_and_commit(
        "fix: add instead of subtract\n\n- updated calc.py\n- added helper.py",
        paths=["calc.py", "helper.py"],
    )
    assert ok is True
    assert sha

    committed_files = subprocess.run(
        ["git", "show", "--name-only", "--pretty=format:", "HEAD"],
        cwd=ws.root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    committed_set = {f for f in committed_files if f}
    assert committed_set == {"calc.py", "helper.py"}
    assert ".env.local" not in committed_set

    # Stray file remains untracked in working tree.
    status_map = dict((path, st) for st, path in ws.status_paths())
    assert ".env.local" in status_map
    assert "calc.py" not in status_map
    assert "helper.py" not in status_map


def test_stash_paths_stashes_only_session_files(tmp_path: Path) -> None:
    ws = _init_repo(tmp_path / "repo", {"app.py": "x = 1\n"})
    (ws.root / "stray.txt").write_text("keep me\n", encoding="utf-8")
    (ws.root / "app.py").write_text("x = 2\n", encoding="utf-8")
    (ws.root / "new_mod.py").write_text("y = 3\n", encoding="utf-8")

    ok, detail = ws.stash_paths("codeit:test-session", paths=["app.py", "new_mod.py"])
    assert ok is True
    assert detail

    assert (ws.root / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (ws.root / "new_mod.py").exists()
    # Unrelated stray untracked file must remain untouched.
    assert (ws.root / "stray.txt").read_text(encoding="utf-8") == "keep me\n"

    stashes = subprocess.run(
        ["git", "stash", "list"], cwd=ws.root, capture_output=True, text=True, check=True
    ).stdout
    assert "codeit:test-session" in stashes
