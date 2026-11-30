from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from codeit.tools import Workspace, read_file, run_command, search
from codeit.tools.workspace import PathContainmentError


def _make_git_repo(tmp_path: Path, files: dict[str, str]) -> Workspace:
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@local",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        cwd=tmp_path,
        check=True,
    )
    return Workspace(tmp_path)


def test_workspace_rejects_escape_and_git_dir(tmp_path: Path) -> None:
    ws = _make_git_repo(tmp_path, {"a.py": "x = 1\n"})
    with pytest.raises(PathContainmentError):
        ws.resolve_path("../outside.txt")
    with pytest.raises(PathContainmentError):
        ws.resolve_path("/etc/passwd")
    with pytest.raises(PathContainmentError):
        ws.resolve_path(".git/config")

    outside = tmp_path.parent / "escaped_target.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "escape_link"
    link.symlink_to(outside)
    try:
        with pytest.raises(PathContainmentError):
            ws.resolve_path("escape_link")
    finally:
        link.unlink()
        outside.unlink()


def test_workspace_clean_diff_and_revert(tmp_path: Path) -> None:
    ws = _make_git_repo(tmp_path, {"a.py": "x = 1\n"})
    assert ws.is_git_repo()
    assert ws.is_clean()
    assert ws.head_sha()

    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "untracked.txt").write_text("junk\n", encoding="utf-8")
    assert not ws.is_clean()
    assert "-x = 1" in ws.diff() and "+x = 2" in ws.diff()

    ws.revert()
    assert ws.is_clean()
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "untracked.txt").exists()


def test_read_file_windowing_and_cap(tmp_path: Path) -> None:
    ws = _make_git_repo(tmp_path, {"f.py": "line1\nline2\nline3\nline4\n"})
    res = read_file(ws, "f.py", start_line=2, end_line=3)
    assert res.ok
    assert res.output == "2: line2\n3: line3"

    capped = read_file(ws, "f.py", max_chars=10)
    assert capped.ok
    assert "truncated at 10 chars" in capped.output

    missing = read_file(ws, "nope.py")
    assert not missing.ok
    assert "not found" in missing.output

    bad_range = read_file(ws, "f.py", start_line=3, end_line=1)
    assert not bad_range.ok


def test_search_literal_fallback_and_caps(tmp_path: Path) -> None:
    ws = _make_git_repo(
        tmp_path,
        {
            "src/a.py": "def foo(x):\n    return foo(x - 1)\n",
            "src/b.py": "bar = 1\n",
        },
    )
    # Invalid regex `foo(` falls back to literal substring search.
    res = search(ws, "foo(", path="src")
    assert res.ok
    assert "src/a.py:1:" in res.output
    assert "src/a.py:2:" in res.output

    capped = search(ws, "foo", max_matches=1)
    assert capped.ok
    assert "capped at 1 matches" in capped.output

    empty = search(ws, "does_not_exist_xyz")
    assert empty.ok
    assert "No matches" in empty.output


def test_run_command_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_git_repo(tmp_path, {"a.py": "x = 1\n"})
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "should_not_leak")

    # Env scrubbing: secret is stripped from child process.
    res = run_command(
        ws,
        [sys.executable, "-c", "import os; print(os.environ.get('SUPER_SECRET_TOKEN', 'CLEAN'))"],
    )
    assert res.ok
    assert "CLEAN" in res.output
    assert "should_not_leak" not in res.output

    # Output truncation.
    big = run_command(
        ws,
        [sys.executable, "-c", "print('A' * 500)"],
        max_output_chars=50,
    )
    assert big.ok
    assert "truncated at 50 chars" in big.output

    # Timeout.
    timed = run_command(
        ws,
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_s=0.1,
    )
    assert not timed.ok
    assert "timed out" in timed.output

    # Deny-list blocks destructive binaries, shells, and destructive git subcommands.
    assert not run_command(ws, ["rm", "-rf", "a.py"]).ok
    assert not run_command(ws, ["bash", "-c", "echo hi"]).ok
    assert not run_command(ws, ["git", "push"]).ok

    # Read-only git stays allowed.
    status = run_command(ws, ["git", "status", "--porcelain"])
    assert status.ok
    assert os.path.exists(tmp_path / "a.py")
