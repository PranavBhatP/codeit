from __future__ import annotations

import subprocess
from pathlib import Path

from codeit.tools import Workspace, search_symbols


def _make_repo(tmp_path: Path, files: dict[str, str]) -> Workspace:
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


def test_tree_sitter_finds_functions_classes_methods_and_docstrings(tmp_path: Path) -> None:
    ws = _make_repo(
        tmp_path,
        {
            "pkg/math_utils.py": (
                "class Calculator:\n"
                '    """Simple calculator."""\n'
                "\n"
                "    @staticmethod\n"
                "    def paginate(items: list[int], page: int) -> list[int]:\n"
                '        """Return one page."""\n'
                "        return items\n"
                "\n"
                "def paginate_all(items: list[int]) -> list[int]:\n"
                "    return items\n"
            ),
            "pkg/notes.txt": "MAGIC_LITERAL_TOKEN = 42\n",
        },
    )

    res = search_symbols(ws, "paginate")
    assert res.ok
    lines = res.output.splitlines()
    # Exact symbol name `paginate` ranks ahead of substring `paginate_all`.
    assert "pkg/math_utils.py:4-7: def paginate" in lines[0]
    assert "Return one page." in lines[0]
    assert any("paginate_all" in line for line in lines)

    cls_res = search_symbols(ws, "Calculator")
    assert cls_res.ok
    assert "class Calculator:" in cls_res.output
    assert "Simple calculator." in cls_res.output

    # Non-symbol literal query falls back to grep cleanly.
    fallback = search_symbols(ws, "MAGIC_LITERAL_TOKEN")
    assert fallback.ok
    assert "[grep fallback]" in fallback.output
    assert "pkg/notes.txt:1:" in fallback.output

    # Path containment still enforced.
    esc = search_symbols(ws, "paginate", path="../outside")
    assert not esc.ok


def test_tree_sitter_search_includes_cross_file_references(tmp_path: Path) -> None:
    ws = _make_repo(
        tmp_path,
        {
            "pkg/config.py": (
                "def load_cfg(raw: dict[str, str]) -> dict[str, str]:\n    return raw\n"
            ),
            "pkg/loader.py": (
                "from pkg.config import load_cfg\n\ndef build(raw):\n    return load_cfg(raw)\n"
            ),
            "pkg/runner.py": "from pkg.config import load_cfg\n",
        },
    )
    res = search_symbols(ws, "load_cfg")
    assert res.ok
    assert "pkg/config.py:1-2: def load_cfg" in res.output
    assert "[References]" in res.output
    assert "pkg/loader.py:1: from pkg.config import load_cfg" in res.output
    assert "pkg/loader.py:4:     return load_cfg(raw)" in res.output
    assert "pkg/runner.py:1: from pkg.config import load_cfg" in res.output
    # The definition line itself must not be duplicated under [References].
    refs_section = res.output.split("[References]", 1)[1]
    assert "pkg/config.py:1:" not in refs_section
