from __future__ import annotations

import subprocess
from pathlib import Path

from codeit.actions import (
    EditFileSearchReplace,
    EditFileUdiff,
    EditFileWholeFile,
    action_json_schema,
    parse_action,
)
from codeit.tools import Workspace, dispatch_action, get_edit_strategy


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


def test_search_replace_valid_and_failed_leaves_clean_tree(tmp_path: Path) -> None:
    ws = _make_repo(tmp_path, {"calc.py": "def add(a, b):\n    return a - b\n"})
    strategy = get_edit_strategy("search_replace")

    # Failed edit (no match) leaves tree clean.
    bad = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="calc.py", old_string="not here", new_string="x"
        ),
        edit_strategy=strategy,
    )
    assert not bad.ok
    assert ws.is_clean()

    # Valid edit produces exact git diff.
    good = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="calc.py",
            old_string="return a - b",
            new_string="return a + b",
        ),
        edit_strategy=strategy,
    )
    assert good.ok
    diff = ws.diff()
    assert "-    return a - b" in diff
    assert "+    return a + b" in diff


def test_search_replace_rejects_ambiguous_match(tmp_path: Path) -> None:
    ws = _make_repo(tmp_path, {"dup.py": "x = 1\nx = 1\n"})
    res = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="dup.py", old_string="x = 1", new_string="x = 2"
        ),
        edit_strategy=get_edit_strategy("search_replace"),
    )
    assert not res.ok
    assert "matched 2 times" in res.output
    assert ws.is_clean()


def test_udiff_valid_and_failed_leaves_clean_tree(tmp_path: Path) -> None:
    ws = _make_repo(tmp_path, {"calc.py": "def add(a, b):\n    return a - b\n"})
    strategy = get_edit_strategy("udiff")

    # Bad hunk fails cleanly without modifying disk.
    bad_diff = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n-    return 999\n+    return 0\n"
    )
    bad = dispatch_action(
        ws,
        EditFileUdiff(action="edit_file", diff=bad_diff),
        edit_strategy=strategy,
    )
    assert not bad.ok
    assert ws.is_clean()

    # Path escape rejected.
    escape = dispatch_action(
        ws,
        EditFileUdiff(
            action="edit_file",
            diff="--- a/../evil.py\n+++ b/../evil.py\n@@ -1 +1 @@\n-a\n+b\n",
        ),
        edit_strategy=strategy,
    )
    assert not escape.ok
    assert ws.is_clean()

    # Valid udiff applies cleanly.
    good_diff = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n-    return a - b\n+    return a + b\n"
    )
    good = dispatch_action(
        ws,
        EditFileUdiff(action="edit_file", diff=good_diff),
        edit_strategy=strategy,
    )
    assert good.ok
    assert "+    return a + b" in ws.diff()


def test_whole_file_valid_and_failed_leaves_clean_tree(tmp_path: Path) -> None:
    ws = _make_repo(tmp_path, {"calc.py": "def add(a, b):\n    return a - b\n"})
    strategy = get_edit_strategy("whole_file")

    empty = dispatch_action(
        ws,
        EditFileWholeFile(action="edit_file", path="calc.py", content=""),
        edit_strategy=strategy,
    )
    assert not empty.ok
    assert ws.is_clean()

    good = dispatch_action(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="calc.py",
            content="def add(a, b):\n    return a + b\n",
        ),
        edit_strategy=strategy,
    )
    assert good.ok
    assert "+    return a + b" in ws.diff()


def test_schema_and_parser_parameterized_by_edit_strategy() -> None:
    udiff_schema = action_json_schema("udiff")
    assert "EditFileUdiff" in udiff_schema["$defs"]
    assert "EditFileSearchReplace" not in udiff_schema["$defs"]

    whole_schema = action_json_schema("whole_file")
    assert "EditFileWholeFile" in whole_schema["$defs"]

    act_u, path_u = parse_action(
        '{"action":"edit_file","diff":"--- a/f\\n+++ b/f\\n"}',
        schema_constrained=True,
        edit_strategy="udiff",
    )
    assert isinstance(act_u, EditFileUdiff)
    assert path_u == "constrained"

    act_w, path_w = parse_action(
        '{"action":"edit_file","path":"f.py","content":"x = 1\\n"}',
        schema_constrained=True,
        edit_strategy="whole_file",
    )
    assert isinstance(act_w, EditFileWholeFile)
    assert path_w == "constrained"


def test_whole_file_symbol_preservation_guard(tmp_path: Path) -> None:
    from codeit.tools.edits.whole_file import WholeFileStrategy

    original = (
        "class LogEntry:\n    pass\n\n\n"
        "def parse_line(s: str) -> str:\n    return s\n\n\n"
        "def parse_log(t: str) -> list[str]:\n    return [parse_line(t)]\n"
    )
    ws = _make_repo(tmp_path, {"parser.py": original})

    # Partial rewrite that drops LogEntry and parse_log -> rejected, file untouched!
    strat = WholeFileStrategy()
    bad = strat.apply(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="parser.py",
            content="def parse_line(s: str) -> str:\n    return s.strip()\n",
        ),
    )
    assert not bad.ok
    assert "LogEntry" in bad.output
    assert "parse_log" in bad.output
    assert (tmp_path / "parser.py").read_text(encoding="utf-8") == original

    # Rewriting def functions as lambda assignments produces a targeted def/lambda diagnostic.
    lam = strat.apply(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="parser.py",
            content=(
                "class LogEntry:\n    pass\n\n"
                "parse_line = lambda s: s.strip()\n"
                "parse_log = lambda t: [parse_line(t)]\n"
            ),
        ),
    )
    assert not lam.ok
    assert "assignment/lambda" in lam.output
    assert "parse_line" in lam.output
    assert (tmp_path / "parser.py").read_text(encoding="utf-8") == original

    # Complete rewrite keeping all existing symbols -> allowed!
    good = strat.apply(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="parser.py",
            content=original.replace("return s", "return s.strip()"),
        ),
    )
    assert good.ok
    assert "return s.strip()" in (tmp_path / "parser.py").read_text(encoding="utf-8")

    # Intentional refactor/removal with allow_symbol_removal=True -> allowed!
    refactor_strat = WholeFileStrategy(allow_symbol_removal=True)
    removed = refactor_strat.apply(
        ws,
        EditFileWholeFile(
            action="edit_file",
            path="parser.py",
            content="def parse_line(s: str) -> str:\n    return s.strip()\n",
        ),
    )
    assert removed.ok


def test_search_replace_whitespace_tolerant_matching_and_indent_preservation(
    tmp_path: Path,
) -> None:
    original = (
        "def parse_line(parts):\n"
        "    if parts:\n"
        "        status=int(parts[3]),\n"
        "        latency_ms=int(parts[4]),\n"
        "        return status, latency_ms\n"
    )
    ws = _make_repo(tmp_path, {"parser.py": original})
    strat = get_edit_strategy("search_replace")

    # Spacing drift (`latency_ms = int(...)` vs `latency_ms=int(...)`) matches uniquely
    # and preserves leading 8-space indent + trailing comma.
    res = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="parser.py",
            old_string="latency_ms = int(parts[4])",
            new_string="latency_ms=int(parts[4].removesuffix('ms'))",
        ),
        edit_strategy=strat,
    )
    assert res.ok
    assert "whitespace-tolerant" in res.output
    updated = (tmp_path / "parser.py").read_text(encoding="utf-8")
    assert "        latency_ms=int(parts[4].removesuffix('ms')),\n" in updated

    # Multi-line indentation drift (2-space vs 4-space) preserves the file's 4-space indent.
    ws2 = _make_repo(
        tmp_path / "ind",
        {"mod.py": "def f(x):\n    if x:\n        return x - 1\n"},
    )
    res2 = dispatch_action(
        ws2,
        EditFileSearchReplace(
            action="edit_file",
            path="mod.py",
            old_string="  if x:\n      return x-1",
            new_string="  if x:\n      return x + 1",
        ),
        edit_strategy=strat,
    )
    assert res2.ok
    assert (tmp_path / "ind/mod.py").read_text(encoding="utf-8") == (
        "def f(x):\n    if x:\n        return x + 1\n"
    )


def test_search_replace_ws_word_boundary_ambiguity_and_closest_line_hints(
    tmp_path: Path,
) -> None:
    ws = _make_repo(
        tmp_path,
        {
            "mod.py": (
                "def foo():\n    returna = 1\n    x=1\n    x=1\n    latency_ms=int(parts[4]),\n"
            )
        },
    )
    strat = get_edit_strategy("search_replace")

    # Word boundary safety: `return a` must NEVER match `returna`.
    no_merge = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="mod.py", old_string="return a", new_string="return b"
        ),
        edit_strategy=strat,
    )
    assert not no_merge.ok

    # Ambiguous whitespace-tolerant match (>1 hits) must be rejected cleanly.
    ambig = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file", path="mod.py", old_string="x = 1", new_string="x = 2"
        ),
        edit_strategy=strat,
    )
    assert not ambig.ok
    assert "matched 2 times" in ambig.output

    # Genuine miss returns closest lines in the file so the model can self-correct.
    miss = dispatch_action(
        ws,
        EditFileSearchReplace(
            action="edit_file",
            path="mod.py",
            old_string="latency_ms = float(parts[4])",
            new_string="latency_ms = int(parts[4])",
        ),
        edit_strategy=strat,
    )
    assert not miss.ok
    assert "Closest lines in file:" in miss.output
    assert "latency_ms=int(parts[4])," in miss.output
    assert ws.is_clean()


def test_validate_python_syntax_generic_json_encoding_hints() -> None:
    from codeit.tools.edits.validate import validate_python_syntax

    # 1. Double-escaped `\n` literal text triggers the literal whitespace hint.
    escaped_err = validate_python_syntax(
        "mod.py",
        "def f(x):\n    if x:\\n        return 1\n",
    )
    assert escaped_err is not None
    assert "literal '\\n'/'\\t'" in escaped_err

    # 2. Unquoted leading prose that parses cleanly once wrapped triggers the docstring hint.
    prose_err = validate_python_syntax(
        "mod.py",
        (
            "Helper utilities for data normalization.\n\n"
            "def norm(x: str) -> str:\n    return x.strip()\n"
        ),
    )
    assert prose_err is not None
    assert "module docstring" in prose_err

    # 3. Genuine line-1 Python syntax errors must NOT trigger the docstring hint.
    code_err = validate_python_syntax("mod.py", "import os sys\nx = 1\n")
    assert code_err is not None
    assert "module docstring" not in code_err
    assert "literal '\\n'/'\\t'" not in code_err
