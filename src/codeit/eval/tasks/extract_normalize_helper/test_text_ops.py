import ast
from pathlib import Path

import text_ops


def _calls_in_func(source: str, func_name: str) -> set[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return {
                call.func.id
                for call in ast.walk(node)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            }
    return set()


def test_normalize_helper_exists_and_is_used() -> None:
    assert hasattr(text_ops, "normalize_text")
    assert text_ops.normalize_text("  Hello   WORLD \t ") == "hello world"

    source = Path(text_ops.__file__).read_text(encoding="utf-8")
    for fn in ("word_count", "slugify", "same_phrase"):
        assert "normalize_text" in _calls_in_func(source, fn), f"{fn} should call normalize_text"


def test_text_ops_behavior() -> None:
    assert text_ops.word_count("  One   two  THREE ") == 3
    assert text_ops.word_count("   ") == 0
    assert text_ops.slugify("  Hello   World ") == "hello-world"
    assert text_ops.same_phrase("Foo  Bar", "  foo bar ")
    assert not text_ops.same_phrase("foo", "bar")
