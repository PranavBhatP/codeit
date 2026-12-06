import inspect
from dataclasses import is_dataclass

import search_idx
from consumer import render_summary


def test_match_result_dataclass_and_docstring() -> None:
    assert hasattr(search_idx, "MatchResult")
    assert is_dataclass(search_idx.MatchResult)
    res = search_idx.find_matches(["alpha", "beta", "alpha two"], "alpha")
    assert isinstance(res, search_idx.MatchResult)
    assert res.count == 2
    assert res.lines == [1, 3]
    doc = inspect.getdoc(search_idx.find_matches) or ""
    assert "MatchResult" in doc


def test_consumer_renders_summary() -> None:
    out = render_summary(["one", "two", "one"], "one")
    assert out == "2 match(es) at lines [1, 3]"
