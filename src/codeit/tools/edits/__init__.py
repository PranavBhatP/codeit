from __future__ import annotations

from codeit.actions.schema import DEFAULT_EDIT_STRATEGY, EditStrategyName
from codeit.tools.edits.base import EditStrategy
from codeit.tools.edits.search_replace import SearchReplaceStrategy
from codeit.tools.edits.udiff import UdiffStrategy
from codeit.tools.edits.whole_file import WholeFileStrategy

_STRATEGIES: dict[EditStrategyName, EditStrategy] = {
    "search_replace": SearchReplaceStrategy(),
    "udiff": UdiffStrategy(),
    "whole_file": WholeFileStrategy(),
}


def get_edit_strategy(name: EditStrategyName = DEFAULT_EDIT_STRATEGY) -> EditStrategy:
    try:
        return _STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"unknown edit strategy: {name!r}") from exc


__all__ = [
    "EditStrategy",
    "SearchReplaceStrategy",
    "UdiffStrategy",
    "WholeFileStrategy",
    "get_edit_strategy",
]
