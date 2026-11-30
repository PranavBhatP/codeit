"""Pluggable edit strategy interface (Strategy pattern).

Each edit format is an independent variable in Phase 5's harness ablation
(search_replace vs udiff vs whole_file). Keeping them behind one Protocol lets
the loop and dispatcher stay agnostic to how edits are encoded and applied.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from codeit.actions.schema import EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.workspace import Workspace


class EditStrategy(Protocol):
    name: EditStrategyName
    action_model: type[BaseModel]
    prompt_spec: str

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult: ...
