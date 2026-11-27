"""Action schema the model must emit — one tagged object per turn.

Discriminated on `action` so constrained decoders get a clear branch after the tag,
rather than an untagged anyOf that stays ambiguous until late in the token stream.
No execute() methods here: Phase 1 only validates what the model *says*.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter


class ReadFile(BaseModel):
    # No default on `action`: defaults drop the field from JSON Schema `required`,
    # and constrained decoders then allow omitting the discriminator tag.
    action: Literal["read_file"]
    # Short rationale inside the JSON so constrained decoding still applies to the
    # whole object — free-form CoT *before* the JSON would fight the grammar.
    thought: str | None = None
    path: str
    start_line: int | None = None
    end_line: int | None = None


class Search(BaseModel):
    action: Literal["search"]
    thought: str | None = None
    query: str
    path: str | None = None


class EditFile(BaseModel):
    # search_replace shape only; udiff / whole_file are Phase 2 strategy plugs and a
    # Phase 5 ablation axis — don't bake them into the schema yet.
    action: Literal["edit_file"]
    thought: str | None = None
    path: str
    old_string: str
    new_string: str


class RunCommand(BaseModel):
    action: Literal["run_command"]
    thought: str | None = None
    # argv list, never a shell string — matches the Phase 2 threat model early so the
    # model practices the right shape before tools exist.
    argv: list[str]


class Done(BaseModel):
    action: Literal["done"]
    thought: str | None = None
    summary: str | None = None


Action = Annotated[
    ReadFile | Search | EditFile | RunCommand | Done,
    Field(discriminator="action"),
]

_action_adapter: TypeAdapter[Action] = TypeAdapter(Action)


def parse_action_strict(data: str | dict[str, Any]) -> Action:
    """Validate a JSON string or dict as exactly one Action. Raises ValidationError."""
    if isinstance(data, str):
        return _action_adapter.validate_json(data)
    return _action_adapter.validate_python(data)


def action_json_schema() -> dict[str, Any]:
    """JSON Schema for constrained decoding. Same shape both backends receive."""
    return _action_adapter.json_schema()
