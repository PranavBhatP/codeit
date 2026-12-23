"""Action schema the model must emit — one tagged object per turn.

Discriminated on `action` so constrained decoders get a clear branch after the tag,
rather than an untagged anyOf that stays ambiguous until late in the token stream.
The `edit_file` variant is parameterized by edit strategy so constrained decoding
only exposes fields for the active strategy (Phase 5 ablation axis).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

EditStrategyName = Literal["search_replace", "udiff", "whole_file"]
DEFAULT_EDIT_STRATEGY: EditStrategyName = "search_replace"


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


class EditFileSearchReplace(BaseModel):
    action: Literal["edit_file"]
    thought: str | None = None
    path: str
    old_string: str
    new_string: str


class EditFileUdiff(BaseModel):
    action: Literal["edit_file"]
    thought: str | None = None
    # Unified diff (git diff format) applied via `git apply`.
    diff: str


class EditFileWholeFile(BaseModel):
    action: Literal["edit_file"]
    thought: str | None = None
    path: str
    content: str


# Keep EditFile as an alias for the default strategy (Phase 1 compatibility).
EditFile = EditFileSearchReplace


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


SearchReplaceAction = Annotated[
    ReadFile | Search | EditFileSearchReplace | RunCommand | Done,
    Field(discriminator="action"),
]
UdiffAction = Annotated[
    ReadFile | Search | EditFileUdiff | RunCommand | Done,
    Field(discriminator="action"),
]
WholeFileAction = Annotated[
    ReadFile | Search | EditFileWholeFile | RunCommand | Done,
    Field(discriminator="action"),
]
ReadOnlyAction = Annotated[
    ReadFile | Search | Done,
    Field(discriminator="action"),
]

Action = (
    ReadFile
    | Search
    | EditFileSearchReplace
    | EditFileUdiff
    | EditFileWholeFile
    | RunCommand
    | Done
)

_ADAPTERS: dict[EditStrategyName, TypeAdapter[Any]] = {
    "search_replace": TypeAdapter(SearchReplaceAction),
    "udiff": TypeAdapter(UdiffAction),
    "whole_file": TypeAdapter(WholeFileAction),
}
_READ_ONLY_ADAPTER: TypeAdapter[Any] = TypeAdapter(ReadOnlyAction)


def _get_adapter(
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    *,
    read_only: bool = False,
) -> TypeAdapter[Any]:
    if read_only:
        return _READ_ONLY_ADAPTER
    try:
        return _ADAPTERS[edit_strategy]
    except KeyError as exc:
        raise ValueError(f"unknown edit strategy: {edit_strategy!r}") from exc


def parse_action_strict(
    data: str | dict[str, Any],
    *,
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    read_only: bool = False,
) -> Action:
    """Validate a JSON string or dict as exactly one Action. Raises ValidationError."""
    adapter = _get_adapter(edit_strategy, read_only=read_only)
    if isinstance(data, str):
        return adapter.validate_json(data)
    return adapter.validate_python(data)


def action_json_schema(
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    *,
    read_only: bool = False,
) -> dict[str, Any]:
    """JSON Schema for constrained decoding. Same shape both backends receive."""
    return _get_adapter(edit_strategy, read_only=read_only).json_schema()
