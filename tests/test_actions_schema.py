import pytest
from pydantic import ValidationError

from codeit.actions.schema import (
    Done,
    EditFile,
    ReadFile,
    RunCommand,
    Search,
    action_json_schema,
    parse_action_strict,
)


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "read_file", "path": "a.py", "start_line": 1, "end_line": 10},
        {"action": "search", "query": "def foo", "path": "src"},
        {
            "action": "edit_file",
            "path": "a.py",
            "old_string": "x",
            "new_string": "y",
        },
        {"action": "run_command", "argv": ["pytest", "-q"]},
        {"action": "done", "summary": "shipped"},
    ],
)
def test_each_action_round_trips(payload):
    action = parse_action_strict(payload)
    assert action.action == payload["action"]
    again = parse_action_strict(action.model_dump_json())
    assert again.action == payload["action"]


def test_discriminator_rejects_hybrid():
    with pytest.raises(ValidationError):
        parse_action_strict({"action": "read_file", "query": "nope"})


def test_run_command_requires_argv_list():
    with pytest.raises(ValidationError):
        parse_action_strict({"action": "run_command", "argv": "pytest -q"})


def test_json_schema_has_discriminator_and_defs():
    schema = action_json_schema()
    # Pydantic emits a tagged union; exact shape can use oneOf/anyOf + $defs.
    blob = str(schema)
    assert "read_file" in blob
    assert "run_command" in blob
    assert "$defs" in schema or "oneOf" in schema or "anyOf" in schema


def test_concrete_types():
    assert isinstance(parse_action_strict({"action": "read_file", "path": "x"}), ReadFile)
    assert isinstance(parse_action_strict({"action": "search", "query": "x"}), Search)
    assert isinstance(
        parse_action_strict(
            {"action": "edit_file", "path": "x", "old_string": "a", "new_string": "b"}
        ),
        EditFile,
    )
    assert isinstance(parse_action_strict({"action": "run_command", "argv": ["ls"]}), RunCommand)
    assert isinstance(parse_action_strict({"action": "done"}), Done)
