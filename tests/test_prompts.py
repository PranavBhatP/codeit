from codeit.prompts import load_prompt


def test_load_system_v1():
    text = load_prompt("system_v1")
    assert "read_file" in text
    assert "run_command" in text
    assert "done" in text


def test_missing_prompt_raises():
    try:
        load_prompt("does_not_exist_v9")
    except FileNotFoundError:
        return
    # importlib.resources may raise a different error depending on version
    except (OSError, Exception):
        return
    raise AssertionError("expected missing prompt to raise")
