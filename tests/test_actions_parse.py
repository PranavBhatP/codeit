from codeit.actions.parse import parse_action


def test_strict_constrained_path():
    text = '{"action":"done","summary":"ok"}'
    action, path = parse_action(text, schema_constrained=True)
    assert action is not None and action.action == "done"
    assert path == "constrained"


def test_strict_unconstrained_path():
    text = '{"action":"done","summary":"ok"}'
    action, path = parse_action(text, schema_constrained=False)
    assert action is not None
    assert path == "unconstrained"


def test_fallback_strips_markdown_fence():
    text = 'Sure.\n```json\n{"action":"search","query":"foo"}\n```\n'
    action, path = parse_action(text, schema_constrained=True)
    assert action is not None and action.action == "search"
    assert path == "fallback"


def test_fallback_strips_prose():
    text = 'Here you go: {"action":"read_file","path":"a.py"} hope that helps'
    action, path = parse_action(text, schema_constrained=True)
    assert action is not None and action.action == "read_file"
    assert path == "fallback"


def test_failed_on_empty_and_garbage():
    assert parse_action("", schema_constrained=True) == (None, "failed")
    assert parse_action("not json at all", schema_constrained=True) == (None, "failed")
    assert parse_action('{"action":"read_file"}', schema_constrained=True) == (None, "failed")
