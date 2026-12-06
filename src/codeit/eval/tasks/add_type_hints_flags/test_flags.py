from typing import get_type_hints

import flags


def test_flags_type_hints() -> None:
    assert get_type_hints(flags.parse_flags) == {
        "argv": list[str],
        "return": dict[str, str],
    }
    assert get_type_hints(flags.get_flag) == {
        "flags": dict[str, str],
        "name": str,
        "default": str | None,
        "return": str | None,
    }


def test_flags_behavior() -> None:
    parsed = flags.parse_flags(["--host=localhost", "ignored", "--port=8080"])
    assert parsed == {"host": "localhost", "port": "8080"}
    assert flags.get_flag(parsed, "host") == "localhost"
    assert flags.get_flag(parsed, "missing", "fallback") == "fallback"
