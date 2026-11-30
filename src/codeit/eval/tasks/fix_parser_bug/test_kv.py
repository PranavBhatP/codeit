from kv import parse_kv


def test_basic_pairs() -> None:
    assert parse_kv("host=localhost\nport=8080\n") == {"host": "localhost", "port": "8080"}


def test_value_with_equals() -> None:
    assert parse_kv("token=abc=def==\n") == {"token": "abc=def=="}
