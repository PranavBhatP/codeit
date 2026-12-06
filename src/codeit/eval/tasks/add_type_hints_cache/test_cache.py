from typing import get_type_hints

from cache import BoundedCache


def test_cache_type_hints() -> None:
    assert get_type_hints(BoundedCache.__init__) == {"capacity": int, "return": type(None)}
    assert get_type_hints(BoundedCache.get) == {"key": str, "return": int | None}
    assert get_type_hints(BoundedCache.put) == {"key": str, "value": int, "return": type(None)}
    assert get_type_hints(BoundedCache.__len__) == {"return": int}


def test_cache_behavior() -> None:
    c = BoundedCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None
    assert len(c) == 2
