from typing import get_type_hints

import vec


def test_type_hints_present() -> None:
    assert get_type_hints(vec.dot) == {
        "a": list[float],
        "b": list[float],
        "return": float,
    }
    assert get_type_hints(vec.scale) == {
        "v": list[float],
        "factor": float,
        "return": list[float],
    }
    assert get_type_hints(vec.norm) == {
        "v": list[float],
        "return": float,
    }


def test_vector_behavior() -> None:
    assert vec.dot([1.0, 2.0], [3.0, 4.0]) == 11.0
    assert vec.scale([1.0, -2.0], 2.5) == [2.5, -5.0]
    assert vec.norm([3.0, 4.0]) == 5.0
