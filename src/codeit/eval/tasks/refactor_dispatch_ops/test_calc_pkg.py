import pytest
from calc_pkg import engine, ops
from calc_pkg.formatter import format_result


def test_ops_dispatch_dict_and_mod() -> None:
    assert hasattr(ops, "mod")
    assert ops.mod(10, 3) == 1
    assert hasattr(engine, "OPS")
    assert isinstance(engine.OPS, dict)
    assert set(engine.OPS.keys()) >= {"add", "sub", "mul", "mod"}


def test_evaluate_and_format() -> None:
    assert engine.evaluate("add", 2, 3) == 5
    assert engine.evaluate("sub", 5, 2) == 3
    assert engine.evaluate("mul", 4, 3) == 12
    assert engine.evaluate("mod", 10, 4) == 2
    assert format_result("mod", 7, 3) == "mod(7, 3) = 1"
    with pytest.raises(ValueError):
        engine.evaluate("div", 4, 2)
