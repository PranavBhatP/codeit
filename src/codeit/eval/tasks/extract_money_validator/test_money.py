import ast
from pathlib import Path

import orders
import pytest
import refunds
import validation


def test_validate_money_exists_and_validates() -> None:
    assert hasattr(validation, "validate_money")
    validation.validate_money(10.0, "USD")
    with pytest.raises(ValueError):
        validation.validate_money(0.0, "USD")
    with pytest.raises(ValueError):
        validation.validate_money(10.0, "JPY")


def test_both_modules_call_validate_money() -> None:
    for mod in (orders, refunds):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        called = {
            (n.func.id if isinstance(n.func, ast.Name) else n.func.attr)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
        }
        assert "validate_money" in called, f"{mod.__name__} must call validate_money"


def test_orders_and_refunds_behavior() -> None:
    assert orders.create_order("book", 12.5, "EUR")["amount"] == 12.5
    assert refunds.create_refund("ord-1", 5.0, "GBP")["order_id"] == "ord-1"
    with pytest.raises(ValueError):
        orders.create_order("book", -1.0, "USD")
    with pytest.raises(ValueError):
        refunds.create_refund("ord-1", 5.0, "BTC")
