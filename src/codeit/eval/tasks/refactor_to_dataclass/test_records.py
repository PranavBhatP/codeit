from dataclasses import is_dataclass

import records
from summary import total_cost


def test_item_is_dataclass() -> None:
    assert hasattr(records, "Item")
    assert is_dataclass(records.Item)
    item = records.make_item("pen", 1.5, 4)
    assert isinstance(item, records.Item)
    assert item.name == "pen"
    assert item.price == 1.5
    assert item.qty == 4


def test_total_cost_uses_dataclass_items() -> None:
    items = [records.make_item("pen", 1.5, 4), records.make_item("pad", 3.0, 2)]
    assert total_cost(items) == 12.0
