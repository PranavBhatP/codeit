from cart import Cart


def test_default_carts_are_independent() -> None:
    a = Cart()
    b = Cart()
    a.add("apple")
    assert a.items == ["apple"]
    assert b.items == []
    assert b.count() == 0


def test_initial_items_preserved() -> None:
    c = Cart(["bread"])
    c.add("milk")
    assert c.items == ["bread", "milk"]
