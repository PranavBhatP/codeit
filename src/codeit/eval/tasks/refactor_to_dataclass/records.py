def make_item(name: str, price: float, qty: int) -> dict[str, object]:
    """Create an item record."""
    return {"name": name, "price": price, "qty": qty}
