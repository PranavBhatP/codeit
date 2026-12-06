def total_cost(items: list) -> float:
    """Compute the sum of price * qty across all items."""
    return sum(item["price"] * item["qty"] for item in items)
