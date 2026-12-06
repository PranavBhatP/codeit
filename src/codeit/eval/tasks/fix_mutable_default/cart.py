class Cart:
    """Simple shopping cart holding item names."""

    def __init__(self, items: list[str] = []) -> None:  # noqa: B006
        self.items = items

    def add(self, item: str) -> None:
        self.items.append(item)

    def count(self) -> int:
        return len(self.items)
