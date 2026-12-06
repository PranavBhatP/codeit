SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP"}


def create_order(item: str, amount: float, currency: str) -> dict[str, object]:
    if amount <= 0:
        raise ValueError("amount must be positive")
    if currency not in SUPPORTED_CURRENCIES:
        raise ValueError(f"unsupported currency: {currency}")
    return {"type": "order", "item": item, "amount": amount, "currency": currency}
