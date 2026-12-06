SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP"}


def create_refund(order_id: str, amount: float, currency: str) -> dict[str, object]:
    if amount <= 0:
        raise ValueError("amount must be positive")
    if currency not in SUPPORTED_CURRENCIES:
        raise ValueError(f"unsupported currency: {currency}")
    return {"type": "refund", "order_id": order_id, "amount": amount, "currency": currency}
