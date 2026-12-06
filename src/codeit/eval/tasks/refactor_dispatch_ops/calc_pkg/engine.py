from calc_pkg import ops


def evaluate(op: str, a: int, b: int) -> int:
    """Evaluate a binary integer operation by name."""
    if op == "add":
        return ops.add(a, b)
    elif op == "sub":
        return ops.sub(a, b)
    elif op == "mul":
        return ops.mul(a, b)
    raise ValueError(f"unknown op: {op}")
