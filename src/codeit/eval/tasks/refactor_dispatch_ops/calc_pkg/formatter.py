from calc_pkg.engine import evaluate


def format_result(op: str, a: int, b: int) -> str:
    return f"{op}({a}, {b}) = {evaluate(op, a, b)}"
