def find_matches(lines: list[str], needle: str) -> list[int]:
    """Return 1-indexed line numbers containing needle."""
    return [i for i, line in enumerate(lines, start=1) if needle in line]
