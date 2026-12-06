from search_idx import find_matches


def render_summary(lines: list[str], needle: str) -> str:
    hits = find_matches(lines, needle)
    return f"{len(hits)} match(es) at lines {hits}"
