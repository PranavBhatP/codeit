def parse_kv(text: str) -> dict[str, str]:
    """Parse newline-separated key=value pairs, ignoring blank lines."""
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        key, value = line.split("=")
        result[key.strip()] = value.strip()
    return result
