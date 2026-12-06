def load_cfg(raw: dict[str, str]) -> dict[str, str]:
    """Normalize config keys to lowercase."""
    return {k.lower(): v.strip() for k, v in raw.items()}
