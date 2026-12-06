def parse_flags(argv):
    """Parse '--key=value' items from argv into a dict[str, str]."""
    out = {}
    for item in argv:
        if item.startswith("--") and "=" in item:
            key, val = item[2:].split("=", 1)
            out[key] = val
    return out


def get_flag(flags, name, default=None):
    """Look up a flag value, returning default if absent."""
    return flags.get(name, default)
