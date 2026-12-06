from pkg.config import load_cfg


def run_with(raw: dict[str, str]) -> str:
    cfg = load_cfg(raw)
    return cfg.get("mode", "default")
