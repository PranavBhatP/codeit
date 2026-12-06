from pkg.config import load_cfg


def build_env(raw: dict[str, str]) -> dict[str, str]:
    cfg = load_cfg(raw)
    return {f"APP_{k.upper()}": v for k, v in cfg.items()}
