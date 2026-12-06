from pkg.loader import build_env
from pkg.runner import run_with


def main_summary(raw: dict[str, str]) -> tuple[str, dict[str, str]]:
    return run_with(raw), build_env(raw)
