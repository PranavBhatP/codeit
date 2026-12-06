from pkg import config
from pkg.cli import main_summary


def test_renamed_function_and_no_old_name() -> None:
    assert hasattr(config, "load_config")
    assert not hasattr(config, "load_cfg")
    assert config.load_config({"Mode": " fast "}) == {"mode": "fast"}


def test_callers_work_after_rename() -> None:
    mode, env = main_summary({"Mode": " prod ", "Port": "8080"})
    assert mode == "prod"
    assert env == {"APP_MODE": "prod", "APP_PORT": "8080"}
