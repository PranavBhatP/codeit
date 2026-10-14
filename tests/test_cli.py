import pytest

from codeit import __version__
from codeit.cli import main


def test_version_flag_prints_version_and_exits_zero(capsys):
    # argparse's version action prints and raises SystemExit(0) itself.
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"codeit {__version__}"


def test_no_args_returns_zero():
    assert main([]) == 0
