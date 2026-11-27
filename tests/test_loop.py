from pathlib import Path

import pytest

from codeit.cli import main
from codeit.harness.loop import run_stub_loop
from codeit.harness.trace import End, Header, Step, read_trace


def test_stub_loop_writes_well_formed_trace(tmp_path):
    path = run_stub_loop("add type hints", tmp_path)

    records = read_trace(path)
    assert isinstance(records[0], Header)
    assert records[0].config["instruction"] == "add type hints"
    steps = [r for r in records if isinstance(r, Step)]
    assert [s.step for s in steps] == [0, 1, 2]
    assert all(s.tool_result is not None and s.tool_result.ok for s in steps)
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"


def test_stub_loop_failure_leaves_error_trace(tmp_path):
    with pytest.raises(RuntimeError):
        run_stub_loop("x", tmp_path, fail_at=1)

    (path,) = tmp_path.glob("*.jsonl")
    records = read_trace(path)
    # Step 0 completed before the failure; the failing step was never logged.
    assert [type(r) for r in records] == [Header, Step, End]
    assert records[-1].status == "error"
    assert "injected failure at step 1" in records[-1].error


def test_cli_edit_runs_stub_loop_and_prints_trace_path(tmp_path, capsys):
    assert main(["edit", "do a thing", "--backend", "stub", "--trace-dir", str(tmp_path)]) == 0

    printed = Path(capsys.readouterr().out.strip())
    assert printed.parent == tmp_path
    assert isinstance(read_trace(printed)[0], Header)
