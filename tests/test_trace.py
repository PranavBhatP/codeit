import pytest

from codeit.harness.trace import End, Header, Step, ToolResult, Trace, read_trace


def test_roundtrip_header_steps_end(tmp_path):
    with Trace(tmp_path, config={"model": "stub"}) as t:
        t.log_step(
            parsed_action={"action": "read_file", "path": "a.py"},
            tool_result=ToolResult(ok=True, output="hi"),
            wall_time_s=0.5,
        )
        t.log_step(wall_time_s=0.1)

    records = read_trace(t.path)
    assert isinstance(records[0], Header)
    assert records[0].run_id == t.run_id
    assert records[0].config == {"model": "stub"}
    assert [r.step for r in records if isinstance(r, Step)] == [0, 1]
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"


def test_exception_writes_error_end_and_propagates(tmp_path):
    with pytest.raises(ValueError):
        with Trace(tmp_path) as t:
            t.log_step(wall_time_s=0.1)
            raise ValueError("boom")

    end = read_trace(t.path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    assert end.error == "ValueError: boom"


def test_budget_exhausted_status(tmp_path):
    with Trace(tmp_path) as t:
        t.finish("budget_exhausted")
    assert read_trace(t.path)[-1].status == "budget_exhausted"


def test_truncated_last_line_is_tolerated(tmp_path):
    t = Trace(tmp_path)
    t.log_step(wall_time_s=0.1)
    # Simulate a hard kill mid-write: no end record, partial final line.
    t._file.write('{"type": "step", "step": 1, "wall_')
    t._file.flush()

    records = read_trace(t.path)
    assert [type(r) for r in records] == [Header, Step]


def test_corrupt_middle_line_raises(tmp_path):
    t = Trace(tmp_path)
    t.finish()
    lines = t.path.read_text().splitlines()
    t.path.write_text("\n".join([lines[0], "not json", lines[1]]) + "\n")
    with pytest.raises(Exception):  # noqa: B017 - ValidationError type is incidental here
        read_trace(t.path)


def test_run_ids_are_unique_and_files_not_overwritten(tmp_path):
    ids = {Trace(tmp_path).run_id for _ in range(20)}
    assert len(ids) == 20
    assert len(list(tmp_path.glob("*.jsonl"))) == 20
