"""Phase 4 failure taxonomy classification and trace-backed report tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from codeit.eval import EvalResult, classify_trace, format_report
from codeit.harness.trace import End, Header, Step, ToolResult, Trace


def _hdr() -> Header:
    return Header(
        run_id="test-run",
        start_time=datetime.now(UTC),
        codeit_version="0.1.0",
        config={},
    )


def _end(
    status: str = "budget_exhausted",
    error: str | None = None,
    failure_category: str | None = None,
) -> End:
    return End(
        end_time=datetime.now(UTC),
        status=status,  # type: ignore[arg-type]
        error=error,
        failure_category=failure_category,
    )


def _step(
    idx: int,
    action: dict | None,
    *,
    ok: bool = True,
    output: str = "ok",
    parse_path: str = "constrained",
    verify_ok: bool | None = None,
    verify_output: str = "",
) -> Step:
    return Step(
        step=idx,
        parsed_action=action,
        tool_result=ToolResult(ok=ok, output=output) if action is not None or not ok else None,
        wall_time_s=0.1,
        parse_path=parse_path,  # type: ignore[arg-type]
        verify_result=(
            ToolResult(ok=verify_ok, output=verify_output) if verify_ok is not None else None
        ),
    )


def test_classify_trace_returns_none_when_passed() -> None:
    records = [_hdr(), _step(0, {"action": "done"}), _end("ok")]
    assert classify_trace(records, passed=True) is None
    assert classify_trace(records) is None


def test_classify_trace_all_categories() -> None:
    # 1. context_exhausted
    c = classify_trace([_hdr(), _end("context_exhausted", "ctx overflow")], passed=False)
    assert c is not None and c.category == "context_exhausted"

    # 2. loop (live loop_detected)
    c = classify_trace(
        [_hdr(), _end("loop_detected", "oscillation", failure_category="loop")],
        passed=False,
    )
    assert c is not None and c.category == "loop"

    # 2b. loop (retroactive detection on historical budget_exhausted trace)
    hist_records = [
        _hdr(),
        _step(
            0,
            {"action": "edit_file", "path": "kv.py", "old_string": "a", "new_string": "b"},
            ok=False,
            output="old_string not found in kv.py",
        ),
        _step(1, {"action": "read_file", "path": "kv.py"}, ok=True, output="1: x"),
        _step(
            2,
            {"action": "edit_file", "path": "kv.py", "old_string": "a", "new_string": "b"},
            ok=False,
            output="old_string not found in kv.py",
        ),
        _step(3, {"action": "read_file", "path": "kv.py"}, ok=True, output="1: x"),
        _end("budget_exhausted", "reached max_steps=8"),
    ]
    c = classify_trace(hist_records, passed=False)
    assert c is not None and c.category == "loop"

    # 3. runtime_error
    c = classify_trace([_hdr(), _end("error", "HTTP 500")], passed=False)
    assert c is not None and c.category == "runtime_error"

    # 4. gave_up_early
    c = classify_trace(
        [
            _hdr(),
            _step(0, {"action": "read_file", "path": "stats.py"}),
            _step(1, {"action": "done", "summary": "done"}),
            _end("ok"),
        ],
        passed=False,
    )
    assert c is not None and c.category == "gave_up_early"

    # 5. bad_edit_format
    c = classify_trace(
        [
            _hdr(),
            _step(
                0,
                {"action": "edit_file", "path": "kv.py", "old_string": "x", "new_string": "y"},
                ok=False,
                output="old_string not found in kv.py",
            ),
            _end("budget_exhausted", "reached max_steps=1"),
        ],
        passed=False,
    )
    assert c is not None and c.category == "bad_edit_format"

    # 6. wrong_file
    c = classify_trace(
        [
            _hdr(),
            _step(
                0,
                {"action": "read_file", "path": "nope.py"},
                ok=False,
                output="file not found: nope.py",
            ),
            _end("budget_exhausted", "reached max_steps=1"),
        ],
        passed=False,
    )
    assert c is not None and c.category == "wrong_file"

    # 7. hallucinated_api
    c = classify_trace(
        [
            _hdr(),
            _step(
                0,
                {"action": "edit_file", "path": "kv.py", "old_string": "a", "new_string": "b"},
                ok=True,
                output="applied search_replace edit to kv.py",
                verify_ok=False,
                verify_output="AttributeError: 'str' object has no attribute 'split_kv'",
            ),
            _end("budget_exhausted", "reached max_edit_retries=1"),
        ],
        passed=False,
    )
    assert c is not None and c.category == "hallucinated_api"

    # 8. wrong_logic
    c = classify_trace(
        [
            _hdr(),
            _step(
                0,
                {
                    "action": "edit_file",
                    "path": "calc.py",
                    "old_string": "a - b",
                    "new_string": "a * b",
                },
                ok=True,
                output="applied search_replace edit to calc.py",
                verify_ok=False,
                verify_output="AssertionError: assert 6 == 5",
            ),
            _end("budget_exhausted", "reached max_edit_retries=1"),
        ],
        passed=False,
    )
    assert c is not None and c.category == "wrong_logic"


def test_format_report_includes_failure_taxonomy_table(tmp_path: Path) -> None:
    with Trace(tmp_path) as t_pass:
        t_pass.log_step(
            parsed_action={"action": "done"},
            tool_result=ToolResult(ok=True, output="done"),
            wall_time_s=0.1,
            parse_path="constrained",
        )
        t_pass.finish("ok")

    with Trace(tmp_path) as t_fail:
        t_fail.log_step(
            parsed_action={"action": "done"},
            tool_result=ToolResult(ok=True, output="gave up"),
            wall_time_s=0.1,
            parse_path="constrained",
        )
        t_fail.finish("ok")

    report = format_report(
        [
            EvalResult(
                task_id="task_ok",
                passed=True,
                trace_path=t_pass.path,
                verify_exit_code=0,
                verify_output="",
            ),
            EvalResult(
                task_id="task_fail",
                passed=False,
                trace_path=t_fail.path,
                verify_exit_code=1,
                verify_output="AssertionError",
            ),
        ]
    )
    assert "| failure |" in report
    assert "### Failure Taxonomy" in report
    assert "| gave_up_early | 1 | 100.0% |" in report
