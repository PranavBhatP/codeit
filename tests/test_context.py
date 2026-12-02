from __future__ import annotations

from codeit.harness.context import ContextManager, truncate_head_tail


def test_truncate_head_tail_preserves_head_and_tail() -> None:
    text = "HEADER_START\n" + ("middle line\n" * 500) + "AssertionError: expected 1 == 2\n"
    out = truncate_head_tail(text, max_chars=200)
    assert len(out) <= 220
    assert "HEADER_START" in out
    assert "AssertionError: expected 1 == 2" in out
    assert "omitted" in out


def test_context_manager_evicts_oldest_turns_into_summary() -> None:
    ctx = ContextManager(
        system_prompt="sys",
        instruction="fix bug",
        max_context_tokens=120,
    )
    ctx.add_turn(
        step=0,
        assistant_content='{"action":"read_file","path":"a.py"}',
        observation_content="x" * 200,
        summary="step 0: read_file(a.py) -> ok",
    )
    ctx.add_turn(
        step=1,
        assistant_content='{"action":"read_file","path":"b.py"}',
        observation_content="y" * 200,
        summary="step 1: read_file(b.py) -> ok",
    )
    messages, est, evicted, exhausted = ctx.build_messages()
    assert evicted == 1
    assert not exhausted
    assert est <= 120
    # Step 0 was folded into the running summary; step 1 stays intact.
    assert any("step 0: read_file(a.py) -> ok" in m["content"] for m in messages)
    assert any("y" * 20 in m["content"] for m in messages)


def test_context_manager_reports_context_exhausted_when_cannot_fit() -> None:
    ctx = ContextManager(
        system_prompt="s" * 500,
        instruction="i" * 500,
        max_context_tokens=50,
    )
    _, est, _, exhausted = ctx.build_messages()
    assert exhausted is True
    assert est > 50


def test_context_manager_calibrates_chars_per_token() -> None:
    ctx = ContextManager("sys", "hello world", max_context_tokens=1000)
    ctx.build_messages()
    before = ctx.chars_per_token
    # Simulate server reporting many tokens for few chars (lower chars_per_token).
    ctx.calibrate(actual_prompt_tokens=10)
    assert ctx.chars_per_token != before
    assert 2.0 <= ctx.chars_per_token <= 6.0
