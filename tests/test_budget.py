from __future__ import annotations

from codeit.harness.budget import BudgetConfig, BudgetTracker


def test_budget_tracks_steps_retries_tokens_and_wall_time() -> None:
    now = [0.0]
    tracker = BudgetTracker(
        BudgetConfig(
            max_steps=4,
            max_edit_retries=2,
            max_total_tokens=100,
            max_wall_time_s=10.0,
            max_context_tokens=500,
        ),
        clock=lambda: now[0],
    )
    assert tracker.exhausted_reason() is None

    tracker.record_step(30, 10)
    tracker.record_failed_verify()
    now[0] = 3.5
    assert tracker.exhausted_reason() is None

    line = tracker.status_line(context_tokens_est=120)
    assert "step 1/4" in line
    assert "retries 1/2" in line
    assert "ctx ~120/500" in line
    assert "total 40/100" in line

    # Exceed edit retries.
    tracker.record_failed_verify()
    reason = tracker.exhausted_reason()
    assert reason is not None and "max_edit_retries" in reason


def test_budget_exhaustion_reasons() -> None:
    t_steps = BudgetTracker(BudgetConfig(max_steps=1))
    t_steps.record_step(10, 5)
    assert "max_steps" in (t_steps.exhausted_reason() or "")

    t_tok = BudgetTracker(BudgetConfig(max_total_tokens=50))
    t_tok.record_step(40, 20)
    assert "max_total_tokens" in (t_tok.exhausted_reason() or "")

    now = [0.0]
    t_wall = BudgetTracker(BudgetConfig(max_wall_time_s=5.0), clock=lambda: now[0])
    now[0] = 6.0
    assert "max_wall_time_s" in (t_wall.exhausted_reason() or "")
