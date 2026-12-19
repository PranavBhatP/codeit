from __future__ import annotations

import pytest
from pydantic import ValidationError

from codeit.harness.budget import BudgetConfig, BudgetTracker, derive_max_total_tokens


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


def test_derived_max_total_tokens_and_explicit_override() -> None:
    assert derive_max_total_tokens(8, 3_500) == 21_000
    assert derive_max_total_tokens(12, 3_072) == 27_648
    assert derive_max_total_tokens(8, 15_360) == 92_160

    # Default config derives from max_steps and max_context_tokens.
    cfg = BudgetConfig()
    assert cfg.max_total_tokens is None
    assert cfg.effective_max_total_tokens == 21_000

    # Scaling steps or context via model_copy updates the derived ceiling automatically.
    bumped_steps = cfg.model_copy(update={"max_steps": 12, "max_context_tokens": 3_072})
    assert bumped_steps.effective_max_total_tokens == 27_648

    # Explicit override wins unconditionally, even after model_copy updates.
    pinned = BudgetConfig(max_steps=12, max_total_tokens=10_000)
    assert pinned.effective_max_total_tokens == 10_000
    assert (
        pinned.model_copy(update={"max_context_tokens": 15_360}).effective_max_total_tokens
        == 10_000
    )

    # Non-positive explicit values are still rejected.
    with pytest.raises(ValidationError):
        BudgetConfig(max_total_tokens=0)
