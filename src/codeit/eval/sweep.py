"""Phase 5 benchmark sweep runner (OFAT harness ablation + incremental model sweeps).

Why One-Factor-At-A-Time (OFAT) instead of full Cartesian product:
Varying edit_strategy (3) x retrieval (2) x retry_budget (3) x constrain (2) in a full
grid is 36 configs x 15 tasks = 540 runs (~3-7 hours per model on an RTX 3050 6GB).
OFAT holds the default baseline fixed and varies one axis at a time -> 7 unique configs
x 15 tasks = 105 runs, sharing the baseline row across all 4 ablation tables.

Why `--sweep-dir` + `--resume` instead of multi-server orchestration:
On 6GB VRAM only one local model server (vLLM or Ollama) fits at a time. Writing
sequential runs into one sweep directory with `--resume` lets you run vLLM 3B, swap to
Ollama 7B, and regenerate every comparison table purely from the `.jsonl` traces on disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from codeit.actions import DEFAULT_EDIT_STRATEGY, EditStrategyName
from codeit.eval.runner import EvalResult, discover_tasks, run_eval_task
from codeit.harness.budget import DEFAULT_MAX_EDIT_RETRIES, BudgetConfig
from codeit.harness.router import (
    DEFAULT_ROUTER_BACKEND,
    DEFAULT_RUN_MODE,
    RouterBackend,
    RunMode,
)
from codeit.harness.trace import EvalOutcome, Header, read_trace
from codeit.llm import Backend
from codeit.tools import DEFAULT_RETRIEVAL_MODE, RetrievalMode
from codeit.ui.events import EventSink, SweepProgress

SweepAxis = Literal[
    "baseline",
    "edit_strategy",
    "retrieval",
    "retry_budget",
    "constrain",
    "mode",
]
SweepMode = Literal["ablation", "models", "router"]

# Tuple uniquely identifying one completed (model, mode, harness config, task) run for --resume.
CompletedKey = tuple[str, str, str, str, str, int, bool, str]


class SweepPoint(BaseModel):
    label: str
    axis: SweepAxis
    mode: RunMode = DEFAULT_RUN_MODE
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND
    edit_strategy: EditStrategyName | None = DEFAULT_EDIT_STRATEGY
    retrieval: RetrievalMode | None = DEFAULT_RETRIEVAL_MODE
    max_edit_retries: int = DEFAULT_MAX_EDIT_RETRIES
    constrain: bool = True


def baseline_sweep_point() -> SweepPoint:
    return SweepPoint(
        label="baseline",
        axis="baseline",
        edit_strategy=DEFAULT_EDIT_STRATEGY,
        retrieval=DEFAULT_RETRIEVAL_MODE,
        max_edit_retries=DEFAULT_MAX_EDIT_RETRIES,
        constrain=True,
    )


def ablation_sweep_points() -> list[SweepPoint]:
    """Return the 7 unique OFAT harness ablation points around the default baseline."""
    return [
        baseline_sweep_point(),
        SweepPoint(label="edit:udiff", axis="edit_strategy", edit_strategy="udiff"),
        SweepPoint(label="edit:whole_file", axis="edit_strategy", edit_strategy="whole_file"),
        SweepPoint(label="retrieval:grep", axis="retrieval", retrieval="grep"),
        SweepPoint(label="retries:1", axis="retry_budget", max_edit_retries=1),
        SweepPoint(label="retries:6", axis="retry_budget", max_edit_retries=6),
        SweepPoint(label="constrain:off", axis="constrain", constrain=False),
    ]


def default_sweep_dir(trace_dir: Path, mode: SweepMode) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return trace_dir / f"sweep-{mode}-{stamp}"


def _make_key(
    *,
    backend: str,
    model: str,
    mode: str,
    edit_strategy: str,
    retrieval: str,
    max_edit_retries: int,
    constrain: bool,
    task_id: str,
) -> CompletedKey:
    return (backend, model, mode, edit_strategy, retrieval, max_edit_retries, constrain, task_id)


def completed_keys_in_dir(sweep_dir: Path) -> set[CompletedKey]:
    """Scan existing `.jsonl` traces in `sweep_dir` that already recorded an `EvalOutcome`."""
    done: set[CompletedKey] = set()
    if not sweep_dir.exists():
        return done
    for path in sorted(sweep_dir.glob("*.jsonl")):
        try:
            records = read_trace(path)
        except Exception:
            continue
        hdr = next((r for r in records if isinstance(r, Header)), None)
        outcome = next((r for r in reversed(records) if isinstance(r, EvalOutcome)), None)
        if hdr is None or outcome is None:
            continue
        cfg = hdr.config
        mode_val = str(cfg.get("mode", DEFAULT_RUN_MODE))
        # In routed mode, edit_strategy/retrieval vary per task via preset, so normalize
        # the resume key on mode="routed" with wildcard strategy/retrieval.
        strat_val = (
            "*" if mode_val == "routed" else str(cfg.get("edit_strategy", DEFAULT_EDIT_STRATEGY))
        )
        retr_val = (
            "*" if mode_val == "routed" else str(cfg.get("retrieval", DEFAULT_RETRIEVAL_MODE))
        )
        done.add(
            _make_key(
                backend=str(cfg.get("backend", "")),
                model=str(cfg.get("model", "")),
                mode=mode_val,
                edit_strategy=strat_val,
                retrieval=retr_val,
                max_edit_retries=int(cfg.get("max_edit_retries", DEFAULT_MAX_EDIT_RETRIES)),
                constrain=bool(cfg.get("constrain", True)),
                task_id=outcome.task_id,
            )
        )
    return done


def _run_points(
    *,
    points: list[SweepPoint],
    sweep_mode: SweepMode,
    backend: Backend,
    sweep_dir: Path,
    tasks_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    prompt_version: str | None = None,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    max_tokens: int | None = None,
    budget: BudgetConfig | None = None,
    resume: bool = False,
    sink: EventSink | None = None,
) -> list[EvalResult]:
    sweep_dir.mkdir(parents=True, exist_ok=True)
    tasks = discover_tasks(tasks_dir, task_ids=task_ids)
    base_budget = budget or BudgetConfig()
    done_keys = completed_keys_in_dir(sweep_dir) if resume else set()

    backend_name = str(getattr(backend, "name", type(backend).__name__))
    model_name = str(getattr(backend, "model", ""))
    results: list[EvalResult] = []
    total_runs = len(points) * len(tasks)
    completed_runs = 0
    passed_count = 0
    failed_count = 0

    for p_idx, point in enumerate(points, start=1):
        # Ensure `retries=6` isn't artificially starved by the default `max_steps=8`.
        effective_max_steps = max(base_budget.max_steps, point.max_edit_retries * 2)
        point_budget = base_budget.model_copy(
            update={
                "max_edit_retries": point.max_edit_retries,
                "max_steps": effective_max_steps,
            }
        )
        strat_key = (
            "*" if point.mode == "routed" else str(point.edit_strategy or DEFAULT_EDIT_STRATEGY)
        )
        retr_key = "*" if point.mode == "routed" else str(point.retrieval or DEFAULT_RETRIEVAL_MODE)
        for task in tasks:
            key = _make_key(
                backend=backend_name,
                model=model_name,
                mode=point.mode,
                edit_strategy=strat_key,
                retrieval=retr_key,
                max_edit_retries=point.max_edit_retries,
                constrain=point.constrain,
                task_id=task.id,
            )
            if key in done_keys:
                completed_runs += 1
                if sink is not None:
                    sink.emit(
                        SweepProgress(
                            completed=completed_runs,
                            total=total_runs,
                            point_index=p_idx,
                            total_points=len(points),
                            point_label=point.label,
                            task_id=task.id,
                            passed_so_far=passed_count,
                            failed_so_far=failed_count,
                        )
                    )
                continue
            if sink is not None:
                sink.emit(
                    SweepProgress(
                        completed=completed_runs,
                        total=total_runs,
                        point_index=p_idx,
                        total_points=len(points),
                        point_label=point.label,
                        task_id=task.id,
                        passed_so_far=passed_count,
                        failed_so_far=failed_count,
                    )
                )
            res = run_eval_task(
                task,
                backend=backend,
                trace_dir=sweep_dir,
                mode=point.mode,
                router_backend=point.router_backend,
                edit_strategy=point.edit_strategy,
                retrieval=point.retrieval,
                prompt_version=prompt_version,
                constrain=point.constrain,
                stream=stream,
                adaptive_max_tokens=adaptive_max_tokens,
                max_tokens=max_tokens,
                max_steps=point_budget.max_steps,
                budget=point_budget,
                config_extra={
                    "sweep_mode": sweep_mode,
                    "sweep_label": point.label,
                    "sweep_axis": point.axis,
                },
            )
            results.append(res)
            done_keys.add(key)
            completed_runs += 1
            if res.passed:
                passed_count += 1
            else:
                failed_count += 1
            if sink is not None:
                sink.emit(
                    SweepProgress(
                        completed=completed_runs,
                        total=total_runs,
                        point_index=p_idx,
                        total_points=len(points),
                        point_label=point.label,
                        task_id=task.id,
                        passed_so_far=passed_count,
                        failed_so_far=failed_count,
                        last_passed=res.passed,
                        last_task_id=task.id,
                    )
                )

    return results


def run_ablation_sweep(
    *,
    backend: Backend,
    sweep_dir: Path,
    tasks_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    prompt_version: str | None = None,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    max_tokens: int | None = None,
    budget: BudgetConfig | None = None,
    resume: bool = False,
    sink: EventSink | None = None,
) -> list[EvalResult]:
    """Run the 7-point OFAT harness ablation sweep for one backend/model."""
    return _run_points(
        points=ablation_sweep_points(),
        sweep_mode="ablation",
        backend=backend,
        sweep_dir=sweep_dir,
        tasks_dir=tasks_dir,
        task_ids=task_ids,
        prompt_version=prompt_version,
        stream=stream,
        adaptive_max_tokens=adaptive_max_tokens,
        max_tokens=max_tokens,
        budget=budget,
        resume=resume,
        sink=sink,
    )


def run_model_sweep(
    *,
    backend: Backend,
    sweep_dir: Path,
    tasks_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    mode: RunMode = DEFAULT_RUN_MODE,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    prompt_version: str | None = None,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    max_tokens: int | None = None,
    budget: BudgetConfig | None = None,
    resume: bool = False,
    sink: EventSink | None = None,
) -> list[EvalResult]:
    """Run the baseline (or routed) harness config for one backend/model into a shared sweep dir."""
    point = (
        SweepPoint(
            label="mode:routed",
            axis="mode",
            mode="routed",
            router_backend=router_backend,
            edit_strategy=None,
            retrieval=None,
        )
        if mode == "routed"
        else baseline_sweep_point()
    )
    return _run_points(
        points=[point],
        sweep_mode="models",
        backend=backend,
        sweep_dir=sweep_dir,
        tasks_dir=tasks_dir,
        task_ids=task_ids,
        prompt_version=prompt_version,
        stream=stream,
        adaptive_max_tokens=adaptive_max_tokens,
        max_tokens=max_tokens,
        budget=budget,
        resume=resume,
        sink=sink,
    )


def run_router_sweep(
    *,
    backend: Backend,
    sweep_dir: Path,
    tasks_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    prompt_version: str | None = None,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    max_tokens: int | None = None,
    budget: BudgetConfig | None = None,
    resume: bool = False,
    sink: EventSink | None = None,
) -> list[EvalResult]:
    """Compare `--mode direct` (baseline) vs. `--mode routed` on the same backend/model."""
    points = [
        baseline_sweep_point(),
        SweepPoint(
            label=f"mode:routed({router_backend})",
            axis="mode",
            mode="routed",
            router_backend=router_backend,
            edit_strategy=None,
            retrieval=None,
        ),
    ]
    return _run_points(
        points=points,
        sweep_mode="router",
        backend=backend,
        sweep_dir=sweep_dir,
        tasks_dir=tasks_dir,
        task_ids=task_ids,
        prompt_version=prompt_version,
        stream=stream,
        adaptive_max_tokens=adaptive_max_tokens,
        max_tokens=max_tokens,
        budget=budget,
        resume=resume,
        sink=sink,
    )
