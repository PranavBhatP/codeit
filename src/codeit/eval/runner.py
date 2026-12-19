"""Minimal benchmark runner for Phase 2–3 (scaled up in Phase 5).

Each fixture under `eval/tasks/<id>/` is stored as plain tracked files (avoiding
nested `.git` / submodule footguns in the outer repo). Before each run, the runner
copies the fixture into a disposable temp dir and initializes a fresh git repo so
every task starts from a clean commit and fixtures are never mutated in place.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from codeit.actions import EditStrategyName
from codeit.harness.budget import DEFAULT_MAX_STEPS, BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.harness.router import (
    DEFAULT_ROUTER_BACKEND,
    DEFAULT_RUN_MODE,
    RouterBackend,
    RunMode,
)
from codeit.harness.trace import EvalOutcome, append_eval_outcome
from codeit.llm import Backend
from codeit.tools import RetrievalMode
from codeit.ui.events import EventSink, SweepProgress

DEFAULT_TASKS_DIR = Path(__file__).parent / "tasks"


class EvalTask(BaseModel):
    id: str
    category: str = "bug_fix"
    instruction: str
    verify_argv: list[str]
    fixture_dir: Path


class EvalResult(BaseModel):
    task_id: str
    category: str = "bug_fix"
    passed: bool
    trace_path: Path
    verify_exit_code: int
    verify_output: str


def discover_tasks(
    tasks_dir: Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
) -> list[EvalTask]:
    root = tasks_dir or DEFAULT_TASKS_DIR
    wanted = set(task_ids) if task_ids is not None else None
    tasks: list[EvalTask] = []
    for task_json in sorted(root.glob("*/task.json")):
        data = json.loads(task_json.read_text(encoding="utf-8"))
        if wanted is not None and data["id"] not in wanted:
            continue
        tasks.append(
            EvalTask(
                id=data["id"],
                category=data.get("category", "bug_fix"),
                instruction=data["instruction"],
                verify_argv=data["verify_argv"],
                fixture_dir=task_json.parent,
            )
        )
    return tasks


def _init_temp_repo(fixture_dir: Path, dest: Path) -> None:
    """Copy fixture files (excluding task.json) into `dest` and make an initial commit."""
    for item in fixture_dir.iterdir():
        if item.name == "task.json" or item.name == "__pycache__":
            continue
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    subprocess.run(["git", "add", "-A"], cwd=dest, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=codeit-eval",
            "-c",
            "user.email=eval@codeit.local",
            "commit",
            "-q",
            "-m",
            "initial fixture",
        ],
        cwd=dest,
        check=True,
    )


def _run_verify(repo_dir: Path, verify_argv: list[str], timeout_s: float = 30.0) -> tuple[int, str]:
    # Run pytest through the active interpreter so verification always uses the project venv.
    argv = list(verify_argv)
    if argv and argv[0] == "pytest":
        argv = [sys.executable, "-m", "pytest", *argv[1:]]
    proc = subprocess.run(
        argv,
        cwd=repo_dir,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    out = proc.stdout + (f"\n{proc.stderr}" if proc.stderr else "")
    return proc.returncode, out.strip()


def run_eval_task(
    task: EvalTask,
    *,
    backend: Backend,
    trace_dir: Path,
    mode: RunMode = DEFAULT_RUN_MODE,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    edit_strategy: EditStrategyName | None = None,
    retrieval: RetrievalMode | None = None,
    prompt_version: str | None = None,
    constrain: bool = True,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    auto_context_limit: bool = False,
    max_tokens: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    budget: BudgetConfig | None = None,
    enable_verify_loop: bool = True,
    config_extra: dict[str, Any] | None = None,
) -> EvalResult:
    merged_extra: dict[str, Any] = {
        "eval_task_id": task.id,
        "eval_task_category": task.category,
    }
    if config_extra:
        merged_extra.update(config_extra)

    with tempfile.TemporaryDirectory(prefix=f"codeit-eval-{task.id}-") as tmp:
        repo_dir = Path(tmp)
        _init_temp_repo(task.fixture_dir, repo_dir)
        trace_path = run_model_loop(
            task.instruction,
            trace_dir,
            backend,
            repo_dir=repo_dir,
            mode=mode,
            router_backend=router_backend,
            edit_strategy=edit_strategy,
            retrieval=retrieval,
            verify_argv=task.verify_argv if enable_verify_loop else None,
            prompt_version=prompt_version,
            constrain=constrain,
            stream=stream,
            adaptive_max_tokens=adaptive_max_tokens,
            auto_context_limit=auto_context_limit,
            max_tokens=max_tokens,
            max_steps=max_steps,
            budget=budget,
            config_extra=merged_extra,
        )
        code, output = _run_verify(repo_dir, task.verify_argv)

    passed = code == 0
    # Append the oracle verdict directly into the trace file so `--report-from` can
    # reproduce every benchmark table from `.jsonl` files on disk alone.
    append_eval_outcome(
        trace_path,
        EvalOutcome(
            task_id=task.id,
            category=task.category,
            passed=passed,
            verify_exit_code=code,
            verify_output=output[:2_000],
        ),
    )
    return EvalResult(
        task_id=task.id,
        category=task.category,
        passed=passed,
        trace_path=trace_path,
        verify_exit_code=code,
        verify_output=output,
    )


def run_eval(
    *,
    backend: Backend,
    trace_dir: Path,
    tasks_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    mode: RunMode = DEFAULT_RUN_MODE,
    router_backend: RouterBackend = DEFAULT_ROUTER_BACKEND,
    edit_strategy: EditStrategyName | None = None,
    retrieval: RetrievalMode | None = None,
    prompt_version: str | None = None,
    constrain: bool = True,
    stream: bool = True,
    adaptive_max_tokens: bool = True,
    auto_context_limit: bool = False,
    max_tokens: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    budget: BudgetConfig | None = None,
    enable_verify_loop: bool = True,
    config_extra: dict[str, Any] | None = None,
    sink: EventSink | None = None,
) -> list[EvalResult]:
    tasks = discover_tasks(tasks_dir, task_ids=task_ids)
    results: list[EvalResult] = []
    passed_count = 0
    failed_count = 0
    total = len(tasks)
    for idx, task in enumerate(tasks):
        if sink is not None:
            sink.emit(
                SweepProgress(
                    completed=idx,
                    total=total,
                    point_index=1,
                    total_points=1,
                    point_label=mode,
                    task_id=task.id,
                    passed_so_far=passed_count,
                    failed_so_far=failed_count,
                )
            )
        res = run_eval_task(
            task,
            backend=backend,
            trace_dir=trace_dir,
            mode=mode,
            router_backend=router_backend,
            edit_strategy=edit_strategy,
            retrieval=retrieval,
            prompt_version=prompt_version,
            constrain=constrain,
            stream=stream,
            adaptive_max_tokens=adaptive_max_tokens,
            auto_context_limit=auto_context_limit,
            max_tokens=max_tokens,
            max_steps=max_steps,
            budget=budget,
            enable_verify_loop=enable_verify_loop,
            config_extra=config_extra,
        )
        results.append(res)
        if res.passed:
            passed_count += 1
        else:
            failed_count += 1
        if sink is not None:
            sink.emit(
                SweepProgress(
                    completed=idx + 1,
                    total=total,
                    point_index=1,
                    total_points=1,
                    point_label=mode,
                    task_id=task.id,
                    passed_so_far=passed_count,
                    failed_so_far=failed_count,
                    last_passed=res.passed,
                    last_task_id=task.id,
                )
            )
    return results
