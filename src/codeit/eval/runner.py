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
from pathlib import Path

from pydantic import BaseModel

from codeit.actions import DEFAULT_EDIT_STRATEGY, EditStrategyName
from codeit.harness.budget import DEFAULT_MAX_STEPS, BudgetConfig
from codeit.harness.loop import run_model_loop
from codeit.llm import Backend
from codeit.tools import DEFAULT_RETRIEVAL_MODE, RetrievalMode

DEFAULT_TASKS_DIR = Path(__file__).parent / "tasks"


class EvalTask(BaseModel):
    id: str
    instruction: str
    verify_argv: list[str]
    fixture_dir: Path


class EvalResult(BaseModel):
    task_id: str
    passed: bool
    trace_path: Path
    verify_exit_code: int
    verify_output: str


def discover_tasks(tasks_dir: Path | None = None) -> list[EvalTask]:
    root = tasks_dir or DEFAULT_TASKS_DIR
    tasks: list[EvalTask] = []
    for task_json in sorted(root.glob("*/task.json")):
        data = json.loads(task_json.read_text(encoding="utf-8"))
        tasks.append(
            EvalTask(
                id=data["id"],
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
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    retrieval: RetrievalMode = DEFAULT_RETRIEVAL_MODE,
    prompt_version: str | None = None,
    constrain: bool = True,
    max_tokens: int = 512,
    max_steps: int = DEFAULT_MAX_STEPS,
    budget: BudgetConfig | None = None,
    enable_verify_loop: bool = True,
) -> EvalResult:
    with tempfile.TemporaryDirectory(prefix=f"codeit-eval-{task.id}-") as tmp:
        repo_dir = Path(tmp)
        _init_temp_repo(task.fixture_dir, repo_dir)
        trace_path = run_model_loop(
            task.instruction,
            trace_dir,
            backend,
            repo_dir=repo_dir,
            edit_strategy=edit_strategy,
            retrieval=retrieval,
            verify_argv=task.verify_argv if enable_verify_loop else None,
            prompt_version=prompt_version,
            constrain=constrain,
            max_tokens=max_tokens,
            max_steps=max_steps,
            budget=budget,
            config_extra={"eval_task_id": task.id},
        )
        code, output = _run_verify(repo_dir, task.verify_argv)
    return EvalResult(
        task_id=task.id,
        passed=(code == 0),
        trace_path=trace_path,
        verify_exit_code=code,
        verify_output=output,
    )


def run_eval(
    *,
    backend: Backend,
    trace_dir: Path,
    tasks_dir: Path | None = None,
    edit_strategy: EditStrategyName = DEFAULT_EDIT_STRATEGY,
    retrieval: RetrievalMode = DEFAULT_RETRIEVAL_MODE,
    prompt_version: str | None = None,
    constrain: bool = True,
    max_tokens: int = 512,
    max_steps: int = DEFAULT_MAX_STEPS,
    budget: BudgetConfig | None = None,
    enable_verify_loop: bool = True,
) -> list[EvalResult]:
    tasks = discover_tasks(tasks_dir)
    return [
        run_eval_task(
            task,
            backend=backend,
            trace_dir=trace_dir,
            edit_strategy=edit_strategy,
            retrieval=retrieval,
            prompt_version=prompt_version,
            constrain=constrain,
            max_tokens=max_tokens,
            max_steps=max_steps,
            budget=budget,
            enable_verify_loop=enable_verify_loop,
        )
        for task in tasks
    ]
