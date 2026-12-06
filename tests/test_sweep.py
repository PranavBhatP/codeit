"""Phase 5 sweep runner, resume deduplication, and trace-backed report tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from codeit.cli import main
from codeit.eval import (
    ablation_sweep_points,
    completed_keys_in_dir,
    format_sweep_report,
    load_eval_traces,
    run_ablation_sweep,
    run_model_sweep,
)
from codeit.harness.budget import BudgetConfig
from codeit.llm import OllamaBackend, VllmBackend


def _counting_backend(
    backend_cls: type[OllamaBackend] | type[VllmBackend],
    *,
    model: str,
    response_fn,
) -> tuple[OllamaBackend | VllmBackend, list[int]]:
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        body = json.loads(request.content)
        content = response_fn(calls[0], body)
        return httpx.Response(
            200,
            json={
                "id": str(calls[0]),
                "model": model,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    backend = backend_cls(
        model=model,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return backend, calls


def test_ablation_sweep_points_has_seven_unique_ofat_configs() -> None:
    points = ablation_sweep_points()
    assert len(points) == 7
    assert [p.label for p in points] == [
        "baseline",
        "edit:udiff",
        "edit:whole_file",
        "retrieval:grep",
        "retries:1",
        "retries:6",
        "constrain:off",
    ]
    tuples = {(p.edit_strategy, p.retrieval, p.max_edit_retries, p.constrain) for p in points}
    assert len(tuples) == 7


def test_ablation_sweep_resume_and_report_from_disk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep_dir = tmp_path / "sweep-ablation"
    # Pick 2 tasks from different categories so the category breakdown table also renders.
    subset = ["fix_empty_input", "add_type_hints_vec"]

    # Scripted responses: solve `fix_empty_input` when using search_replace, fail others
    # quickly so every sweep point completes deterministically and fast.
    def respond(_idx: int, body: dict) -> str:
        msgs = body["messages"]
        user_prompt = msgs[1]["content"]
        if "stats.py" in user_prompt and "old_string" in msgs[0]["content"]:
            if len(msgs) == 2:
                return json.dumps(
                    {
                        "action": "edit_file",
                        "path": "stats.py",
                        "old_string": "return sum(values) / len(values)",
                        "new_string": "return sum(values) / len(values) if values else 0.0",
                    }
                )
            return json.dumps({"action": "done", "summary": "fixed average"})
        return json.dumps({"action": "done", "summary": "cannot fix"})

    backend, calls = _counting_backend(OllamaBackend, model="qwen-mock-7b", response_fn=respond)
    try:
        results = run_ablation_sweep(
            backend=backend,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=3),
            resume=False,
        )
    finally:
        backend.close()

    assert len(results) == 14  # 7 OFAT configs x 2 tasks
    assert len(list(sweep_dir.glob("*.jsonl"))) == 14
    assert len(completed_keys_in_dir(sweep_dir)) == 14
    assert calls[0] > 0

    # Re-running with resume=True must skip all 14 completed runs (0 extra backend calls).
    backend2, calls2 = _counting_backend(OllamaBackend, model="qwen-mock-7b", response_fn=respond)
    try:
        resumed = run_ablation_sweep(
            backend=backend2,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=3),
            resume=True,
        )
    finally:
        backend2.close()

    assert resumed == []
    assert calls2[0] == 0

    # Report generated strictly from trace files on disk must include all 4 ablation tables,
    # model comparison, category breakdown, and failure taxonomy.
    report = format_sweep_report(sweep_dir)
    assert "### Model / Backend Comparison" in report
    assert "### Ablation: Edit Format" in report
    assert "### Ablation: Retrieval Mode" in report
    assert "### Ablation: Retry Budget" in report
    assert "### Ablation: Constrained Decoding" in report
    assert "### Pass Rate by Task Category" in report
    assert "### Failure Taxonomy" in report
    assert "search_replace" in report
    assert "udiff" in report
    assert "whole_file" in report
    assert "tree_sitter" in report
    assert "grep" in report

    # CLI `--report-from` reproduces the exact same report with zero LLM calls.
    rc = main(["eval", "--report-from", str(sweep_dir)])
    assert rc == 0
    assert capsys.readouterr().out.strip() == report


def test_incremental_model_sweep_combines_two_backends_in_one_dir(tmp_path: Path) -> None:
    sweep_dir = tmp_path / "sweep-models"
    subset = ["fix_empty_input"]

    def solve(_idx: int, body: dict) -> str:
        if len(body["messages"]) == 2:
            return json.dumps(
                {
                    "action": "edit_file",
                    "path": "stats.py",
                    "old_string": "return sum(values) / len(values)",
                    "new_string": "return sum(values) / len(values) if values else 0.0",
                }
            )
        return json.dumps({"action": "done", "summary": "fixed"})

    def fail(_idx: int, _body: dict) -> str:
        return json.dumps({"action": "done", "summary": "gave up"})

    b_vllm, _ = _counting_backend(VllmBackend, model="qwen-3b-awq", response_fn=solve)
    b_ollama, _ = _counting_backend(OllamaBackend, model="qwen-7b-q4", response_fn=fail)
    try:
        run_model_sweep(
            backend=b_vllm,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=1),
            resume=True,
        )
        run_model_sweep(
            backend=b_ollama,
            sweep_dir=sweep_dir,
            task_ids=subset,
            budget=BudgetConfig(max_steps=4, max_edit_retries=1),
            resume=True,
        )
    finally:
        b_vllm.close()
        b_ollama.close()

    traces = load_eval_traces(sweep_dir)
    assert len(traces) == 2
    report = format_sweep_report(sweep_dir)
    assert "vllm / qwen-3b-awq" in report
    assert "ollama / qwen-7b-q4" in report
    assert "1/1 (100.0%)" in report
    assert "0/1 (0.0%)" in report
