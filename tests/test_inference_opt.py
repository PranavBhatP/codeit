"""Phase 7 inference & KV-cache optimization tests.

Covers:
1. SSE streaming parser + split TTFT / decode_tok_s / cached_tokens telemetry.
2. Watermarked epoch compaction in ContextManager (KV prefix-cache stability).
3. Adaptive max_tokens scaling for whole_file edits.
4. Trace-backed Inference Telemetry table in format_sweep_report().
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from codeit.eval import format_sweep_report
from codeit.harness.budget import compute_turn_max_tokens
from codeit.harness.context import ContextManager
from codeit.harness.loop import run_model_loop
from codeit.harness.trace import (
    End,
    EvalOutcome,
    Step,
    append_eval_outcome,
    read_trace,
)
from codeit.llm.ollama import OllamaBackend
from codeit.llm.stream import parse_sse_stream


def _sse_body(
    chunks: list[str],
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 20,
    cached_tokens: int | None = 80,
) -> bytes:
    lines: list[str] = []
    for text in chunks:
        payload = {
            "id": "chatcmpl-sse",
            "model": "mock-sse",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
        lines.append(f"data: {json.dumps(payload)}\n\n")
    usage: dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    final = {
        "id": "chatcmpl-sse",
        "model": "mock-sse",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": usage,
    }
    lines.append(f"data: {json.dumps(final)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _make_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@local",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        cwd=repo,
        check=True,
    )


def test_parse_sse_stream_measures_ttft_usage_and_callbacks() -> None:
    times = iter([10.25, 10.30, 10.35])
    deltas: list[str] = []
    raw = _sse_body(
        ['{"action":', '"done"}'], prompt_tokens=150, completion_tokens=12, cached_tokens=96
    )
    res = parse_sse_stream(
        raw.decode("utf-8").splitlines(),
        start_time=10.0,
        clock=lambda: next(times),
        on_token=deltas.append,
    )
    assert res.text == '{"action":"done"}'
    assert deltas == ['{"action":', '"done"}']
    assert res.ttft_s == 0.25
    assert res.prompt_tokens == 150
    assert res.completion_tokens == 12
    assert res.cached_tokens == 96
    assert res.finish_reason == "stop"


def test_backend_sse_streaming_and_non_streaming_toggle() -> None:
    seen_bodies: list[dict] = []
    seen_tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_sse_body(['{"action":', '"done"}'], cached_tokens=64),
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "mock",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"action":"done"}'},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    backend = OllamaBackend(
        model="mock",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        comp_stream = backend.complete(
            [{"role": "user", "content": "hi"}],
            stream=True,
            on_token=seen_tokens.append,
        )
        comp_plain = backend.complete(
            [{"role": "user", "content": "hi"}],
            stream=False,
        )
    finally:
        backend.close()

    assert seen_bodies[0]["stream"] is True
    assert seen_bodies[0]["stream_options"] == {"include_usage": True}
    assert comp_stream.ok and comp_stream.streamed is True
    assert comp_stream.text == '{"action":"done"}'
    assert comp_stream.ttft_s is not None and comp_stream.ttft_s >= 0.0
    assert comp_stream.cached_tokens == 64
    assert seen_tokens == ['{"action":', '"done"}']

    assert seen_bodies[1]["stream"] is False
    assert "stream_options" not in seen_bodies[1]
    assert comp_plain.ok and comp_plain.streamed is False
    assert comp_plain.ttft_s is None


def test_context_manager_watermarked_epoch_compaction_preserves_prefix() -> None:
    ctx = ContextManager(
        system_prompt="sys",
        instruction="fix",
        max_context_tokens=300,
        high_water_ratio=0.90,
        low_water_ratio=0.50,
    )

    # Turns 0, 1, 2 stay below high_water (270 tokens) -> strictly append-only.
    prev_msgs: list[dict[str, str]] = []
    for step in range(3):
        ctx.add_turn(
            step=step,
            assistant_content=f'{{"action":"read_file","path":"f{step}.py"}}',
            observation_content="a" * 180,
            summary=f"step {step}: read f{step}.py",
        )
        msgs, est, evicted, exhausted = ctx.build_messages()
        assert not exhausted
        assert evicted == 0
        assert not ctx.last_prefix_invalidated
        assert ctx.compaction_epochs == 0
        if prev_msgs:
            # Exact prefix match -> KV prefix cache stays valid.
            assert msgs[: len(prev_msgs)] == prev_msgs
        prev_msgs = msgs

    # Adding turn 3 pushes past high_water -> batch compacts down to <= low_water (150).
    ctx.add_turn(
        step=3,
        assistant_content='{"action":"read_file","path":"f3.py"}',
        observation_content="a" * 180,
        summary="step 3: read f3.py",
    )
    msgs_after, est_after, evicted_after, exhausted_after = ctx.build_messages()
    assert not exhausted_after
    assert evicted_after >= 2
    assert ctx.last_prefix_invalidated is True
    assert ctx.compaction_epochs == 1
    assert est_after <= 180  # compacted well below high_water

    # Turn 4 stays strictly append-only again (no repeat prefix invalidation!).
    ctx.add_turn(
        step=4,
        assistant_content='{"action":"read_file","path":"f4.py"}',
        observation_content="b" * 120,
        summary="step 4: read f4.py",
    )
    msgs_next, _, evicted_next, _ = ctx.build_messages()
    assert evicted_next == 0
    assert ctx.last_prefix_invalidated is False
    assert ctx.compaction_epochs == 1
    assert msgs_next[: len(msgs_after)] == msgs_after


def test_compute_turn_max_tokens_scales_only_for_whole_file() -> None:
    # search_replace / udiff stay compact at base_max_tokens.
    assert (
        compute_turn_max_tokens(
            base_max_tokens=512, edit_strategy="search_replace", last_read_tokens=600
        )
        == 512
    )
    assert (
        compute_turn_max_tokens(base_max_tokens=512, edit_strategy="udiff", last_read_tokens=600)
        == 512
    )
    # whole_file scales smoothly with read file size and respects cap.
    assert (
        compute_turn_max_tokens(
            base_max_tokens=512, edit_strategy="whole_file", last_read_tokens=600
        )
        == 1152
    )
    assert (
        compute_turn_max_tokens(
            base_max_tokens=512, edit_strategy="whole_file", last_read_tokens=5000
        )
        == 1536
    )
    # Disabled adaptive flag returns base_max_tokens.
    assert (
        compute_turn_max_tokens(
            base_max_tokens=512,
            edit_strategy="whole_file",
            last_read_tokens=600,
            adaptive=False,
        )
        == 512
    )


def test_streaming_loop_adaptive_max_tokens_and_telemetry_report(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    traces = tmp_path / "traces"
    big_file = "\n".join(f"def fn_{i}(x):\n    return x + {i}" for i in range(60)) + "\n"
    _make_repo(repo, {"big.py": big_file})

    seen_max_tokens: list[int] = []
    responses = iter(
        [
            [json.dumps({"action": "read_file", "path": "big.py"})],
            [json.dumps({"action": "done", "summary": "inspected big.py"})],
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_max_tokens.append(body["max_tokens"])
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_body(
                next(responses), prompt_tokens=200, completion_tokens=25, cached_tokens=100
            ),
        )

    backend = OllamaBackend(
        model="mock-3b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        trace_path = run_model_loop(
            "Inspect big.py",
            traces,
            backend,
            repo_dir=repo,
            edit_strategy="whole_file",
            max_tokens=512,
            stream=True,
            adaptive_max_tokens=True,
        )
    finally:
        backend.close()

    # Turn 0 uses base 512; after reading big.py, turn 1 adaptively scales > 512!
    assert seen_max_tokens[0] == 512
    assert seen_max_tokens[1] > 512

    records = read_trace(trace_path)
    steps = [r for r in records if isinstance(r, Step)]
    assert len(steps) == 2
    assert steps[0].ttft_s is not None
    assert steps[0].cached_tokens == 100
    assert steps[0].turn_max_tokens == 512
    assert steps[1].turn_max_tokens == seen_max_tokens[1]
    assert isinstance(records[-1], End) and records[-1].status == "ok"

    # Appending an EvalOutcome lets format_sweep_report() render Inference Telemetry.
    append_eval_outcome(
        trace_path,
        EvalOutcome(task_id="big_task", passed=True, verify_exit_code=0),
    )
    report = format_sweep_report(traces)
    assert "### Inference Telemetry" in report
    assert "ollama / mock-3b" in report
    assert "50.0%" in report  # 200 cached / 400 prompt tokens
