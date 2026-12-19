"""Offline unit tests for active-model commit message generation and CommitEvent tracing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from codeit.harness.commit import generate_commit_message
from codeit.harness.trace import CommitEvent, Trace, append_commit_event, read_trace
from codeit.llm import OllamaBackend


def _mock_backend(content: str, *, status_code: int = 200) -> OllamaBackend:
    def handler(request: httpx.Request) -> httpx.Response:
        if status_code >= 400:
            return httpx.Response(status_code, text="server error")
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
            },
        )

    return OllamaBackend(
        model="qwen2.5-coder:7b",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_generate_commit_message_constrained_json() -> None:
    backend = _mock_backend(
        json.dumps(
            {
                "subject": "fix: handle empty list in average().",
                "body": "- return 0.0 when input is empty",
            }
        )
    )
    try:
        res = generate_commit_message(
            backend,
            diff_text="--- a/stats.py\n+++ b/stats.py\n@@ -1 +1 @@\n+if not xs: return 0.0",
            diff_stat=" stats.py | 1 +",
            instruction="Fix average() on empty input",
        )
    finally:
        backend.close()

    assert res.ok is True
    assert res.message is not None
    # Trailing period stripped cleanly.
    formatted = res.message.format()
    assert formatted.startswith("fix: handle empty list in average()\n\n")
    assert "- return 0.0 when input is empty" in formatted
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 18


def test_generate_commit_message_plain_text_fallback() -> None:
    backend = _mock_backend("refactor: simplify token estimator")
    try:
        res = generate_commit_message(
            backend,
            diff_text="+x = 1",
            diff_stat=" a.py | 1 +",
            instruction="Simplify estimator",
            constrain=False,
        )
    finally:
        backend.close()

    assert res.ok is True
    assert res.message is not None
    assert res.message.format() == "refactor: simplify token estimator"


def test_generate_commit_message_handles_backend_error() -> None:
    backend = _mock_backend("", status_code=500)
    try:
        res = generate_commit_message(
            backend,
            diff_text="+x = 1",
            diff_stat=" a.py | 1 +",
            instruction="Fix",
        )
    finally:
        backend.close()

    assert res.ok is False
    assert res.message is None
    assert res.error is not None


def test_commit_event_appends_and_round_trips_in_trace(tmp_path: Path) -> None:
    with Trace(tmp_path, config={"instruction": "Fix bug"}) as trace:
        trace_path = trace.path

    append_commit_event(
        trace_path,
        CommitEvent(
            prompt_version="commit_msg_v1",
            model="qwen2.5-coder:7b",
            prompt_tokens=120,
            completion_tokens=15,
            wall_time_s=0.4,
            generated_subject="fix: handle empty input",
            final_subject="fix: handle empty input",
            decision="committed",
            commit_sha="abc1234",
            staged_files=["stats.py"],
        ),
    )

    records = read_trace(trace_path)
    commit_recs = [r for r in records if isinstance(r, CommitEvent)]
    assert len(commit_recs) == 1
    assert commit_recs[0].commit_sha == "abc1234"
    assert commit_recs[0].staged_files == ["stats.py"]
