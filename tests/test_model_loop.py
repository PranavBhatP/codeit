import json

import httpx

from codeit.harness.loop import run_model_loop
from codeit.harness.trace import End, Header, Step, read_trace
from codeit.llm.ollama import OllamaBackend


def _ok_handler(content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "m",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            },
        )

    return handler


def test_model_loop_logs_real_step_fields(tmp_path):
    content = json.dumps({"action": "read_file", "path": "a.py", "thought": "need context"})
    backend = OllamaBackend(
        model="m",
        client=httpx.Client(transport=httpx.MockTransport(_ok_handler(content))),
    )
    path = run_model_loop("read a.py", tmp_path, backend)
    backend.close()

    records = read_trace(path)
    assert isinstance(records[0], Header)
    assert records[0].config["prompt_version"] == "system_v1"
    assert records[0].config["constrain"] is True
    step = next(r for r in records if isinstance(r, Step))
    assert step.raw_completion == content
    assert step.parsed_action["action"] == "read_file"
    assert step.prompt_tokens == 20
    assert step.completion_tokens == 8
    assert step.tokens_per_sec is not None
    assert step.parse_path == "constrained"
    assert step.tool_result is None
    assert isinstance(records[-1], End)
    assert records[-1].status == "ok"


def test_model_loop_backend_failure_ends_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    backend = OllamaBackend(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    path = run_model_loop("x", tmp_path, backend)
    backend.close()
    end = read_trace(path)[-1]
    assert isinstance(end, End)
    assert end.status == "error"
    assert "503" in (end.error or "")


def test_model_loop_fallback_parse_path(tmp_path):
    content = 'Sure:\n```json\n{"action":"done","summary":"x"}\n```\n'
    backend = OllamaBackend(
        client=httpx.Client(transport=httpx.MockTransport(_ok_handler(content))),
    )
    path = run_model_loop("finish", tmp_path, backend)
    backend.close()
    step = next(r for r in read_trace(path) if isinstance(r, Step))
    assert step.parse_path == "fallback"
    assert step.parsed_action["action"] == "done"
