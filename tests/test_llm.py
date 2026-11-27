import json

import httpx

from codeit.llm.ollama import OllamaBackend
from codeit.llm.vllm import VllmBackend


def _chat_response(content: str, *, prompt_tokens: int = 10, completion_tokens: int = 5):
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _transport(handler):
    return httpx.MockTransport(handler)


def test_ollama_success_and_schema_injection():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response('{"action":"done"}'))

    backend = OllamaBackend(model="m", client=httpx.Client(transport=_transport(handler)))
    schema = {"type": "object"}
    completion = backend.complete(
        [{"role": "user", "content": "hi"}],
        schema=schema,
    )
    assert completion.ok
    assert completion.text == '{"action":"done"}'
    assert completion.prompt_tokens == 10
    assert completion.completion_tokens == 5
    assert completion.tokens_per_sec is not None
    assert completion.schema_constrained is True
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["body"]["response_format"]["type"] == "json_schema"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == schema
    backend.close()


def test_vllm_puts_guided_json_in_body():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response('{"action":"done"}'))

    backend = VllmBackend(model="m", client=httpx.Client(transport=_transport(handler)))
    schema = {"type": "object"}
    completion = backend.complete([{"role": "user", "content": "hi"}], schema=schema)
    assert completion.ok
    assert seen["body"]["guided_json"] == schema
    backend.close()


def test_timeout_becomes_failed_completion():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    backend = OllamaBackend(client=httpx.Client(transport=_transport(handler)))
    completion = backend.complete([{"role": "user", "content": "hi"}], schema=None)
    assert not completion.ok
    assert "timeout" in (completion.error or "")
    backend.close()


def test_http_error_becomes_failed_completion():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    backend = OllamaBackend(client=httpx.Client(transport=_transport(handler)))
    completion = backend.complete([{"role": "user", "content": "hi"}])
    assert not completion.ok
    assert "HTTP 500" in (completion.error or "")
    backend.close()


def test_connection_error_becomes_failed_completion():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    backend = VllmBackend(client=httpx.Client(transport=_transport(handler)))
    completion = backend.complete([{"role": "user", "content": "hi"}])
    assert not completion.ok
    assert "connection error" in (completion.error or "")
    backend.close()
