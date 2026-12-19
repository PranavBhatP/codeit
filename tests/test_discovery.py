"""Offline unit tests for live Ollama & vLLM model discovery."""

from __future__ import annotations

import httpx

from codeit.llm import (
    ModelInfo,
    discover_all_backends,
    discover_ollama_models,
    discover_vllm_models,
    format_model_choice,
)


def test_discover_ollama_merges_tags_and_ps_and_sorts_loaded_first() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5-coder:3b",
                            "size": int(2.0 * 1024**3),
                            "details": {
                                "parameter_size": "3.1B",
                                "quantization_level": "Q4_K_M",
                            },
                        },
                        {
                            "name": "qwen2.5-coder:7b",
                            "size": int(4.7 * 1024**3),
                            "details": {
                                "parameter_size": "7.6B",
                                "quantization_level": "Q4_K_M",
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5-coder:7b",
                            "size_vram": int(4.8 * 1024**3),
                            "context_length": 8192,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        status = discover_ollama_models("http://127.0.0.1:11434", client=client)

    assert status.online is True
    assert [m.id for m in status.models] == ["qwen2.5-coder:7b", "qwen2.5-coder:3b"]
    loaded = status.models[0]
    assert loaded.loaded is True
    assert loaded.context_length == 8192
    assert loaded.vram_bytes == int(4.8 * 1024**3)
    assert status.models[1].loaded is False

    label = format_model_choice(loaded)
    assert "● qwen2.5-coder:7b" in label
    assert "loaded" in label
    assert "8,192 ctx" in label


def test_discover_vllm_extracts_model_and_max_len() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ",
                        "max_model_len": 16384,
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        status = discover_vllm_models("http://127.0.0.1:8000", client=client)

    assert status.online is True
    assert len(status.models) == 1
    assert status.models[0].id == "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ"
    assert status.models[0].loaded is True
    assert status.models[0].context_length == 16384


def test_discover_handles_connection_errors_gracefully() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(failing)) as client:
        all_statuses = discover_all_backends(client=client)

    assert all_statuses["ollama"].online is False
    assert all_statuses["vllm"].online is False
    assert all_statuses["ollama"].models == []
    assert all_statuses["vllm"].error is not None


def test_format_model_choice_warns_above_6gb_vram_budget() -> None:
    big = ModelInfo(
        id="qwen2.5-coder:14b",
        backend="ollama",
        loaded=False,
        size_bytes=int(8.9 * 1024**3),
        quantization="Q4_K_M",
    )
    label = format_model_choice(big)
    assert "⚠ >6GB VRAM" in label
