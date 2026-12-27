from codeit.llm.base import Backend, OpenAICompatBackend
from codeit.llm.completion import Completion
from codeit.llm.discovery import (
    BackendName,
    BackendStatus,
    ModelInfo,
    discover_all_backends,
    discover_ollama_models,
    discover_vllm_models,
    format_model_choice,
)
from codeit.llm.ollama import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaBackend,
    default_ollama_model,
    default_ollama_url,
)
from codeit.llm.vllm import (
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    VllmBackend,
    default_vllm_model,
    default_vllm_url,
)

__all__ = [
    "Backend",
    "BackendName",
    "BackendStatus",
    "Completion",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_VLLM_MODEL",
    "DEFAULT_VLLM_URL",
    "ModelInfo",
    "OllamaBackend",
    "OpenAICompatBackend",
    "VllmBackend",
    "default_ollama_model",
    "default_ollama_url",
    "default_vllm_model",
    "default_vllm_url",
    "discover_all_backends",
    "discover_ollama_models",
    "discover_vllm_models",
    "format_model_choice",
]
