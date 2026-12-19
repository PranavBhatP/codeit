"""Live model discovery for Ollama and vLLM servers.

Why query both `/api/tags` and `/api/ps` on Ollama:
`/api/tags` lists every locally pulled model on disk, while `/api/ps` lists what is
actually resident in VRAM right now (along with its live `context_length` and
`size_vram`). Merging them lets the interactive picker put already-loaded models at
the top and warn when a model exceeds the 6GB VRAM hardware budget.
"""

from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel, Field

from codeit.llm.ollama import DEFAULT_OLLAMA_URL, _ollama_model_matches
from codeit.llm.vllm import DEFAULT_VLLM_URL

BackendName = Literal["ollama", "vllm"]

# Target hardware budget is RTX 3050 6GB VRAM; flag models whose weights alone
# leave almost no room for KV cache.
VRAM_WARNING_BYTES = int(5.5 * (1024**3))
DEFAULT_DISCOVERY_TIMEOUT_S = 1.5


class ModelInfo(BaseModel):
    id: str
    backend: BackendName
    loaded: bool = False
    size_bytes: int | None = None
    vram_bytes: int | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    context_length: int | None = None


class BackendStatus(BaseModel):
    backend: BackendName
    base_url: str
    online: bool
    models: list[ModelInfo] = Field(default_factory=list)
    error: str | None = None


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.1f}GB"


def format_model_choice(info: ModelInfo) -> str:
    """Format a compact, single-line menu label for an interactive model picker."""
    dot = "●" if info.loaded else "○"
    meta: list[str] = []
    if info.loaded:
        meta.append("loaded")
    if info.vram_bytes is not None and info.vram_bytes > 0:
        meta.append(f"{_fmt_gb(info.vram_bytes)} VRAM")
    elif info.size_bytes is not None and info.size_bytes > 0:
        meta.append(_fmt_gb(info.size_bytes))
    if info.parameter_size:
        meta.append(info.parameter_size)
    if info.quantization:
        meta.append(info.quantization)
    if info.context_length is not None and info.context_length > 0:
        meta.append(f"{info.context_length:,} ctx")
    effective_bytes = info.vram_bytes or info.size_bytes or 0
    if effective_bytes > VRAM_WARNING_BYTES:
        meta.append("⚠ >6GB VRAM")

    if meta:
        return f"{dot} {info.id}  [{' · '.join(meta)}]"
    return f"{dot} {info.id}"


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def discover_ollama_models(
    base_url: str = DEFAULT_OLLAMA_URL,
    *,
    timeout_s: float = DEFAULT_DISCOVERY_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> BackendStatus:
    """Discover installed and VRAM-loaded models from an Ollama server."""
    url = base_url.rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        try:
            tags_resp = http.get(f"{url}/api/tags", timeout=timeout_s)
        except httpx.TimeoutException:
            return BackendStatus(
                backend="ollama", base_url=url, online=False, error="connection timed out"
            )
        except httpx.RequestError as exc:
            return BackendStatus(backend="ollama", base_url=url, online=False, error=str(exc))

        if tags_resp.status_code >= 400:
            return BackendStatus(
                backend="ollama",
                base_url=url,
                online=False,
                error=f"HTTP {tags_resp.status_code}",
            )

        try:
            tags_payload = tags_resp.json()
        except ValueError:
            return BackendStatus(
                backend="ollama", base_url=url, online=False, error="invalid JSON from /api/tags"
            )

        models: list[ModelInfo] = []
        raw_tags = tags_payload.get("models") if isinstance(tags_payload, dict) else None
        for item in raw_tags or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            models.append(
                ModelInfo(
                    id=name,
                    backend="ollama",
                    loaded=False,
                    size_bytes=_positive_int(item.get("size")),
                    parameter_size=(
                        str(details["parameter_size"]) if details.get("parameter_size") else None
                    ),
                    quantization=(
                        str(details["quantization_level"])
                        if details.get("quantization_level")
                        else None
                    ),
                )
            )

        # Best-effort overlay of live VRAM-loaded models from /api/ps.
        try:
            ps_resp = http.get(f"{url}/api/ps", timeout=timeout_s)
            if ps_resp.status_code == 200:
                ps_payload = ps_resp.json()
                raw_ps = ps_payload.get("models") if isinstance(ps_payload, dict) else None
                for item in raw_ps or []:
                    if not isinstance(item, dict):
                        continue
                    ps_name = str(item.get("name") or item.get("model") or "").strip()
                    if not ps_name:
                        continue
                    vram = _positive_int(item.get("size_vram"))
                    ctx = _positive_int(item.get("context_length"))
                    matched = False
                    for m in models:
                        if _ollama_model_matches(m.id, ps_name) or _ollama_model_matches(
                            ps_name, m.id
                        ):
                            m.loaded = True
                            if vram is not None:
                                m.vram_bytes = vram
                            if ctx is not None:
                                m.context_length = ctx
                            matched = True
                    if not matched:
                        models.append(
                            ModelInfo(
                                id=ps_name,
                                backend="ollama",
                                loaded=True,
                                size_bytes=_positive_int(item.get("size")),
                                vram_bytes=vram,
                                context_length=ctx,
                            )
                        )
        except Exception:
            # /api/ps is supplementary; /api/tags already proved the server is online.
            pass

        models.sort(key=lambda m: (not m.loaded, m.id.lower()))
        return BackendStatus(backend="ollama", base_url=url, online=True, models=models)
    finally:
        if owns_client:
            http.close()


def discover_vllm_models(
    base_url: str = DEFAULT_VLLM_URL,
    *,
    api_key: str = "not-needed",
    timeout_s: float = DEFAULT_DISCOVERY_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> BackendStatus:
    """Discover currently served models from a vLLM OpenAI-compatible server."""
    url = base_url.rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        try:
            resp = http.get(f"{url}/v1/models", headers=headers, timeout=timeout_s)
        except httpx.TimeoutException:
            return BackendStatus(
                backend="vllm", base_url=url, online=False, error="connection timed out"
            )
        except httpx.RequestError as exc:
            return BackendStatus(backend="vllm", base_url=url, online=False, error=str(exc))

        if resp.status_code >= 400:
            return BackendStatus(
                backend="vllm", base_url=url, online=False, error=f"HTTP {resp.status_code}"
            )

        try:
            payload = resp.json()
        except ValueError:
            return BackendStatus(
                backend="vllm", base_url=url, online=False, error="invalid JSON from /v1/models"
            )

        models: list[ModelInfo] = []
        raw_data = payload.get("data") if isinstance(payload, dict) else None
        for item in raw_data or []:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or "").strip()
            if not model_id:
                continue
            models.append(
                ModelInfo(
                    id=model_id,
                    backend="vllm",
                    loaded=True,
                    context_length=_positive_int(item.get("max_model_len")),
                )
            )
        models.sort(key=lambda m: m.id.lower())
        return BackendStatus(backend="vllm", base_url=url, online=True, models=models)
    finally:
        if owns_client:
            http.close()


def discover_all_backends(
    *,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    vllm_url: str = DEFAULT_VLLM_URL,
    timeout_s: float = DEFAULT_DISCOVERY_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> dict[BackendName, BackendStatus]:
    """Probe both Ollama and vLLM servers with a short timeout."""
    return {
        "ollama": discover_ollama_models(ollama_url, timeout_s=timeout_s, client=client),
        "vllm": discover_vllm_models(vllm_url, timeout_s=timeout_s, client=client),
    }
