# Multi-stage build for the `codeit` agentic coding harness.
# Keeps build tooling (`uv`) out of the final image while shipping Python 3.12,
# git, pytest, and ruff so `codeit chat`, `codeit edit`, and `codeit eval` work
# out of the box without a host virtualenv.

FROM ghcr.io/astral-sh/uv:0.12 AS uv_bin

FROM python:3.12-slim AS builder

COPY --from=uv_bin /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# Install third-party dependencies first so code-only edits reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Install codeit non-editably into /opt/venv (includes prompts + eval/tasks package data).
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-editable


FROM python:3.12-slim AS runtime

# git is required by Workspace checkpoints/diffs/udiff/eval; ca-certificates enables
# HTTPS endpoints such as Colab Cloudflare tunnels (`https://*.trycloudflare.com`).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system safe.directory '*'

# Non-root default user (UID 1000). `/state` is world-writable so running with an
# arbitrary `--user $(id -u):$(id -g)` (Docker) or `--userns=keep-id` (Podman)
# can still persist config, sessions, history, and traces cleanly.
RUN groupadd --gid 1000 codeit \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash codeit \
    && mkdir -p /workspace /state/config /state/codeit /state/traces \
    && chown -R codeit:codeit /workspace /state \
    && chmod -R 0777 /state

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}" \
    HOME="/state" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    XDG_CONFIG_HOME="/state/config" \
    XDG_STATE_HOME="/state" \
    CODEIT_TRACE_DIR="/state/traces" \
    TERM="xterm-256color"

USER codeit
WORKDIR /workspace

ENTRYPOINT ["codeit"]
