# ───────────────────────────────────────────────────────────────────────────
#  coding-agent  —  Dockerfile
#
#  Multi-stage build:
#   1. builder  – installs dependencies with uv
#   2. runtime  – minimal Python image with the installed venv copied in
# ───────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /build

# Copy dependency manifests first (layer cache)
COPY pyproject.toml ./
COPY src/ ./src/

# Create a virtual environment and install all deps
RUN uv venv /opt/venv && \
    UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --no-dev --frozen || \
    UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --no-dev

# ── Stage 2: runtime ────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Install system deps needed for Textual TUI (terminfo, locale)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ncurses-base \
        locales \
        git \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH="/opt/venv/bin:$PATH"

# Install uv in runtime too (so users can run uv commands if needed)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/

# Copy the installed virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Copy application source
WORKDIR /app
COPY src/ ./src/
COPY pyproject.toml ./
COPY .env.example ./.env.example

# Sandbox volume — agent file I/O is confined here
RUN mkdir -p /sandbox
VOLUME ["/sandbox"]

# Default environment (can be overridden at runtime via --env or .env mount)
ENV LLAMACPP_BASE_URL=http://host.docker.internal:8080/v1
ENV LLAMACPP_MODEL=local-model
ENV SANDBOX_DIR=/sandbox

# Install the package itself (editable-style, so entrypoint works)
RUN pip install --no-deps -e . 2>/dev/null || true && \
    pip install --no-deps /app 2>/dev/null || true

ENTRYPOINT ["coding-agent"]
CMD []
