# syntax=docker/dockerfile:1.7
#
# One image, three entrypoints (api / outbox-poller / indexer). Building three near-identical
# images would triple the layer cache and the CI time for no isolation benefit — they share
# every dependency.

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first, in their own layer: source edits then rebuild in seconds rather than
# re-resolving the lockfile every time.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Bake the ONNX embedding model into the image. Without this, every container start pulls
# ~50MB from HuggingFace — slow, and it fails outright on an air-gapped or rate-limited box.
ENV FASTEMBED_CACHE_PATH=/app/.fastembed
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "\
from fastembed import TextEmbedding; \
TextEmbedding(model_name='${EMBEDDING_MODEL}'); \
print('embedding model cached')"

RUN useradd --create-home --uid 10001 dss && chown -R dss:dss /app
USER dss

EXPOSE 8000

# --- api -------------------------------------------------------------------
FROM base AS api
CMD ["uvicorn", "dss.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# --- outbox poller ---------------------------------------------------------
FROM base AS outbox-poller
CMD ["python", "-m", "dss.workers.outbox_poller"]

# --- indexer ---------------------------------------------------------------
FROM base AS indexer
CMD ["python", "-m", "dss.workers.indexer"]
