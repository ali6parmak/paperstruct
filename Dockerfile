# syntax=docker/dockerfile:1.7
# Multi-stage build: frontend -> Python dependencies -> slim CPU runtime.
# Models are NOT baked in; they are downloaded lazily into the /cache volume.

FROM node:24-bookworm-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build
# Vite writes to /build/src/paperstruct/web/dist (see frontend/vite.config.ts)

FROM python:3.12-slim AS builder
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src
COPY --from=frontend /build/src/paperstruct/web/dist ./src/paperstruct/web/dist
ARG INSTALL_FORMULA=1
ARG INSTALL_TABLES=1
ARG INSTALL_GPU=0
RUN set -eux; \
    extras=""; \
    if [ "$INSTALL_FORMULA" = "1" ]; then extras="$extras --extra formula"; fi; \
    if [ "$INSTALL_TABLES" = "1" ]; then extras="$extras --extra tables"; fi; \
    uv sync --frozen --no-dev --no-editable $extras; \
    if [ "$INSTALL_TABLES" = "1" ]; then \
      mkdir -p /app/.venv/lib/python3.12/site-packages/rapid_table/models; \
    fi
RUN if [ "$INSTALL_GPU" = "1" ]; then \
      uv pip uninstall --python /app/.venv/bin/python onnxruntime && \
      uv pip install --python /app/.venv/bin/python "onnxruntime-gpu>=1.20,<2"; \
    fi

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PAPERSTRUCT_DATA_DIR=/data \
    PAPERSTRUCT_CACHE_DIR=/cache \
    PAPERSTRUCT_LOG_LEVEL=INFO

# libgomp1 is needed by ONNX Runtime; libglib2.0-0 by the OCR image pipeline.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin paperstruct \
    && mkdir -p /data /cache \
    && chown -R paperstruct:paperstruct /data /cache

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY README.md LICENSE NOTICE ./

USER paperstruct
VOLUME ["/data", "/cache"]
EXPOSE 8763

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8763/api/v1/health', timeout=4)"]

CMD ["paperstruct", "serve", "--host", "0.0.0.0", "--port", "8763"]
