FROM oven/bun:1.3.14-slim@sha256:d56a2534ffd262e92c12fd3249d3924d296d97086da773f821d7d0477435ea04 AS frontend-builder

WORKDIR /build
COPY package.json bun.lock tsconfig.json vite.config.ts ./
COPY frontend ./frontend
RUN bun install --frozen-lockfile
RUN mkdir -p src/sciquery/api/static/js \
    && bun run build:frontend


FROM python:3.11-slim@sha256:db3ff2e1800a8581e2c48a27c3995339d47bdf046da21c7627accd3d51053a93 AS python-builder

COPY --from=ghcr.io/astral-sh/uv@sha256:ecd4de2f060c64bea0ff8ecb182ddf46ba3fcccdc8a60cfdbaf20d1a047d7437 /uv /uvx /bin/
WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev --extra queue
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra queue


FROM node:22-bookworm-slim@sha256:6c74791e557ce11fc957704f6d4fe134a7bc8d6f5ca4403205b2966bd488f6b3 AS pi-runtime

COPY --from=frontend-builder /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /opt/pi
COPY docker/pi/package.json docker/pi/bun.lock ./
RUN bun install --frozen-lockfile --production \
    && ln -s /opt/pi/node_modules/.bin/pi /usr/local/bin/pi \
    && rm -rf /root/.bun/install/cache


FROM python:3.11-slim@sha256:db3ff2e1800a8581e2c48a27c3995339d47bdf046da21c7627accd3d51053a93 AS runtime-base

COPY --from=pi-runtime /usr/local/ /usr/local/
COPY --from=pi-runtime /opt/pi /opt/pi
WORKDIR /app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "sciquery.api.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM python-builder AS cuda-python-builder

COPY docker/cuda-requirements.txt /tmp/cuda-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
    --python /app/.venv/bin/python \
    --torch-backend=cu130 \
    --reinstall-package=torch \
    --requirement=/tmp/cuda-requirements.txt \
    && uv pip check --python /app/.venv/bin/python \
    && /app/.venv/bin/python -c "import torch; assert torch.__version__ == '2.12.1+cu130'; assert torch.version.cuda == '13.0'"


FROM runtime-base AS runtime-cuda

COPY --from=cuda-python-builder /app/.venv ./.venv
COPY src ./src
COPY --from=frontend-builder /build/src/sciquery/api/static/js ./src/sciquery/api/static/js
COPY pi ./pi


FROM runtime-base AS runtime-cpu

COPY --from=python-builder /app/.venv ./.venv
COPY src ./src
COPY --from=frontend-builder /build/src/sciquery/api/static/js ./src/sciquery/api/static/js
COPY pi ./pi
