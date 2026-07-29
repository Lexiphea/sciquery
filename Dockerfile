FROM node:22-bookworm-slim@sha256:6c74791e557ce11fc957704f6d4fe134a7bc8d6f5ca4403205b2966bd488f6b3 AS frontend-builder

WORKDIR /build
COPY package.json package-lock.json tsconfig.json vite.config.ts ./
COPY frontend ./frontend
RUN npm ci
RUN mkdir -p src/sciquery/api/static/js \
    && npm run build:frontend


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
    uv sync --frozen --no-install-project --no-dev --extra queue
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra queue


FROM node:22-bookworm-slim@sha256:6c74791e557ce11fc957704f6d4fe134a7bc8d6f5ca4403205b2966bd488f6b3 AS pi-runtime

WORKDIR /opt/pi
COPY docker/pi/package.json docker/pi/package-lock.json ./
RUN npm ci --omit=dev \
    && ln -s /opt/pi/node_modules/.bin/pi /usr/local/bin/pi \
    && npm cache clean --force \
    && rm -rf /root/.npm


FROM python:3.11-slim@sha256:db3ff2e1800a8581e2c48a27c3995339d47bdf046da21c7627accd3d51053a93

COPY --from=pi-runtime /usr/local/ /usr/local/
COPY --from=pi-runtime /opt/pi /opt/pi
WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY --from=python-builder /app/.venv ./.venv
COPY src ./src
COPY --from=frontend-builder /build/src/sciquery/api/static/js ./src/sciquery/api/static/js
COPY pi ./pi

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "sciquery.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
