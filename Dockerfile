FROM python:3.11-slim

# uv for fast, reproducible installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
# Pi requires Node 22+. Copy the official runtime into the Python image.
COPY --from=node:22-bookworm-slim /usr/local/ /usr/local/

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

# hnswlib is built from source for this Linux/Python combination.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && npm install --global @earendil-works/pi-coding-agent@0.80.10 \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra queue

COPY package.json package-lock.json tsconfig.json vite.config.ts ./
COPY frontend ./frontend
RUN npm ci

COPY src ./src
COPY pi ./pi
RUN npm run build:frontend \
    && rm -rf node_modules
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra queue

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "sciquery.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
