#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "MPS deployment requires macOS." >&2
  exit 1
fi

command -v bun >/dev/null || { echo "bun is required." >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is required." >&2; exit 1; }

bun install --frozen-lockfile
mkdir -p src/sciquery/api/static/js
bun run build:frontend
uv sync --locked --no-dev

uv run --no-sync python - <<'PY'
import torch

if not torch.backends.mps.is_available():
    raise SystemExit("PyTorch MPS is not available on this Mac.")
print("MPS available; starting SciQuery on http://0.0.0.0:8000")
PY

export SCIQUERY_MODEL_DEVICE=mps
exec uv run --no-sync uvicorn sciquery.api.app:app --host 0.0.0.0 --port 8000
