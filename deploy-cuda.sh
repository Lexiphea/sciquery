#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

docker compose -f docker-compose.yml -f compose.cuda.yml up \
  --detach \
  --build \
  --force-recreate \
  --wait \
  --wait-timeout 120
docker compose -f docker-compose.yml -f compose.cuda.yml ps
