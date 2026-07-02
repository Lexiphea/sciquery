#!/usr/bin/env sh
set -eu
: "${BACKUP_DIR:=./.runtime/backups}"
: "${COMPOSE_FILE:=compose.core.yaml}"
mkdir -p "$BACKUP_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="$BACKUP_DIR/sciquery-${stamp}.dump"
docker compose -f "$COMPOSE_FILE" exec -T postgres \
  pg_dump -U sciquery -d sciquery --format=custom --no-owner --no-acl > "$out"
sha256sum "$out" > "$out.sha256"
printf 'created %s\n' "$out"
