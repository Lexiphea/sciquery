#!/usr/bin/env sh
set -eu
if [ "$#" -ne 1 ]; then
  echo "usage: $0 <backup.dump>" >&2
  exit 2
fi
backup="$1"
: "${COMPOSE_FILE:=compose.core.yaml}"
sha256sum -c "$backup.sha256"
printf 'This replaces the local sciquery database. Type RESTORE to continue: '
read answer
[ "$answer" = "RESTORE" ] || { echo "cancelled"; exit 1; }
docker compose -f "$COMPOSE_FILE" exec -T postgres dropdb -U sciquery --if-exists sciquery
docker compose -f "$COMPOSE_FILE" exec -T postgres createdb -U sciquery sciquery
docker compose -f "$COMPOSE_FILE" exec -T postgres pg_restore -U sciquery -d sciquery --clean --if-exists < "$backup"
echo "restore complete; rebuild OpenSearch/Neo4j projections before serving full-profile traffic"
