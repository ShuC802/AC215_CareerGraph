#!/bin/sh
set -eu

# Keep preparation and app startup on the same named volumes.
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-careergraph-ms2}"

docker compose -f compose.yaml -f compose.local.yaml -f compose.rag.yaml "$@" \
  run --build --rm api python src/retrieval/retrieve.py prepare-rag
# nginx resolves the API address at startup; recreate both after rebuilding.
docker compose -f compose.yaml -f compose.local.yaml -f compose.rag.yaml "$@" \
  up -d --build --wait --wait-timeout 120 --force-recreate api frontend
