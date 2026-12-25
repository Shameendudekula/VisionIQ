#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -e .env ]; then python3 scripts/setup.py; fi
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build --wait --wait-timeout 240
