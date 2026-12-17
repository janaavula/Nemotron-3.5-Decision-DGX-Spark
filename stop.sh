#!/usr/bin/env bash
# Stop the server that ./start.sh started and free its memory.
set -euo pipefail
NAME=${NAME:-nemotron-decision}
if docker ps -a --format '{{.Names}}' | grep -qxF "$NAME"; then
  docker stop "$NAME" >/dev/null; docker rm "$NAME" >/dev/null; echo "Stopped and removed $NAME"
else
  echo "No container named $NAME: nothing to stop"
fi
