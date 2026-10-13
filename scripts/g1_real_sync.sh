#!/usr/bin/env bash
# Sync backends/g1_real/ (and optionally a wheels dir) to the Thor.
# No --delete by design: the robot-side venv/wheels/out live inside the
# destination dir, and must survive a sync.
#
# Usage: scripts/g1_real_sync.sh [wheels_dir]
#   CAPRA_THOR_HOST  the ssh host alias of the Thor (default: thor)
#   CAPRA_ROOT       the robot-side repo root; backends/g1_real is appended to it
#                    (default: $CAPRA_HOME/Capra, with CAPRA_HOME=/home/unitree/capra)
#   `just groot-sync` is the recipe that calls this with both set.
set -euo pipefail

HOST="${CAPRA_THOR_HOST:-thor}"
ROOT="${CAPRA_ROOT:-${CAPRA_HOME:-/home/unitree/capra}/Capra}"
DEST="$ROOT/backends/g1_real"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHEELS="${1:-}"

ssh "$HOST" "mkdir -p $DEST"
rsync -av --exclude __pycache__ \
    "$REPO_ROOT/backends/g1_real/" "$HOST:$DEST/"
if [ -n "$WHEELS" ]; then
    rsync -av "$WHEELS/" "$HOST:$DEST/wheels/"
fi
echo "[g1-sync] synced backends/g1_real/ -> $HOST:$DEST"
