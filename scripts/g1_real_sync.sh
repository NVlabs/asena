#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

HOST="${ASENA_THOR_HOST:-thor}"
ROOT="${ASENA_ROOT:-${ASENA_HOME:-/home/unitree/asena}/asena}"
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
