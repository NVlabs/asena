#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

PIN="0e35637c34cb0296658b744735f63c5fdbd4ca62"
REPO_URL="https://github.com/NVlabs/GR00T-WholeBodyControl.git"
SUBSET="decoupled_wbc/sim2mujoco/resources/robots/g1/**"
DEST="${ASENA_GROOT_CACHE:-$HOME/.asena/groot/GR00T-WholeBodyControl}"
ASENA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS_DEST="$ASENA_ROOT/backends/g1_mujoco/assets/robots/g1"

command -v git-lfs >/dev/null 2>&1 || {
  echo "[ERROR] git-lfs not found. Install it (e.g. conda install -c conda-forge git-lfs) and re-run."; exit 1; }

echo "[INFO] GR00T assets -> $DEST  (pinned $PIN)"
mkdir -p "$DEST"; cd "$DEST"
[ -d .git ] || { git init -q; git remote add origin "$REPO_URL"; }
git lfs install --local >/dev/null
GIT_LFS_SKIP_SMUDGE=1 git fetch --depth 1 origin "$PIN"
git checkout -q FETCH_HEAD

echo "[INFO] git lfs pull (g1 subset only) …"
git lfs pull --include="$SUBSET"

G1="$DEST/decoupled_wbc/sim2mujoco/resources/robots/g1"
for f in policy/GR00T-WholeBodyControl-Walk.onnx policy/GR00T-WholeBodyControl-Balance.onnx \
         g1_gear_wbc.yaml g1.xml meshes/pelvis.STL; do
  [ -s "$G1/$f" ] || { echo "[ERROR] missing asset: $f"; exit 1; }
done
head -c 40 "$G1/policy/GR00T-WholeBodyControl-Walk.onnx" | grep -q "git-lfs" && {
  echo "[ERROR] Walk.onnx is still an LFS pointer — 'git lfs pull' did not fetch it."; exit 1; } || true
echo "[OK] G1 assets fetched to cache: $G1"

echo "[INFO] installing assets -> backends/g1_mujoco/assets/robots/g1 …"
rm -rf "$ASSETS_DEST"; mkdir -p "$(dirname "$ASSETS_DEST")"
cp -rL "$G1" "$ASSETS_DEST"
head -c 40 "$ASSETS_DEST/policy/GR00T-WholeBodyControl-Walk.onnx" | grep -q "git-lfs" && {
  echo "[ERROR] installed Walk.onnx is an LFS pointer — fetch failed."; exit 1; } || true
echo "[OK] backend assets at: backends/g1_mujoco/assets/robots/g1"

MENAGERIE_DEST="$ASENA_ROOT/backends/g1_mujoco/assets/menagerie/unitree_g1"
if [ -s "$MENAGERIE_DEST/g1.xml" ]; then
  echo "[OK] Menagerie unitree_g1 already at: backends/g1_mujoco/assets/menagerie/unitree_g1 (skipping)"
else
  MENAGERIE_URL="https://github.com/google-deepmind/mujoco_menagerie.git"
  MENAGERIE_CACHE="${ASENA_MENAGERIE_CACHE:-$HOME/.asena/menagerie/mujoco_menagerie}"
  echo "[INFO] Menagerie unitree_g1 -> $MENAGERIE_CACHE (sparse checkout)"
  mkdir -p "$MENAGERIE_CACHE"; cd "$MENAGERIE_CACHE"
  [ -d .git ] || { git init -q; git remote add origin "$MENAGERIE_URL"; }
  git sparse-checkout init --cone >/dev/null 2>&1 || true
  git sparse-checkout set unitree_g1
  git fetch -q --depth 1 origin main
  git checkout -q FETCH_HEAD
  [ -s "$MENAGERIE_CACHE/unitree_g1/g1.xml" ] || { echo "[ERROR] Menagerie unitree_g1/g1.xml missing after the sparse checkout"; exit 1; }
  mkdir -p "$(dirname "$MENAGERIE_DEST")"
  cp -rL "$MENAGERIE_CACHE/unitree_g1" "$MENAGERIE_DEST"
  echo "[OK] Menagerie model at: backends/g1_mujoco/assets/menagerie/unitree_g1"
fi
cd "$ASENA_ROOT"

cat <<EOF

[done] G1 models installed (no runtime dependency on either checkout):
  GR00T assets:    backends/g1_mujoco/assets/robots/g1            (gitignored)
  Menagerie model: backends/g1_mujoco/assets/menagerie/unitree_g1 (gitignored)
  next:  uv run python -m asena.device.robot_model --check   (the validator's model)
         just groot-sync-model                                (ship it to the Thor)
  (the caches at $DEST and ${ASENA_MENAGERIE_CACHE:-$HOME/.asena/menagerie/mujoco_menagerie} can be deleted.)
EOF
