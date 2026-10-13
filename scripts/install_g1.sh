#!/usr/bin/env bash
# install_g1.sh — fetch the G1 MuJoCo models.
#
# Two model sets, both installed INTO THE BACKEND at backends/g1_mujoco/assets/
# (gitignored), so nothing at run time depends on an external checkout:
#   1. the public GR00T-WholeBodyControl G1 *assets* (Walk/Balance ONNX + G1
#      MuJoCo model + meshes + g1_gear_wbc.yaml) at a pinned commit, into
#      assets/robots/g1 — the URDF the head-camera calibration FK reads
#      (backends/g1_real/head_calib/fk.py);
#   2. MuJoCo Menagerie's unitree_g1, into assets/menagerie/unitree_g1 — the
#      model capra/device/robot_model.py (the upper-body validator) and the
#      physics twin's scene (`just groot-sync-model`) are built on.
#
# GR00T and Menagerie are build-time asset SOURCES only: this clones each to a
# cache, copies the subset in, and is done with it. No venv is built here — the
# facade and the twin run in their own environments (backends/g1_real/venv on
# the Thor, GR00T's .venv_sim for the twin).
#
# Usage:   bash scripts/install_g1.sh          (run from repo root)
# Env:     CAPRA_GROOT_CACHE      where to clone GR00T for fetching (default: ~/.capra/groot/GR00T-WholeBodyControl)
#          CAPRA_MENAGERIE_CACHE  where to clone Menagerie (default: ~/.capra/menagerie/mujoco_menagerie)
set -euo pipefail

PIN="0e35637c34cb0296658b744735f63c5fdbd4ca62"
REPO_URL="https://github.com/NVlabs/GR00T-WholeBodyControl.git"
SUBSET="decoupled_wbc/sim2mujoco/resources/robots/g1/**"
DEST="${CAPRA_GROOT_CACHE:-$HOME/.capra/groot/GR00T-WholeBodyControl}"
CAPRA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS_DEST="$CAPRA_ROOT/backends/g1_mujoco/assets/robots/g1"

command -v git-lfs >/dev/null 2>&1 || {
  echo "[ERROR] git-lfs not found. Install it (e.g. conda install -c conda-forge git-lfs) and re-run."; exit 1; }

# ── 1. fetch only the pinned commit, LFS-smudge skipped (pointers) ────────────
echo "[INFO] GR00T assets -> $DEST  (pinned $PIN)"
mkdir -p "$DEST"; cd "$DEST"
[ -d .git ] || { git init -q; git remote add origin "$REPO_URL"; }
git lfs install --local >/dev/null
GIT_LFS_SKIP_SMUDGE=1 git fetch --depth 1 origin "$PIN"
git checkout -q FETCH_HEAD

# ── 2. pull ONLY the g1 asset subset via LFS (not the whole multi-GB store) ───
echo "[INFO] git lfs pull (g1 subset only) …"
git lfs pull --include="$SUBSET"

# ── 3. verify real binaries (not LFS pointers) ───────────────────────────────
G1="$DEST/decoupled_wbc/sim2mujoco/resources/robots/g1"
for f in policy/GR00T-WholeBodyControl-Walk.onnx policy/GR00T-WholeBodyControl-Balance.onnx \
         g1_gear_wbc.yaml g1.xml meshes/pelvis.STL; do
  [ -s "$G1/$f" ] || { echo "[ERROR] missing asset: $f"; exit 1; }
done
head -c 40 "$G1/policy/GR00T-WholeBodyControl-Walk.onnx" | grep -q "git-lfs" && {
  echo "[ERROR] Walk.onnx is still an LFS pointer — 'git lfs pull' did not fetch it."; exit 1; } || true
echo "[OK] G1 assets fetched to cache: $G1"

# ── 4. copy the g1 asset subset INTO the backend (self-contained, gitignored) ─
echo "[INFO] installing assets -> backends/g1_mujoco/assets/robots/g1 …"
rm -rf "$ASSETS_DEST"; mkdir -p "$(dirname "$ASSETS_DEST")"
cp -rL "$G1" "$ASSETS_DEST"   # -L: materialise any LFS symlinks as real files
head -c 40 "$ASSETS_DEST/policy/GR00T-WholeBodyControl-Walk.onnx" | grep -q "git-lfs" && {
  echo "[ERROR] installed Walk.onnx is an LFS pointer — fetch failed."; exit 1; } || true
echo "[OK] backend assets at: backends/g1_mujoco/assets/robots/g1"

# ── 5. MuJoCo Menagerie unitree_g1 (sparse checkout; skipped if present) ─────
MENAGERIE_DEST="$CAPRA_ROOT/backends/g1_mujoco/assets/menagerie/unitree_g1"
if [ -s "$MENAGERIE_DEST/g1.xml" ]; then
  echo "[OK] Menagerie unitree_g1 already at: backends/g1_mujoco/assets/menagerie/unitree_g1 (skipping)"
else
  MENAGERIE_URL="https://github.com/google-deepmind/mujoco_menagerie.git"
  MENAGERIE_CACHE="${CAPRA_MENAGERIE_CACHE:-$HOME/.capra/menagerie/mujoco_menagerie}"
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
cd "$CAPRA_ROOT"

cat <<EOF

[done] G1 models installed (no runtime dependency on either checkout):
  GR00T assets:    backends/g1_mujoco/assets/robots/g1            (gitignored)
  Menagerie model: backends/g1_mujoco/assets/menagerie/unitree_g1 (gitignored)
  next:  uv run python -m capra.device.robot_model --check   (the validator's model)
         just groot-sync-model                                (ship it to the Thor)
  (the caches at $DEST and ${CAPRA_MENAGERIE_CACHE:-$HOME/.capra/menagerie/mujoco_menagerie} can be deleted.)
EOF
