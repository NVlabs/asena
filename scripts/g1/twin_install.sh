#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

PIN_SHA=021df739f0b36e514399f0030e3a195683a46383
REPO_URL=https://github.com/NVlabs/GR00T-WholeBodyControl.git
ASENA_ROOT="${ASENA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DEST="$ASENA_ROOT/backends/gear_sonic/GR00T-WholeBodyControl"
TWIN_LOG="${TWIN_LOG:-/tmp/twin-install.log}"
export PATH="$HOME/.local/bin:$PATH"

STAGES=("$@"); [ $# -eq 0 ] && STAGES=(clone simvenv verify)
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
say() { echo "[twin-install $(date +%H:%M:%S)] $*"; }
trap 'say "FAILED at stage ${STAGE:-?} (exit $?) — re-run to resume"' ERR

exec > >(tee -a "$TWIN_LOG") 2>&1
T0=$(date +%s)
say "host $(hostname) $(uname -m) · stages: ${STAGES[*]} · dest: $DEST"

if want clone; then
  STAGE=clone
  command -v git-lfs >/dev/null || { say "git-lfs missing (sudo apt install git-lfs)"; exit 1; }
  mkdir -p "$(dirname "$DEST")"
  if [ -d "$DEST/.git" ]; then
    say "checkout exists — fetching the pin"
    git -C "$DEST" fetch origin "$PIN_SHA" 2>/dev/null || git -C "$DEST" fetch origin
  else
    say "cloning $REPO_URL (LFS smudge skipped; pulled selectively below)"
    GIT_LFS_SKIP_SMUDGE=1 git clone "$REPO_URL" "$DEST"
  fi
  git -C "$DEST" checkout --quiet "$PIN_SHA"
  git -C "$DEST" lfs install --local >/dev/null
  say "git lfs pull (excluding motionbricks/out/**)"
  git -C "$DEST" lfs pull --exclude="motionbricks/out/**"
  say "checked out $(git -C "$DEST" rev-parse --short HEAD) · $(du -sh "$DEST" | cut -f1)"
fi

if want simvenv; then
  STAGE=simvenv
  export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-/usr/local}"
  [ -f "$CYCLONEDDS_HOME/include/dds/dds.h" ] || \
    say "WARNING: no dds.h under $CYCLONEDDS_HOME — the cyclonedds build will fail; set CYCLONEDDS_HOME"
  PY="$DEST/.venv_sim/bin/python"
  if [ -x "$PY" ] && "$PY" -c "import gear_sonic, unitree_sdk2py" 2>/dev/null; then
    say ".venv_sim complete — skipping (delete it to rebuild)"
  elif [ -x "$PY" ]; then
    say ".venv_sim exists but incomplete — finishing gear_sonic[sim] + unitree_sdk2_python (CYCLONEDDS_HOME=$CYCLONEDDS_HOME)"
    (cd "$DEST" && uv pip install --python "$PY" -e "gear_sonic[sim]" \
                && uv pip install --python "$PY" -e external_dependencies/unitree_sdk2_python)
  else
    say "building .venv_sim via install_scripts/install_mujoco_sim.sh (CYCLONEDDS_HOME=$CYCLONEDDS_HOME)"
    (cd "$DEST" && bash install_scripts/install_mujoco_sim.sh)
  fi
fi

if want verify; then
  STAGE=verify
  PY="$DEST/.venv_sim/bin/python"
  [ -x "$PY" ] || { say "no .venv_sim — run the simvenv stage"; exit 1; }
  (cd "$DEST" && "$PY" - <<'PYEOF'
import importlib.util as u, sys
mods = ["mujoco", "unitree_sdk2py", "gear_sonic",
        "gear_sonic.scripts.run_sim_loop",
        "gear_sonic.utils.mujoco_sim.simulator_factory",
        "gear_sonic.data.robot_model.instantiation.g1"]
bad = [m for m in mods if u.find_spec(m) is None]
import mujoco
print(f"[twin-install] python {sys.version.split()[0]} · mujoco {mujoco.__version__}")
print("[twin-install] missing:", bad or "none")
sys.exit(1 if bad else 0)
PYEOF
  )
  [ -f "$DEST/check_environment.py" ] && (cd "$DEST" && "$PY" check_environment.py || true)
fi

say "DONE (${STAGES[*]}) in $(( $(date +%s) - T0 )) s · $(du -sh "$DEST" 2>/dev/null | cut -f1)"
