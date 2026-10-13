#!/usr/bin/env bash
# twin_install.sh — the physics twin's SIM side, on the Thor.
#
# Clones the public NVlabs/GR00T-WholeBodyControl at the pinned commit (PIN_SHA,
# the same as scripts/install_gear_sonic.sh) into the Capra mirror's canonical
# path and builds its MuJoCo sim venv (.venv_sim):
# the two stages of scripts/install_gear_sonic.sh a sim-only host needs.
# Nothing here touches motion — no controller, no binary build, no DDS
# traffic. The twin's controller is the robot's own native SONIC, launched by
# a human in sim mode (loopback), exactly as on the real robot.
#
# Runs ON the Thor (aarch64; upstream's install_mujoco_sim.sh is arch-agnostic:
# uv, Python 3.10, gear_sonic[sim], unitree_sdk2_python). Idempotent — re-run
# to resume. Started detached by `just groot-twin-install`; follow with
# `just groot-twin-install-log`.
#
#   bash scripts/g1/twin_install.sh [clone] [simvenv] [verify]   (default: all)
# Env: CAPRA_ROOT  mirror root (default: the repo this script sits in)
#      TWIN_LOG    log file (default /tmp/twin-install.log)
set -euo pipefail

PIN_SHA=021df739f0b36e514399f0030e3a195683a46383   # == scripts/install_gear_sonic.sh
REPO_URL=https://github.com/NVlabs/GR00T-WholeBodyControl.git
CAPRA_ROOT="${CAPRA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DEST="$CAPRA_ROOT/backends/gear_sonic/GR00T-WholeBodyControl"
TWIN_LOG="${TWIN_LOG:-/tmp/twin-install.log}"
export PATH="$HOME/.local/bin:$PATH"     # uv lives there on the Thor

STAGES=("$@"); [ $# -eq 0 ] && STAGES=(clone simvenv verify)
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
say() { echo "[twin-install $(date +%H:%M:%S)] $*"; }
trap 'say "FAILED at stage ${STAGE:-?} (exit $?) — re-run to resume"' ERR

exec > >(tee -a "$TWIN_LOG") 2>&1
T0=$(date +%s)
say "host $(hostname) $(uname -m) · stages: ${STAGES[*]} · dest: $DEST"

# ── clone (pinned; LFS objects except motionbricks' big checkpoints) ─────────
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

# ── simvenv (upstream's own installer → .venv_sim) ───────────────────────────
if want simvenv; then
  STAGE=simvenv
  # cyclonedds (unitree_sdk2py's DDS binding) has no aarch64 wheel: it builds
  # against the C library. The Thor's is the one under /usr/local — the same
  # libddsc.so.0 the drive server's venv links, NOT ROS's copy (SONIC_NATIVE.md).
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

# ── verify (imports our sim_loop.py wrapper needs; no process started) ───────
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
