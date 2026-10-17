#!/usr/bin/env bash
# grasp_sync.sh — the grasp lane's weights and the GraspGenX clone, Mac -> Thor.
#
# They live outside the repo tree (~/.asena/weights, ~/.asena/src), so no groot-sync-* recipe
# carries them, and the Thor has no Hugging Face token to fetch them itself. Called by
# `just groot-grasp-sync`. The rsyncs are here and not in the recipe because the recipe guard in
# tests/test_refs.py lets a recipe push only named subtrees of the repo to the robot, and these
# are not repo files. They land under the Thor's ~/.asena/, never inside the mirror.
#
#   bash scripts/g1/grasp_sync.sh                # to $ASENA_THOR_HOST (default thor)
#   bash scripts/g1/grasp_sync.sh --local DIR    # rehearsal: DIR stands in for the Thor's home; no ssh
#
#   ~/.asena/weights/              SAM (sam2.1_b.pt, sam2.1_l.pt, sam3.pt once you have it) and
#                                  graspgenx/: the two checkpoints, the built-in grippers, the
#                                  aarch64 wheels, our gripper description. No .git directories.
#   ~/.asena/src/GraspGenX/        the clone as upstream ships it: no .git, no ext/ (links into
#                                  this Mac's paths; the installer makes the Thor's), no venv, no
#                                  assets/x_grippers/ (written here by a check; the installer writes
#                                  the description under weights/graspgenx/custom_grippers/)
#   ~/.asena/src/graspgenx_tools/  ggx_infer_npz.py, ggx_wire_client.py and the example clouds
#
# About 2.8 GB the first time (the two GraspGenX checkpoints are 1.7 GB), seconds after that.
# Never --delete. It ends by comparing the sha256 of every weight file on the two machines: a
# transfer that was cut short leaves a file with the right name.
#
# Rehearse it on the Mac first with --local: the same rsyncs, into a local directory.
set -euo pipefail

HOST="${ASENA_THOR_HOST:-thor}"
WEIGHTS="${ASENA_WEIGHTS:-$HOME/.asena/weights}"
SRC="${ASENA_SRC:-$HOME/.asena/src}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# fail fast on a flapping link, as the recipes' sshq does
SSH="ssh -o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=2"

LOCAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --local) LOCAL="${2:?--local takes a directory}"; shift 2 ;;
    -h | --help) sed -n '2,27p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say() { echo "[grasp-sync] $*"; }
if [ -n "$LOCAL" ]; then
  mkdir -p "$LOCAL"
  LOCAL="$(cd "$LOCAL" && pwd)"
  WHERE="$LOCAL (a local stand-in for the Thor's home)"
  dest() { echo "$LOCAL/$1"; }
  on_dest() { (cd "$LOCAL" && bash -c "$1"); }
  push() { rsync -a --partial "$@"; }
else
  WHERE="$HOST"
  dest() { echo "$HOST:$1"; } # relative to the Thor's home
  on_dest() { $SSH "$HOST" "$1"; }
  push() { rsync -a --partial -e "$SSH" "$@"; }
fi

# ── what must be on this Mac ──
missing=0
for f in "$WEIGHTS/sam2.1_b.pt" \
  "$WEIGHTS/graspgenx/graspgenx_checkpoints/release/gen/epoch_736.pth" \
  "$WEIGHTS/graspgenx/graspgenx_checkpoints/release/dis/epoch_1056.pth" \
  "$SRC/GraspGenX/graspgenx/__init__.py"; do
  if [ ! -f "$f" ]; then
    say "*** missing on this Mac: $f"
    missing=1
  fi
done
[ "$missing" = 0 ] || { say "nothing sent (docs/GRASP_PERCEPTION.md §2 says where each came from)"; exit 1; }
ls "$WEIGHTS"/graspgenx/wheelhouse_linux_aarch64_cp312/*.whl >/dev/null 2>&1 ||
  say "NOTE: no aarch64 wheelhouse under $WEIGHTS/graspgenx: the installer will stop at its wheels (PyPI only with GRASP_ALLOW_PYPI=1 on the Thor)"
[ -f "$WEIGHTS/sam3.pt" ] ||
  say "NOTE: no sam3.pt here (gated on Hugging Face; docs/GRASP_PERCEPTION.md §6): SAM 2.1 only"

# our gripper description, from this checkout's generator, so the copy that travels is current
if command -v uv >/dev/null 2>&1 && [ -f "$REPO/backends/g1_real/grasp/yam_graspgenx.py" ]; then
  (cd "$REPO" && uv run --no-sync python backends/g1_real/grasp/yam_graspgenx.py \
    --out "$WEIGHTS/graspgenx/custom_grippers" | sed -n '1p;3p') ||
    say "NOTE: yam_graspgenx.py did not run here; the installer writes the description on the Thor"
fi

say "to $WHERE"
on_dest 'mkdir -p .asena/weights .asena/src/GraspGenX .asena/src/graspgenx_tools && df -h . | tail -1' |
  sed 's/^/[grasp-sync]   disk there: /'

say "1/4 the model files (.pt, .pth), with progress"
push --progress --prune-empty-dirs --exclude .git --include '*/' --include '*.pt' --include '*.pth' \
  --exclude '*' "$WEIGHTS/" "$(dest .asena/weights/)"

say "2/4 the rest of ~/.asena/weights (gripper descriptions, wheels, configs)"
push --exclude .git --exclude __pycache__ --exclude .DS_Store "$WEIGHTS/" "$(dest .asena/weights/)"

say "3/4 the GraspGenX clone"
push --exclude .git --exclude /ext --exclude .venv --exclude __pycache__ --exclude '*.egg-info' \
  --exclude /assets/x_grippers --exclude .DS_Store "$SRC/GraspGenX/" "$(dest .asena/src/GraspGenX/)"

say "4/4 the tools beside it"
if [ -d "$SRC/graspgenx_tools" ]; then
  push --exclude __pycache__ --exclude .DS_Store "$SRC/graspgenx_tools/" "$(dest .asena/src/graspgenx_tools/)"
else
  say "   no $SRC/graspgenx_tools on this Mac: skipped"
fi

# every model file of THIS Mac, by its sha256, against the same path over there. Files that exist
# only on the Thor are not ours to judge (nothing is ever deleted).
say "checksums of the model files, both machines"
names="$(cd "$WEIGHTS" && find . -type f \( -name '*.pt' -o -name '*.pth' \) -not -path '*/.git/*' | LC_ALL=C sort)"
sums_here() { (cd "$WEIGHTS" && echo "$names" | xargs shasum -a 256); }
sums_there() { echo "$names" | on_dest 'cd .asena/weights && xargs sha256sum' 2>&1 || true; }
here="$(sums_here)"
there="$(sums_there)"
if [ "$here" != "$there" ]; then
  # same size and time but other bytes: rsync skipped it. Send the model files again, comparing
  # contents instead of size and time (-I), once.
  say "the copies differ: sending the model files again, ignoring size and time"
  push -I --prune-empty-dirs --exclude .git --include '*/' --include '*.pt' --include '*.pth' \
    --exclude '*' "$WEIGHTS/" "$(dest .asena/weights/)"
  there="$(sums_there)"
fi
echo "$here" | sed 's/^/[grasp-sync]   /'
if [ "$here" != "$there" ]; then
  say "*** the copies still differ. There:"
  echo "$there" | sed 's/^/[grasp-sync]   /'
  say "*** do not run the installer on these: look at the disk over there (df), then run this again"
  exit 1
fi
say "identical on both machines. Next: just groot-grasp-install"
