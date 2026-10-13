#!/usr/bin/env bash
# install_grasp_thor.sh — SAM (a point or a box -> the object's mask) and GraspGenX (the object's
# points -> 6-DOF grasps for the YAM gripper) on the Thor: the two models of the grasp perception
# lane (the runbook is docs/GRASP_PERCEPTION.md).
#
# Runs ON the Thor as the operator (unitree). No sudo, and nothing here commands the robot.
# Started by `just groot-grasp-install`, after `just groot-grasp-sync` has copied the weights and
# the GraspGenX clone. Run it again whenever you like: every step looks before it acts, and a
# stage that fails names the step it failed at and what the lane does without it.
#
#   bash scripts/g1/install_grasp_thor.sh                  # stages sam sam3 ggx smoke, then the summary
#   bash scripts/g1/install_grasp_thor.sh ggx smoke        # only these stages
#   bash scripts/g1/install_grasp_thor.sh check            # READ-ONLY: both smoke tests, installs nothing
#   bash scripts/g1/install_grasp_thor.sh check --quick    # READ-ONLY: files and imports only (seconds)
#
#   sam    the SAM 2.1 weights where segment.py looks (~/.capra/weights), their size and sha256,
#          then backends/g1_real/grasp/selftest.py in the runtime venv: load, encode and prompt times
#   sam3   SAM 3 (text prompts), if its gated checkpoint has been put there; else how to get it
#   ggx    a venv of its own for GraspGenX (.venv_graspgenx, made with uv) that borrows
#          the runtime venv's torch, the wheels that venv lacks, the checkpoints, and the YAM gripper
#          description written by backends/g1_real/grasp/yam_graspgenx.py
#   smoke  GraspGenX on the GPU: a synthetic 12 x 4 x 2 cm box -> grasps, timed cold and warm
#
# Measured on the Thor: every stage passes in about a minute. SAM 2.1 (sam2.1_b.pt) on cuda:0
# encodes in 0.22 s and answers a prompt in 9 ms; GraspGenX on CUDA (torch 2.12.0+cu130) takes
# 1.14 s for its first pass and 0.44 s warm, with 1005 of 3008 proposals at 0.7 or more (the
# Mac's CPU: 1002). The script also runs on the Mac (bash 3.2) against stand-in venvs, as a
# rehearsal. docs/GRASP_PERCEPTION.md §2 is the procedure.
#
# ASSUMPTIONS — each is checked where a check is possible, and a broken one is named in the
# failure line.
#   A1  The host is the Thor: aarch64, Ubuntu 24.04 (glibc 2.39), user unitree.
#   A2  The runtime venv (CAPRA_PY, default $CAPRA_HOME/.venv) exists with Python 3.12, torch
#       2.12.0+cu130 (CUDA usable from a plain ssh shell), torchvision 0.27, ultralytics 8.4.120,
#       OpenCV, numpy. Six stack units run from it, so THIS SCRIPT NEVER WRITES INTO IT: what
#       SAM 3 would add to it is printed as two commands for a person to run.
#   A3  The mirror of the repo carries backends/g1_real/grasp/ (`just groot-sync`) and
#       capra/sensors/ (`just groot-sync-capra`). The mirror is found from this file's own path.
#   A4  `just groot-grasp-sync` has copied ~/.capra/weights/ (sam2.1_b.pt, sam2.1_l.pt, and
#       graspgenx/{graspgenx_checkpoints/release, gripper_descriptions, custom_grippers,
#       wheelhouse_linux_aarch64_cp312}) and ~/.capra/src/GraspGenX (no .git, no ext/).
#   A5  uv is on the Thor in ~/.local/bin (scripts/g1/twin_install.sh assumes the same). Without
#       it `python -m venv` and pip are tried.
#   A6  The wheels of the wheelhouse install on the Thor: cp312, manylinux aarch64 (glibc >= 2.28).
#       No wheelhouse -> the stage stops; PyPI is used only when GRASP_ALLOW_PYPI=1 says so.
#   A7  The base venv provides pillow, pyyaml, tqdm, safetensors, huggingface-hub >= 0.34,
#       requests, regex, filelock and packaging (transformers 4.57.6 requires them). They are
#       regular installs there: a package the base venv holds as an editable install is not seen
#       through the overlay. scipy is NOT assumed: ultralytics 8.4.120 no longer pulls it in, so
#       the wheelhouse carries it (1.18.1 for numpy 2.x, 1.15.3 for numpy 1.x) for when it is absent.
#   A8  GraspGenX's code runs on torch 2.12 with CUDA 13 on this GPU. It runs on the Mac on torch
#       2.6.0 and 2.12.0, CPU builds, with the same statistics as on the Thor's GPU; a new torch
#       or GPU can change its fp16 attention path and int64 hashing. Stage smoke compares its
#       counts with the Mac's.
#   A9  Nothing here listens on a port. If you start GraspGenX's server, pass --port 5791: its
#       default, 5556, is the SONIC planner port on the Thor (drive_server.py --sonic-port 5556).
#
# PINS NOT HONOURED, on purpose. GraspGenX's pyproject.toml pins torch>=2.1,<2.7,
# torchvision<0.22, numpy==1.26.4, diffusers==0.11.1, huggingface-hub==0.25.2 and timm==1.0.15.
# No torch below 2.7 exists for CUDA 13 on aarch64 (upstream's own comment ties the cap to their
# workstation's driver, not to the code), and diffusers 0.11.1 does not import on Python 3.12.
# So GraspGenX is NOT pip-installed: its source tree and the base venv's site-packages are put on
# the new venv's path by one .pth file, no resolver ever reads those pins, and what the base venv
# lacks is added with --no-deps (diffusers 0.35.2, timm 1.0.30, ...). Stage ggx prints the pins it
# found beside the versions it runs on, and leaves the same text in <venv>/CAPRA_OVERLAY.txt.
#
# Env: CAPRA_ROOT (the mirror), CAPRA_WEIGHTS (as segment.py), CAPRA_HOME (~/capra: holds the
#      runtime venv .venv and the GraspGenX venv .venv_graspgenx), CAPRA_PY (the runtime venv's
#      python, the base venv here), GRASP_GGX_VENV, GRASP_GGX_SRC, GRASP_WHEELHOUSE, GRASP_SAM_PY;
#      GRASP_ALLOW_PYPI=1 lets stage ggx fetch from PyPI when there is no wheelhouse (never by
#      itself); GRASP_ALLOW_CPU=1 lets the smoke tests run without CUDA (a rehearsal off the Thor).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"     # uv lives there on the Thor; a plain ssh shell lacks it

abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
CAPRA_ROOT="$(abspath "${CAPRA_ROOT:-$(cd "$HERE/../.." && pwd)}")"
CAPRA_HOME="$(abspath "${CAPRA_HOME:-$HOME/capra}")"
BASE_PY="$(abspath "${CAPRA_PY:-$CAPRA_HOME/.venv/bin/python}")" # the runtime venv's python
BASE_VENV="$(dirname "$(dirname "$BASE_PY")")"                     # read-only here (A2)
GGX_VENV="$(abspath "${GRASP_GGX_VENV:-$CAPRA_HOME/.venv_graspgenx}")" # made by stage ggx
WEIGHTS="$(abspath "${CAPRA_WEIGHTS:-$HOME/.capra/weights}")"          # the variable segment.py reads
GGX_SRC="$(abspath "${GRASP_GGX_SRC:-$HOME/.capra/src/GraspGenX}")"
GGX_WEIGHTS="$WEIGHTS/graspgenx"
WHEELHOUSE="$(abspath "${GRASP_WHEELHOUSE:-$GGX_WEIGHTS/wheelhouse_linux_aarch64_cp312}")"
ASSETS="$GGX_WEIGHTS/custom_grippers" # yam_graspgenx.py --out
SAM_PY="$(abspath "${GRASP_SAM_PY:-$BASE_PY}")"
GGX_PY="$GGX_VENV/bin/python"
GRASP_DIR="$CAPRA_ROOT/backends/g1_real/grasp"
GGX_PORT=5791
ALLOW_CPU="${GRASP_ALLOW_CPU:-0}"
DOC="docs/GRASP_PERCEPTION.md"
# ultralytics probes the network at import and pip-installs what it misses: neither, here
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
# an import must not even leave a .pyc in the base venv (or in the mirror)
export PYTHONDONTWRITEBYTECODE=1
ALLOW_PYPI="${GRASP_ALLOW_PYPI:-0}"

READONLY=0
QUICK=0
STAGES=()
for arg in "$@"; do
  case "$arg" in
    check) READONLY=1 ;;
    --quick | quick) QUICK=1 ;;
    sam | sam3 | ggx | smoke) STAGES+=("$arg") ;;
    -h | --help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $arg (stages: sam sam3 ggx smoke; or: check [--quick])" >&2; exit 2 ;;
  esac
done
if [ "$READONLY" = 1 ]; then
  [ ${#STAGES[@]} -eq 0 ] || { echo "check takes no stage names" >&2; exit 2; }
  STAGES=(sam sam3 smoke)
elif [ "$QUICK" = 1 ]; then
  echo "--quick goes with check" >&2; exit 2
elif [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(sam sam3 ggx smoke)
fi

RUN="$(mktemp -d "${TMPDIR:-/tmp}/grasp-install.XXXXXX")"   # this run's logs and status notes
STAGE="(start)"
STEP="(start)"
REPORTED=0
MODE=""
[ "$READONLY" = 0 ] || MODE=" · READ-ONLY"
[ "$QUICK" = 0 ] || MODE="$MODE · quick"

# ───────────────────────────── small tools ─────────────────────────────────
say() { echo "[grasp $(date +%H:%M:%S)] $*"; }
step() { STEP="$1"; say "── $STAGE · $1"; }
have() { command -v "$1" >/dev/null 2>&1; }
fsize() { stat -L -c%s "$1" 2>/dev/null || stat -L -f%z "$1"; }
sha256_of() {
  if have sha256sum; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# the summary line of one model: note <sam21|sam3|ggx> <state> <detail>
note() { printf '%s|%s\n' "$2" "$3" > "$RUN/status.$1"; }
note_key() {
  case "$1" in sam) echo sam21 ;; sam3) echo sam3 ;; *) echo ggx ;; esac
}

fallback_line() {
  case "$1" in
    sam) echo "SAM is not usable on the Thor: run it on the Mac against the robot (\`just groot-token-pull\`, then locate.py --live http://192.168.123.166:5580 — $DOC §4)" ;;
    sam3) echo "prompt SAM 2.1 with a point or a box; it needs none of this (text prompts stay off)" ;;
    *) echo "GraspGenX is not usable on the Thor: the pipeline will use the geometric candidates (by itself when GraspGenX does not answer; where it answers although this stage failed, plan with --generator geometric)" ;;
  esac
}

# A stage ends in one of two ways when something is wrong: die (a check of ours failed: the reason
# in words) or errexit (a command failed: the stage's EXIT trap names it). Either way the report
# is printed once, by report_failure.
report_failure() {
  REPORTED=1
  echo
  say "*** FAILED · stage '$STAGE' · step: $STEP"
  say "    $1"
  say "    fallback: $(fallback_line "$STAGE")"
  say "    re-run:   bash $SELF $STAGE     (every step looks before it acts)"
  note "$(note_key "$STAGE")" "NOT usable" "$STAGE · $STEP: ${1:0:150}"
}
die() {
  report_failure "$*"
  exit 1
}
on_exit() { # <status> <the command that was running>
  local cmd="${2%%$'\n'*}" # its first line: a heredoc's body is not the news
  if [ "$1" -ne 0 ] && [ "$REPORTED" = 0 ]; then
    report_failure "\`${cmd:0:120}\` exited $1 (its own message, if any, is just above)"
  fi
}

# name -> "bytes sha256": the four files as measured on the Mac, and sam3.pt as Hugging Face
# lists it (facebook/sam3 @ 3c879f3: a published listing, not a file measured here). "" for any
# other file.
known() {
  case "$1" in
    sam2.1_b.pt) echo "161935802 f1a9cf2dd69d84bb463b5ad98246d03e2d47a130a9295db0ec967e6cd95e2e47" ;;
    sam2.1_l.pt) echo "449239354 ab7e1ac9cb9f6eb3bcf197ece044f06a707ec49129361a2b47e93e1db6989efd" ;;
    epoch_736.pth) echo "1210918342 8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44" ;;
    epoch_1056.pth) echo "483889478 cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e" ;;
    sam3.pt) echo "3450062241 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e" ;;
    *) echo "" ;;
  esac
}

# verify_known <file>: its size, and (unless --quick) its sha256, against the reference above. A
# file rsync was cut off in the middle of has the right name and the wrong size. sam3.pt's
# reference is a published listing, not a file we held: a difference there is said, not fatal.
verify_known() {
  local f="$1" name want size sum
  name="$(basename "$f")"
  want="$(known "$name")"
  size="$(fsize "$f")"
  if [ -z "$want" ]; then
    say "   $name: $size bytes (no reference to compare with)"
    return 0
  fi
  if [ "$size" != "${want%% *}" ]; then
    if [ "$name" = sam3.pt ]; then
      say "   *** sam3.pt is $size bytes; Hugging Face listed ${want%% *}: cut short, or a newer file"
      return 0
    fi
    die "$f is $size bytes, the Mac's copy is ${want%% *}: a transfer cut short? On the Mac: just groot-grasp-sync"
  fi
  if [ "$QUICK" = 1 ]; then
    say "   $name: $size bytes, as expected (sha256 skipped: --quick)"
    return 0
  fi
  sum="$(sha256_of "$f")"
  if [ "$sum" != "${want##* }" ]; then
    if [ "$name" = sam3.pt ]; then
      say "   *** sam3.pt has sha256 ${sum:0:12}…, Hugging Face listed ${want##* } (first 12: 9999e2341cee)"
      return 0
    fi
    die "$f has sha256 $sum, the Mac's copy ${want##* }: on the Mac run just groot-grasp-sync again"
  fi
  say "   $name: $size bytes, sha256 ${sum:0:12}… as expected"
}

# place_weight <name> <required|optional>: the file in $WEIGHTS, or linked there from where it
# was found. Read-only runs only look.
place_weight() {
  local name="$1" need="$2" f="$WEIGHTS/$1" c
  if [ -f "$f" ]; then
    return 0
  fi
  if [ -L "$f" ]; then
    die "$f is a link to a file that is not there: $(readlink "$f")"
  fi
  if [ "$READONLY" = 0 ]; then
    for c in "$CAPRA_HOME/weights/$name" "$CAPRA_HOME/checkpoints/$name" "$CAPRA_HOME/$name" \
      "$CAPRA_ROOT/$name" "$HOME/Downloads/$name" "$HOME/$name"; do
      if [ -f "$c" ]; then
        mkdir -p "$WEIGHTS"
        ln -s "$c" "$f"
        say "   $name: found at $c, linked into $WEIGHTS"
        return 0
      fi
    done
  fi
  if [ "$need" = required ]; then
    die "$name is not in $WEIGHTS: on the Mac run \`just groot-grasp-sync\` (it copies ~/.capra/weights/)"
  fi
  return 1
}

# run_selftest <model> <log>: backends/g1_real/grasp/selftest.py, its output shown as it comes
run_selftest() {
  local model="$1" log="$2" rc=0
  (cd "$CAPRA_ROOT" && "$SAM_PY" -u backends/g1_real/grasp/selftest.py --model "$WEIGHTS/$model") 2>&1 |
    tee "$log" || rc=$?
  return "$rc"
}

# ───────────────────────────── stage: sam ───────────────────────────────────
stage_sam() {
  local log dev times rc=0

  step "the venv SAM runs in (A2; never written to): $SAM_PY"
  [ -x "$SAM_PY" ] || die "no python at $SAM_PY (assumption A2)"
  "$SAM_PY" - "$ALLOW_CPU" <<'PY'
import importlib
import sys

print(f"   python {sys.version.split()[0]}")
bad = []
for name in ("numpy", "cv2", "torch", "torchvision", "ultralytics"):
    try:
        mod = importlib.import_module(name)
        print(f"   {name} {getattr(mod, '__version__', '?')}")
    except Exception as exc:  # noqa: BLE001 - any import failure is the finding
        bad.append(name)
        print(f"   {name}: DOES NOT IMPORT ({type(exc).__name__}: {exc})")
if bad:
    sys.exit("this venv cannot run segment.py: " + ", ".join(bad) + " missing (assumption A2)")
import torch

if torch.cuda.is_available():
    print(f"   cuda: {torch.cuda.get_device_name(0)}")
elif sys.argv[1] == "1":
    print("   cuda: none (GRASP_ALLOW_CPU=1: a rehearsal off the Thor)")
else:
    print("   *** cuda: NONE. SAM will run on the CPU here, seconds per frame (assumption A2)")
PY

  step "the grasp code in the mirror: $CAPRA_ROOT"
  local f
  for f in backends/g1_real/grasp/segment.py backends/g1_real/grasp/points.py \
    backends/g1_real/grasp/selftest.py capra/sensors/oak_geometry.py; do
    [ -f "$CAPRA_ROOT/$f" ] || die "$CAPRA_ROOT/$f is missing: on the Mac run \`just groot-sync\` (backends/g1_real/) and \`just groot-sync-capra\` (capra/)"
  done
  say "   segment.py, points.py, selftest.py, capra/sensors/oak_geometry.py: there"

  step "the weights where segment.py looks: $WEIGHTS"
  place_weight sam2.1_b.pt required
  verify_known "$WEIGHTS/sam2.1_b.pt"
  if place_weight sam2.1_l.pt optional; then
    verify_known "$WEIGHTS/sam2.1_l.pt"
  else
    say "   sam2.1_l.pt: not here (optional: sam2.1_b.pt is the one to use, 2.5 times faster)"
  fi

  if [ "$QUICK" = 1 ]; then
    note sam21 "present" "sam2.1_b.pt and the imports are there; not exercised (--quick)"
    return 0
  fi

  step "does importing ultralytics wait on the network? (locate.py does not set YOLO_OFFLINE)"
  env -u YOLO_OFFLINE "$SAM_PY" -c '
import time
t0 = time.time()
import ultralytics  # noqa: F401
dt = time.time() - t0
print(f"   import ultralytics, as locate.py does it: {dt:.1f} s")
if dt > 8:
    print("   *** slow: it probes the network at import. In the shell that runs locate.py:")
    print("       export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false")'

  step "SAM 2.1 on this machine: selftest.py (a painted desk through the real pipeline)"
  log="$RUN/selftest_sam21.log"
  run_selftest sam2.1_b.pt "$log" || rc=$?
  [ "$rc" -eq 0 ] || die "selftest.py --model sam2.1_b.pt exited $rc: its output is above (kept in $log)"
  dev="$(sed -n '/^ *loaded .* on /{s/^ *loaded .* on \([^ ]*\) in .*/\1/p;q;}' "$log" || true)"
  times="$(sed -n '/second encode:/{s/.*second encode: \([0-9.]*\) s, then \([0-9]*\) ms per prompt.*/encode \1 s · \2 ms per prompt/p;q;}' "$log" || true)"
  case "$dev" in
    cuda*) note sam21 "usable" "sam2.1_b.pt on $dev · ${times:-times: see the log}" ;;
    *)
      if [ "$ALLOW_CPU" = 1 ]; then
        note sam21 "usable" "sam2.1_b.pt on ${dev:-?} (rehearsal) · ${times:-times: see the log}"
      else
        note sam21 "usable, SLOW" "sam2.1_b.pt runs on '${dev:-?}', not on the GPU · ${times:-}"
      fi
      ;;
  esac
}

# ───────────────────────────── stage: sam3 ──────────────────────────────────
stage_sam3() {
  local log missing rc=0 find_links=""

  step "the checkpoint (gated: https://huggingface.co/facebook/sam3)"
  if ! place_weight sam3.pt optional; then
    say "   no sam3.pt in $WEIGHTS. Ultralytics never downloads it and Meta approves access by hand:"
    say "     1. signed in on Hugging Face, request access on https://huggingface.co/facebook/sam3"
    say "     2. once approved, on the Mac: download sam3.pt to ~/.capra/weights/sam3.pt"
    say "     3. just groot-grasp-sync && just groot-grasp-install sam3"
    note sam3 "not installed" "no sam3.pt (gated checkpoint): $DOC §6"
    return 0
  fi
  verify_known "$WEIGHTS/sam3.pt"

  step "what SAM 3 needs beyond SAM 2.1: timm and ultralytics' CLIP fork"
  missing="$("$SAM_PY" -c '
import importlib
missing = []
for name in ("timm", "clip"):
    try:
        importlib.import_module(name)
    except Exception:
        missing.append(name)
print(" ".join(missing))')"
  if [ -n "$missing" ]; then
    if ls "$WHEELHOUSE"/timm-*.whl >/dev/null 2>&1; then
      find_links=" --no-index --find-links $WHEELHOUSE"
    fi
    say "   $SAM_PY lacks: $missing"
    say "   This script does not write into that venv (A2). To add them, additively, by hand:"
    say "     uv pip install --python $SAM_PY --no-deps$find_links timm==1.0.30"
    say "     uv pip install --python $SAM_PY --no-deps ftfy wcwidth git+https://github.com/ultralytics/CLIP.git   # needs internet"
    die "sam3.pt is here but the venv lacks: $missing (the two commands above; then run this stage again)"
  fi
  say "   timm and clip import"

  if [ "$QUICK" = 1 ]; then
    note sam3 "present" "sam3.pt, timm and clip are there; not exercised (--quick)"
    return 0
  fi

  step "SAM 3 on this machine: selftest.py --model sam3.pt (a path that had never run)"
  log="$RUN/selftest_sam3.log"
  run_selftest sam3.pt "$log" || rc=$?
  [ "$rc" -eq 0 ] || die "selftest.py --model sam3.pt exited $rc: its output is above (kept in $log)"
  note sam3 "usable" "the selftest passes; try a phrase on a real look before relying on text ($DOC §6)"
}

# ───────────────────────────── stage: ggx ───────────────────────────────────
# (import name, requirement) of what GraspGenX's inference and server import and the base venv is
# not expected to hold. The versions are the ones that ran against torch 2.12.0 / numpy 2.5.3 on
# the Mac; all are in the wheelhouse. pyzmq and msgpack are installed only if the base lacks them.
EXTRAS="
omegaconf:omegaconf==2.3.0
antlr4:antlr4-python3-runtime==4.9.3
h5py:h5py==3.16.0
trimesh:trimesh==4.5.3
sklearn:scikit-learn==1.9.1
joblib:joblib==1.6.0
threadpoolctl:threadpoolctl==3.7.0
narwhals:narwhals==2.26.0
cloudpickle:cloudpickle==3.1.2
imageio:imageio==2.38.0
yourdfpy:yourdfpy==0.0.56
six:six==1.17.0
lxml:lxml==6.0.2
webdataset:webdataset==1.0.2
braceexpand:braceexpand==0.1.7
diffusers:diffusers==0.35.2
msgpack:msgpack==1.2.3
msgpack_numpy:msgpack-numpy==0.4.8
zmq:pyzmq==27.2.0
addict:addict==2.4.0
timm:timm==1.0.30
"
# what assumption A7 expects from the base venv
FROM_BASE="numpy PIL yaml tqdm safetensors huggingface_hub requests regex filelock packaging"

# probe_imports: in ONE process of the GraspGenX venv, try every import this install relies on.
# Discoverable is not importable: a broken package in the base venv is replaced in the overlay.
# Prints "have <module>", "need <requirement>" and "base-missing <module>" lines.
probe_imports() {
  GRASP_EXTRAS="$EXTRAS" GRASP_FROM_BASE="$FROM_BASE" "$GGX_PY" - <<'PY'
import importlib
import os
import warnings

warnings.filterwarnings("ignore")


def imports(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:  # noqa: BLE001 - whatever stops the import, the package is not usable
        return False


for name in os.environ["GRASP_FROM_BASE"].split():
    print(("have " if imports(name) else "base-missing ") + name)
if imports("scipy"):
    print("have scipy")
else:  # which build depends on the numpy the base venv has (1.18.1 wants numpy >= 2.0)
    import numpy

    print("need scipy==" + ("1.15.3" if numpy.__version__.startswith("1.") else "1.18.1"))
for item in os.environ["GRASP_EXTRAS"].split():
    name, req = item.split(":", 1)
    print(("have " + name) if imports(name) else ("need " + req))
PY
}

# the generator and discriminator checkpoints: there, whole, and the files the Mac checked
check_checkpoints() {
  local rel="$GGX_WEIGHTS/graspgenx_checkpoints/release" f
  for f in gen/config.yaml gen/epoch_736.pth dis/config.yaml dis/epoch_1056.pth; do
    [ -f "$rel/$f" ] || die "$rel/$f is missing: on the Mac run \`just groot-grasp-sync\`"
  done
  verify_known "$rel/gen/epoch_736.pth"
  verify_known "$rel/dis/epoch_1056.pth"
}

# pip_install <requirement...>: into the GraspGenX venv, --no-deps, from the wheelhouse. PyPI
# stands in for a missing wheelhouse only when GRASP_ALLOW_PYPI=1 says so.
pip_install() {
  local src=()
  if ls "$WHEELHOUSE"/*.whl >/dev/null 2>&1; then
    src=(--no-index --find-links "$WHEELHOUSE")
    say "   from the wheelhouse $WHEELHOUSE (offline)"
  elif [ "$ALLOW_PYPI" = 1 ]; then
    say "   no wheelhouse at $WHEELHOUSE: from PyPI (GRASP_ALLOW_PYPI=1; needs internet)"
  else
    die "no wheels at $WHEELHOUSE: on the Mac run \`just groot-grasp-sync\` (it copies them). With internet on the Thor, PyPI can stand in: GRASP_ALLOW_PYPI=1 bash $SELF ggx"
  fi
  if have uv; then
    uv pip install --python "$GGX_PY" --no-deps ${src[@]+"${src[@]}"} "$@"
  elif "$GGX_PY" -m pip --version >/dev/null 2>&1; then
    "$GGX_PY" -m pip install --no-deps ${src[@]+"${src[@]}"} "$@"
  elif "$BASE_PY" -m pip --version >/dev/null 2>&1; then
    "$BASE_PY" -m pip --python "$GGX_PY" install --no-deps ${src[@]+"${src[@]}"} "$@"
  else
    die "neither uv nor pip is available to install $* (A5). Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
  fi
}

# The GraspGenX venv is its own tree: not the base venv, not inside it, and its python installs
# into it. Checked before anything is written through it.
check_venv_is_its_own() {
  "$GGX_PY" - "$GGX_VENV" "$BASE_VENV" <<'PY'
import os
import site
import sys

venv, base = (os.path.realpath(p) for p in sys.argv[1:3])
prefix = os.path.realpath(sys.prefix)
packages = os.path.realpath(site.getsitepackages()[0])


def inside(path, root):
    return path == root or path.startswith(root + os.sep)


wrong = []
if inside(venv, base) or inside(base, venv):
    wrong.append(f"{venv} and the base venv {base} are one tree")
if sys.prefix == sys.base_prefix:
    wrong.append("its python is not a venv's (sys.prefix is the base interpreter's)")
if prefix != venv:
    wrong.append(f"its python reports sys.prefix {prefix}")
if not inside(packages, venv) or inside(packages, base):
    wrong.append(f"its site-packages is {packages}")
if wrong:
    sys.exit("not a venv of its own: " + "; ".join(wrong))
PY
}

# GraspGenX must be the synced clone: an installed copy elsewhere on the path would run ITS
# import hook against its own, unchecked ext/ (and git-clone 1.6 GB). find_spec does not import.
check_graspgenx_is_the_clone() {
  "$GGX_PY" - "$GGX_SRC" <<'PY'
import importlib.util
import os
import sys

spec = importlib.util.find_spec("graspgenx")
want = os.path.realpath(os.path.join(sys.argv[1], "graspgenx"))
got = os.path.realpath(os.path.dirname(spec.origin)) if spec and spec.origin else None
if got != want:
    sys.exit(f"`import graspgenx` would load {got}, not the synced clone {want}")
PY
}

# description_is_current <name>: 0 when every file of the gripper description on disk is what
# this mirror's yam_graspgenx.py generates now (nothing is written), 3 when one differs
description_is_current() {
  "$GGX_PY" - "$GRASP_DIR" "$ASSETS" "$1" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import yam_graspgenx as yg

d = Path(sys.argv[2]) / "x_grippers" / sys.argv[3]
stale = [f for f, text in yg.description().items() if not (d / f).is_file() or (d / f).read_text() != text]
if stale:
    print("   differs from what the generator writes now: " + ", ".join(stale))
    sys.exit(3)
PY
}

stage_ggx() {
  local sp pth tmp stub line missing=() base_v ggx_v name out had d target link

  cd / # uv reads the nearest pyproject.toml and uv.toml: none of ours is to steer it
  case "$GGX_VENV/" in
    "$BASE_VENV"/*) die "GRASP_GGX_VENV ($GGX_VENV) is the base venv or inside it: GraspGenX gets a venv of its own" ;;
  esac
  step "what \`just groot-grasp-sync\` copied (A4)"
  [ -f "$GGX_SRC/graspgenx/__init__.py" ] || die "$GGX_SRC is not a GraspGenX checkout (graspgenx/__init__.py missing): on the Mac run \`just groot-grasp-sync\`"
  [ -f "$GGX_SRC/pyproject.toml" ] || die "$GGX_SRC/pyproject.toml is missing: an incomplete copy; \`just groot-grasp-sync\` again"
  say "   the clone: $GGX_SRC"
  check_checkpoints
  [ -f "$GRASP_DIR/yam_graspgenx.py" ] || die "$GRASP_DIR/yam_graspgenx.py is missing: on the Mac run \`just groot-sync\`"
  say "   free space for the venv: $(df -h "$(dirname "$GGX_VENV")" 2>/dev/null | awk 'NR==2 {print $4}' || true)"

  step "the base venv whose torch is borrowed (A2; never written to): $BASE_VENV"
  [ -x "$BASE_PY" ] || die "no python at $BASE_PY (assumption A2)"
  "$BASE_PY" - "$ALLOW_CPU" <<'PY'
import sys

try:
    import torch
except Exception as exc:  # noqa: BLE001
    sys.exit(f"the base venv has no usable torch ({type(exc).__name__}: {exc}): assumption A2")
print(f"   python {sys.version.split()[0]}, torch {torch.__version__}")
for name in ("torchvision", "numpy"):
    try:
        mod = __import__(name)
        print(f"   {name} {mod.__version__}")
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"the base venv cannot import {name} ({exc}): assumption A2")
if torch.cuda.is_available():
    print(f"   cuda: {torch.cuda.get_device_name(0)}")
elif sys.argv[1] == "1":
    print("   cuda: none (GRASP_ALLOW_CPU=1: a rehearsal off the Thor)")
else:
    sys.exit("torch reports no CUDA device in the base venv, and GraspGenX runs only on CUDA (A2)")
PY
  base_v="$("$BASE_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"

  step "the pins this install does not honour, said out loud"
  say "   GraspGenX's pyproject.toml asks for:"
  grep -E '^ *"(torch|torchvision|numpy|diffusers|huggingface-hub|timm)[<>=]' "$GGX_SRC/pyproject.toml" |
    sed 's/^ */     /' || die "no torch pin found in $GGX_SRC/pyproject.toml: is this the clone the notes describe (b942909)?"
  say "   It runs here on the base venv's torch, torchvision, numpy and huggingface-hub instead,"
  say "   and on diffusers 0.35.2 and timm 1.0.30: GraspGenX is not pip-installed, so no resolver"
  say "   reads those pins. torch<2.7 is RELAXED: no such torch exists for CUDA 13 on aarch64."

  step "the venv for GraspGenX, on the base venv's interpreter: $GGX_VENV"
  if [ -x "$GGX_PY" ] && "$GGX_PY" -c 'import sys' 2>/dev/null; then
    say "   exists"
  elif [ -e "$GGX_VENV" ]; then
    die "$GGX_VENV exists but its python does not run: move it away (mv $GGX_VENV $GGX_VENV.broken) and run this stage again"
  elif have uv; then
    say "   uv venv --python $BASE_PY"
    uv venv --python "$BASE_PY" "$GGX_VENV" || die "uv could not make the venv (its own words are above)"
  else
    say "   uv is not on PATH (A5): python -m venv"
    "$BASE_PY" -m venv "$GGX_VENV" 2>/dev/null || "$BASE_PY" -m venv --without-pip "$GGX_VENV" ||
      die "python -m venv could not make the venv (A5): install uv (curl -LsSf https://astral.sh/uv/install.sh | sh)"
  fi
  check_venv_is_its_own || die "$GGX_VENV is not a venv of its own (above): nothing was written through it. Move it away and run this stage again"
  ggx_v="$("$GGX_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  [ "$ggx_v" = "$base_v" ] || die "$GGX_VENV is Python $ggx_v and the base venv $base_v: compiled packages cannot be shared. Move it away and run this stage again"

  step "the overlay: the base venv's packages and the GraspGenX source on this venv's path"
  sp="$("$GGX_PY" -c 'import site; print(site.getsitepackages()[0])')"
  pth="$sp/_capra_graspgenx_overlay.pth"
  tmp="$(mktemp "$sp/.capra_overlay.XXXXXX")"
  "$BASE_PY" -c 'import sys
for p in sys.path:
    if p.rstrip("/").endswith(("site-packages", "dist-packages")):
        print(p)' > "$tmp"
  [ -s "$tmp" ] || die "the base venv reports no site-packages directory"
  echo "$GGX_SRC" >> "$tmp"
  mv -f "$tmp" "$pth"
  sed 's/^/   /' "$pth"
  "$GGX_PY" -c 'import torch' || die "torch does not import through the overlay ($pth)"
  check_graspgenx_is_the_clone || die "another graspgenx is ahead of the clone on this venv's path (above): it has to go before this one can be used"

  step "what the base venv lacks, added to THIS venv with --no-deps"
  probe_imports > "$RUN/imports.txt"
  while read -r line; do
    case "$line" in
      "need "*)
        say "   need   ${line#need }"
        missing+=("${line#need }")
        ;;
      "have "*) say "   have   ${line#have }" ;;
      "base-missing "*) die "the base venv does not provide '${line#base-missing }' (assumption A7). Add it to THIS venv, with internet: uv pip install --python $GGX_PY <its package>, then run this stage again" ;;
    esac
  done < "$RUN/imports.txt"
  if [ ${#missing[@]} -gt 0 ]; then
    pip_install "${missing[@]}" ||
      die "the wheels did not install (the installer's own words are above; assumption A6)"
    if probe_imports | grep '^need ' > "$RUN/still.txt"; then
      die "installed, and still not importable: $(tr '\n' ' ' < "$RUN/still.txt")"
    fi
  fi

  step "no compiler at import: pointnet2_ops answered as absent"
  # graspgenx/models/pointnet/pointnet2_utils.py tries `from pointnet2_ops import _ext`, and on
  # ImportError asks torch to JIT-compile sources this clone does not ship, in every new process
  # (on the Mac that only warns: no CUDA; on a machine with CUDA and ninja it would run a build
  # each time). Its own fallback is `ops = None`; this one-line package gives that answer first.
  # The released checkpoint (backbone ptv3vanilla) never calls PointNet++.
  stub="$sp/pointnet2_ops/__init__.py"
  if "$GGX_PY" -c 'from pointnet2_ops import _ext' 2>/dev/null; then
    if [ -f "$stub" ] && grep -q "install_grasp_thor.sh" "$stub"; then
      say "   the placeholder is already there: $stub"
    else
      say "   a pointnet2_ops with _ext imports already: left alone"
    fi
  elif [ -f "$stub" ] && ! grep -q "install_grasp_thor.sh" "$stub"; then
    say "   NOTE: $sp/pointnet2_ops is not this script's and has no _ext: left alone."
    say "   GraspGenX will try a JIT compile at every import (slow; it ends in the same fallback)."
  else
    mkdir -p "$sp/pointnet2_ops"
    tmp="$(mktemp "$sp/pointnet2_ops/.init.XXXXXX")"
    cat > "$tmp" <<'PY'
"""Placeholder written by scripts/g1/install_grasp_thor.sh (Capra): there is no pointnet2_ops here.

GraspGenX's pointnet2_utils does `from pointnet2_ops import _ext as ops`; None is the value its own
fallback ends with after a failed JIT compile, so PointNet++ models report "not available" and
nothing is compiled at import. The released GraspGenX checkpoint does not use PointNet++.
"""

_ext = None
PY
    mv -f "$tmp" "$stub"
    say "   wrote $stub (_ext = None)"
  fi

  step "the checkpoints and the built-in grippers where GraspGenX looks (ext/ links: nothing is cloned)"
  # `import graspgenx` git-clones 1.6 GB of checkpoints and a gripper repo whose meshes arrive as
  # LFS stubs when ext/<name> is missing or empty. The links below make that impossible.
  mkdir -p "$GGX_SRC/ext"
  for d in graspgenx_checkpoints gripper_descriptions; do
    target="$GGX_WEIGHTS/$d"
    if [ ! -d "$target" ] && [ "$d" = gripper_descriptions ]; then
      mkdir -p "$target"
      echo "Placeholder (scripts/g1/install_grasp_thor.sh): the built-in grippers were not synced. Ours is under custom_grippers/." > "$target/README.capra.txt"
      say "   $target was not synced: an empty placeholder (the 26 built-in grippers are not available; ours is)"
    fi
    link="$GGX_SRC/ext/$d"
    if [ -L "$link" ] && [ "$(readlink "$link")" = "$target" ]; then
      say "   ext/$d -> $target (already)"
    elif [ -L "$link" ] && [ -e "$link" ]; then
      say "   ext/$d is a working link to $(readlink "$link"): not this script's, left as it is"
    elif [ -L "$link" ] || [ ! -e "$link" ]; then # nothing there, or a link to nowhere
      ln -sfn "$target" "$link"
      say "   ext/$d -> $target"
    else
      say "   ext/$d is a directory of its own: left as it is"
    fi
    [ -n "$(ls -A "$GGX_SRC/ext/$d/" 2>/dev/null)" ] || die "$GGX_SRC/ext/$d is empty: importing graspgenx would start a git clone"
  done
  [ -f "$GGX_SRC/ext/graspgenx_checkpoints/release/gen/epoch_736.pth" ] || die "ext/graspgenx_checkpoints does not lead to release/gen/epoch_736.pth"

  step "the YAM gripper description: yam_graspgenx.py --out $ASSETS"
  name="$("$GGX_PY" -c "import sys; sys.path.insert(0, '$GRASP_DIR'); import yam_graspgenx; print(yam_graspgenx.NAME)")"
  had=0
  if [ -f "$ASSETS/x_grippers/$name/config.json" ]; then
    had=1
  fi
  out="$RUN/yam_graspgenx.log"
  "$GGX_PY" "$GRASP_DIR/yam_graspgenx.py" --out "$ASSETS" > "$out" 2>&1 || {
    sed 's/^/   | /' "$out"
    die "yam_graspgenx.py failed (its output is above)"
  }
  sed 's/^/   | /' "$out"
  [ -f "$ASSETS/x_grippers/$name/config.json" ] || die "$ASSETS/x_grippers/$name/config.json was not written"
  if [ "$had" = 1 ] && grep -q ": wrote .*config\.json" "$out"; then
    say "   NOTE: a description was already there (the Mac's, copied by \`just groot-grasp-sync\`) and"
    say "   this mirror's generator wrote a DIFFERENT config.json over it: the mirror's"
    say "   yam_graspgenx.py or refs/robot/gripper_yam.json is not the Mac's (the 'spec:' line above;"
    say "   \`just groot-sync\`, \`just groot-sync-refs\`). The Mac's numbers are the measured ones."
  fi

  step "imports, and where each package comes from"
  check_graspgenx_is_the_clone || die "\`import graspgenx\` would not load the synced clone (above)"
  "$GGX_PY" - "$BASE_VENV" "$WHEELHOUSE" <<'PY'
import importlib
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
base = os.path.realpath(sys.argv[1])
# the versions that ran on the Mac and in the aarch64 container (None: whatever the base has)
ran = {"torch": None, "torchvision": None, "numpy": None, "huggingface_hub": None,
       "scipy": ("1.18.1", "1.15.3"), "diffusers": ("0.35.2",), "timm": ("1.0.30",),
       "trimesh": ("4.5.3",), "omegaconf": ("2.3.0",), "sklearn": ("1.9.1",), "h5py": ("3.16.0",),
       "zmq": None, "msgpack": None}
other = []
for name, want in ran.items():
    mod = importlib.import_module(name)
    version = str(getattr(mod, "__version__", "?"))
    where = "base venv" if os.path.realpath(mod.__file__).startswith(base) else "this venv"
    note = ""
    if want and version not in want:
        note = f"   <- not the {' / '.join(want)} that was rehearsed"
        other.append(name)
    print(f"   {name:16s} {version:14s} {where}{note}")
if other:
    print(f"   NOTE: {', '.join(other)}: the base venv's own version is used. If stage smoke then fails,")
    print("   put the rehearsed version in THIS venv (it is found first), e.g.")
    print(f"     uv pip install --python {sys.executable} --no-deps --no-index --find-links {sys.argv[2]} timm==1.0.30")
t0 = time.time()
import graspgenx
from graspgenx import get_checkpoints_version_dir
from graspgenx.grasp_server import GraspGenXSampler  # noqa: F401
from graspgenx.samplers import run_planner_on_object  # noqa: F401
from graspgenx.serving.zmq_server import GraspGenXZMQServer  # noqa: F401

ck = get_checkpoints_version_dir()
print(f"   graspgenx from {os.path.dirname(graspgenx.__file__)} (imports took {time.time() - t0:.1f} s)")
if not ((ck / "gen" / "config.yaml").exists() and (ck / "dis" / "config.yaml").exists()):
    sys.exit(f"GraspGenX resolves its checkpoints to {ck}, which has no gen/ and dis/ configs")
print(f"   checkpoints: {ck}")
PY

  tmp="$(mktemp "$GGX_VENV/.capra_overlay_note.XXXXXX")"
  cat > "$tmp" <<EOF
This venv was made by scripts/g1/install_grasp_thor.sh (Capra) on $(date '+%Y-%m-%d %H:%M').

It holds only what the base venv lacks. Through $pth
it imports everything else from $BASE_VENV (read-only)
and GraspGenX from its source tree $GGX_SRC (not pip-installed).

GraspGenX's pins that are NOT honoured here, on purpose: torch>=2.1,<2.7, torchvision<0.22,
numpy==1.26.4, diffusers==0.11.1 (0.35.2 here), huggingface-hub==0.25.2, timm==1.0.15 (1.0.30
here). pointnet2_ops is a one-line placeholder (_ext = None): nothing is compiled at import.

The server, if you start it, takes --port $GGX_PORT: its default 5556 is the SONIC planner port.
EOF
  mv -f "$tmp" "$GGX_VENV/CAPRA_OVERLAY.txt"
  note ggx "installed" "the venv imports GraspGenX; not exercised yet (stage smoke does that)"
  say "   installed. The record of what this venv is: $GGX_VENV/CAPRA_OVERLAY.txt"
}

# ───────────────────────────── stage: smoke ─────────────────────────────────
stage_smoke() {
  local name log rc=0 line d extra="" assets="$ASSETS"

  step "what stage ggx built"
  [ -x "$GGX_PY" ] || die "no $GGX_PY: run stage ggx first (bash $SELF ggx)"
  [ -f "$GGX_SRC/graspgenx/__init__.py" ] || die "$GGX_SRC is not a GraspGenX checkout: \`just groot-grasp-sync\`, then stage ggx"
  for d in graspgenx_checkpoints gripper_descriptions; do
    [ -n "$(ls -A "$GGX_SRC/ext/$d/" 2>/dev/null)" ] || die "$GGX_SRC/ext/$d is missing or empty (importing graspgenx would start a git clone): run stage ggx"
  done
  [ -f "$GRASP_DIR/yam_graspgenx.py" ] || die "$GRASP_DIR/yam_graspgenx.py is missing: \`just groot-sync\`"
  name="$("$GGX_PY" -c "import sys; sys.path.insert(0, '$GRASP_DIR'); import yam_graspgenx; print(yam_graspgenx.NAME)")"
  [ -f "$ASSETS/x_grippers/$name/config.json" ] || die "no gripper description at $ASSETS/x_grippers/$name: run stage ggx"
  # is it, file for file, what this mirror's generator writes now? (nothing is written)
  description_is_current "$name" ||
    die "the description at $ASSETS/x_grippers/$name is not what $GRASP_DIR/yam_graspgenx.py generates now: run stage ggx (it rewrites it)"
  check_graspgenx_is_the_clone || die "\`import graspgenx\` would not load the synced clone (above): run stage ggx"
  QUICK=1 check_checkpoints
  say "   venv, clone, ext/ links, checkpoints and the '$name' description: there"

  if [ "$QUICK" = 1 ]; then
    "$GGX_PY" -c 'import torch, graspgenx' >/dev/null 2>&1 || die "torch or graspgenx does not import in $GGX_VENV: run stage ggx"
    note ggx "present" "the venv, the checkpoints and gripper '$name' are there; not exercised (--quick)"
    return 0
  fi

  step "GraspGenX: a synthetic 12 x 4 x 2 cm box -> grasps for '$name', timed"
  log="$RUN/ggx_smoke.log"
  (cd "$RUN" && GRASP_SMOKE_ASSETS="$ASSETS" GRASP_SMOKE_GRASP_DIR="$GRASP_DIR" GRASP_ALLOW_CPU="$ALLOW_CPU" \
    GRASP_SMOKE_CLOUD="$RUN/box_cloud.npz" "$GGX_PY" -u - <<'PY'
"""GraspGenX on this machine's GPU: the released checkpoint, the YAM gripper loaded BY NAME, one
synthetic object. Prints the times and compares the counts with the Mac's (CPU)."""
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch

if torch.cuda.is_available():
    device = "cuda"
    print(f"   torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
elif os.environ.get("GRASP_ALLOW_CPU") == "1":
    # a rehearsal off the Thor: upstream hard-codes .cuda(); send it to the CPU (never MPS, which
    # runs and gives wrong numbers)
    def _to_cpu(self, *args, **kwargs):
        return self.to("cpu")

    torch.Tensor.cuda = _to_cpu
    torch.nn.Module.cuda = _to_cpu
    device = "cpu"
    print(f"   torch {torch.__version__} on the CPU (GRASP_ALLOW_CPU=1: a rehearsal off the Thor)")
else:
    sys.exit("torch reports no CUDA device: GraspGenX's inference is written for CUDA (A2, A8)")

logging.disable(logging.INFO)
sys.path.insert(0, os.environ["GRASP_SMOKE_GRASP_DIR"])
import yam_graspgenx as yg
from graspgenx import get_checkpoints_version_dir
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_object
from graspgenx.utils.checkpoint_io import load_model_cfg

SIZE = (0.12, 0.04, 0.02)  # the box, lying on z = 0 (yam_graspgenx_check.py's)
rng = np.random.default_rng(0)
areas = np.array([SIZE[1] * SIZE[2]] * 2 + [SIZE[0] * SIZE[2]] * 2 + [SIZE[0] * SIZE[1]] * 2)
face = rng.choice(6, size=4000, p=areas / areas.sum())
points = rng.uniform(-0.5, 0.5, size=(4000, 3)) * np.array(SIZE)
for f in range(6):
    points[face == f, f // 2] = (1.0 if f % 2 else -1.0) * SIZE[f // 2] / 2.0
points[:, 2] += SIZE[2] / 2.0
points = points.astype(np.float32)
np.savez(os.environ["GRASP_SMOKE_CLOUD"], points=points)  # for ggx_propose.py, below
axes = [np.arange(-s / 2.0 + 0.00125, s / 2.0, 0.0025) for s in SIZE]
solid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
solid[:, 2] += SIZE[2] / 2.0

root = str(get_checkpoints_version_dir())
t0 = time.time()
cfg = load_model_cfg(os.path.join(root, "gen"), os.path.join(root, "dis"))
sampler = GraspGenXSampler(cfg, yg.NAME, assets_dir=os.environ["GRASP_SMOKE_ASSETS"])
load_s = time.time() - t0
loaded = sampler.gripper.gripper_name
print(f"   model + gripper '{loaded}' loaded in {load_s:.1f} s")
if loaded != yg.NAME:
    sys.exit(f"the loader answered with gripper '{loaded}', not '{yg.NAME}'")


def propose():
    torch.manual_seed(0)
    np.random.seed(0)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    grasps, scores, tags, _ = run_planner_on_object(
        points,
        sampler,
        planner="graspmoe",
        grasp_threshold=-1.0,
        num_grasps=200,
        topk_num_grasps=-1,
        moe_z_offsets_cm=(-2.0, 0.0),
        moe_obb_density="dense-topandside",
    )
    if device == "cuda":
        torch.cuda.synchronize()
    return np.asarray(grasps), np.asarray(scores), time.time() - t0


grasps, scores, first_s = propose()
grasps, scores, warm_s = propose()
print(f"   inference: {first_s:.2f} s the first pass, {warm_s:.2f} s the second (GraspMoE, 200 samples)")
if not (len(grasps) and np.isfinite(grasps).all() and np.isfinite(scores).all()):
    sys.exit(f"GraspGenX returned {len(grasps)} grasps, or non-finite numbers")
order = np.argsort(-scores)
good = int((scores >= 0.7).sum())
top = order[: min(100, good)]
clear = float(yg.check_grasps(grasps[top], points, solid=solid)["clear"].mean()) if len(top) else 0.0
print(
    f"   {len(grasps)} proposals, {good} scoring >= 0.7, best {scores.max():.3f}; of the best "
    f"{len(top)}, {100 * clear:.0f} % straddle the box and cut nothing (yam_graspgenx.check_grasps)"
)
print("   the Mac's CPU, same box and seed: 3008 proposals, 1002 >= 0.7, best 0.999, 100 %, 0.8 s")
if device == "cuda":
    print(f"   GPU memory at the peak: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
# wrong numerics do not crash: on the Mac's MPS the same code scored 0-1 of 200 above 0.7
if good < 100 or clear < 0.8:
    sys.exit(
        f"the numbers are not the Mac's: {good} proposals >= 0.7 (expected about 1000) and "
        f"{100 * clear:.0f} % clear (expected 100): do not trust GraspGenX on this machine yet (A8)"
    )
print(
    f"SMOKE {device} · {warm_s:.2f} s per pass warm ({first_s:.2f} s the first, load {load_s:.1f} s) · "
    f"{good} of {len(grasps)} proposals >= 0.7 · gripper {loaded}"
)
PY
  ) 2>&1 | tee "$log" || rc=$?
  [ "$rc" -eq 0 ] || die "the GraspGenX smoke test exited $rc: its output is above (kept in $log)"
  line="$(sed -n '/^SMOKE /{s/^SMOKE //p;q;}' "$log" || true)"
  [ -n "$line" ] || die "the smoke test printed no result line (kept in $log)"

  if [ -f "$GRASP_DIR/ggx_propose.py" ]; then
    step "the pipeline's own way in: ggx_propose.py (grasp_candidates.propose_graspgenx starts it) on that box"
    if [ "$READONLY" = 1 ]; then # it may refresh the description it is given: give it a copy
      cp -R "$ASSETS" "$RUN/assets"
      assets="$RUN/assets"
    fi
    "$GGX_PY" "$GRASP_DIR/ggx_propose.py" --cloud "$RUN/box_cloud.npz" --out "$RUN/box_grasps.npz" \
      --assets_dir "$assets" 2>&1 | tee "$RUN/ggx_propose.log" || rc=$?
    if [ "$rc" -ne 0 ] || [ ! -s "$RUN/box_grasps.npz" ]; then
      note ggx "runs, BUT" "$line · ggx_propose.py exits $rc"
      REPORTED=1
      echo
      say "*** GraspGenX itself runs here (above), but the pipeline's call of it, ggx_propose.py, exited $rc"
      say "    fallback: $(fallback_line smoke) until that is fixed"
      exit 1
    fi
    extra=" · ggx_propose.py answers"
  fi
  note ggx "usable" "$line$extra"
}

# ───────────────────────────── the run ──────────────────────────────────────
run_stage() { # each stage in a subshell of its own: one that fails does not stop the next
  local name="$1" rc
  echo
  say "════ stage $name$MODE ════"
  set +e
  (
    set -e
    STAGE="$name"
    STEP="(start)"
    REPORTED=0
    trap 'on_exit $? "$BASH_COMMAND"' EXIT
    "stage_$name"
  )
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    FAILED="$FAILED $name"
  fi
}

summary_line() { # <label> <key>
  local state="not checked" detail="this run did not include it"
  if [ -f "$RUN/status.$2" ]; then
    IFS='|' read -r state detail < "$RUN/status.$2"
  fi
  printf '[grasp]   %-10s %-14s %s\n' "$1" "$state" "$detail"
}

say "host $(hostname) $(uname -m) · mirror $CAPRA_ROOT · stages: ${STAGES[*]}$MODE"
case "$(uname -m)" in
  aarch64) ;;
  *) say "NOTE: this is not an aarch64 machine (A1): a rehearsal, not the Thor" ;;
esac

FAILED=""
T0=$(date +%s)
for s in "${STAGES[@]}"; do
  if [ "$s" = smoke ] && [ "$READONLY" = 0 ]; then
    case " $FAILED " in
      *" ggx "*)
        echo
        say "════ stage smoke: skipped, stage ggx failed ════"
        continue
        ;;
    esac
  fi
  run_stage "$s"
done

echo
say "════ what is usable on $(hostname) ($(($(date +%s) - T0)) s) ════"
summary_line "SAM 2.1" sam21
summary_line "SAM 3" sam3
summary_line "GraspGenX" ggx
if [ -f "$RUN/status.ggx" ] && grep -q '^usable' "$RUN/status.ggx"; then
  say "For a planner on the Mac, GraspGenX's server in a tmux pane HERE (always --port: its default,"
  say "5556, is the SONIC planner port):"
  say "  $GGX_PY $GGX_SRC/client-server/graspgenx_server.py --config $GGX_WEIGHTS/graspgenx_checkpoints/release --assets_dir $ASSETS --default_gripper $("$GGX_PY" -c "import sys; sys.path.insert(0, '$GRASP_DIR'); import yam_graspgenx; print(yam_graspgenx.NAME)" 2>/dev/null || echo yam_finray) --host 127.0.0.1 --port $GGX_PORT"
  say "then on the Mac:  ssh -N -L $GGX_PORT:127.0.0.1:$GGX_PORT <thor>   and   export CAPRA_GGX_SERVER=tcp://127.0.0.1:$GGX_PORT"
elif [ -f "$RUN/status.ggx" ] && grep -q '^NOT usable\|^runs, BUT' "$RUN/status.ggx"; then
  say "$(fallback_line smoke)"
fi
# what the pipeline itself will resolve on this machine (informational; it reads the environment)
if [ -x "$SAM_PY" ] && [ -f "$GRASP_DIR/grasp_candidates.py" ]; then
  "$SAM_PY" - "$GRASP_DIR" "$GGX_PY" "$ASSETS" <<'PY' || say "(the pipeline's settings could not be read: grasp_candidates.py did not import in $SAM_PY)"
import importlib.util
import os
import sys

sys.path.insert(0, sys.argv[1])
import grasp_candidates as gc

s = gc.graspgenx_settings()
same = lambda a, b: a is not None and os.path.realpath(str(a)) == os.path.realpath(b)  # noqa: E731
print("[grasp] the pipeline (grasp_plan.py, grasp_candidates.graspgenx_settings) will use:")
print(f"[grasp]   GraspGenX python  {s['python']}" + ("" if same(s["python"], sys.argv[2]) else "   <- NOT the venv this script built"))
print(f"[grasp]   gripper assets    {s['assets']}" + ("" if same(s["assets"], sys.argv[3]) else "   <- NOT the directory this script wrote"))
print(f"[grasp]   server            {s['server'] or 'none set (one process per grasp: ggx_propose.py)'}")
if not (same(s["python"], sys.argv[2]) and same(s["assets"], sys.argv[3])):
    print(f"[grasp]   to point it here: export CAPRA_GGX_PYTHON={sys.argv[2]} CAPRA_GGX_ASSETS={sys.argv[3]}")
missing = [m for m in ("mujoco", "cv2", "numpy") if importlib.util.find_spec(m) is None]
print("[grasp]   grasp_plan.py in this interpreter: " + ("mujoco, cv2 and numpy import" if not missing else "LACKS " + ", ".join(missing) + " (plan on the Mac instead: uv run --no-sync --with mujoco python ...)"))
PY
fi
say "logs of this run: $RUN"

# SAM 3 is optional: only SAM 2.1 and GraspGenX decide the exit status
for s in $FAILED; do
  case "$s" in
    sam | ggx | smoke) exit 1 ;;
  esac
done
exit 0
