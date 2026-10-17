#!/usr/bin/env bash
# install_gear_sonic.sh — the pinned GR00T-WholeBodyControl clone + sim venv.
#
# Clones NVlabs/GR00T-WholeBodyControl at a PINNED commit into
# backends/gear_sonic/GR00T-WholeBodyControl (gitignored) and builds its MuJoCo
# sim venv. On this branch it is the REFERENCE for two things: the physics twin's
# Thor-side installer, scripts/g1/twin_install.sh, re-implements the
# clone + simvenv stages at the same path and reads PIN_SHA from here
# (tests/test_twin_install.py pins the two SHAs equal), and the SONIC
# wire tests build on the same checkout. The SONIC binary the robot runs is
# built from the deploy_backup tree instead (backends/g1_real/SONIC_NATIVE.md).
#
# Stages (each independently skippable/resumable; rerun is idempotent):
#   1. clone   — pinned checkout (reuses $ASENA_GROOT_CACHE if present)
#   2. simvenv — upstream install_mujoco_sim.sh (.venv_sim: MuJoCo sim loop)
#   3. models  — download_from_hf.py (deployment ONNX into gear_sonic_deploy/)
#   4. build   — cmake build of g1_deploy_onnx_ref (needs TensorRT_ROOT +
#                onnxruntime; prints exact instructions and exits 0 if missing
#                so stages 1-3 remain usable without the binary)
#
# Usage:  bash scripts/install_gear_sonic.sh [stage...]   (default: all)
# Env:    ASENA_GROOT_CACHE   existing clone to copy from (skips network)
#         TensorRT_ROOT       TensorRT tarball root for stage 4
#         ONNX_INSTALL_PATH   onnxruntime install dir (default: <dest>/.onnxruntime)

set -euo pipefail

PIN_SHA="021df739f0b36e514399f0030e3a195683a46383"   # 2026-07 HEAD, sim2sim docs era
REPO_URL="https://github.com/NVlabs/GR00T-WholeBodyControl.git"

ASENA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ASENA_ROOT/backends/gear_sonic/GR00T-WholeBodyControl"
DEPLOY="$DEST/gear_sonic_deploy"
STAGES=("${@:-clone simvenv models build}")
[ $# -eq 0 ] && STAGES=(clone simvenv models build)

want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
say()  { echo -e "\n[gear-sonic] == $* =="; }

# ── 1. clone (pinned) ────────────────────────────────────────────────────────
if want clone; then
  say "clone @ ${PIN_SHA:0:10}"
  mkdir -p "$(dirname "$DEST")"
  if [ -d "$DEST/.git" ]; then
    git -C "$DEST" fetch origin "$PIN_SHA" 2>/dev/null || git -C "$DEST" fetch origin
  elif [ -n "${ASENA_GROOT_CACHE:-}" ] && [ -d "$ASENA_GROOT_CACHE/.git" ]; then
    echo "[gear-sonic] copying from cache $ASENA_GROOT_CACHE"
    git clone "$ASENA_GROOT_CACHE" "$DEST"
    git -C "$DEST" remote set-url origin "$REPO_URL"
    git -C "$DEST" fetch origin "$PIN_SHA" 2>/dev/null || git -C "$DEST" fetch origin
  else
    git clone "$REPO_URL" "$DEST"
  fi
  git -C "$DEST" checkout --quiet "$PIN_SHA"
  echo "[gear-sonic] checked out $(git -C "$DEST" rev-parse --short HEAD)"
  # LFS objects (robot model meshes/URDF the sim loop needs); motionbricks'
  # big checkpoints stay opt-in-excluded per upstream README.
  if command -v git-lfs >/dev/null 2>&1; then
    git -C "$DEST" lfs install --local >/dev/null
    git -C "$DEST" lfs pull --exclude="motionbricks/out/**"
  else
    echo "[gear-sonic] WARNING: git-lfs not found — robot-model meshes stay as"
    echo "  pointers and run_sim_loop will fail. Install git-lfs and rerun clone."
  fi
fi

# ── 2. sim venv (MuJoCo sim loop for sim2sim) ────────────────────────────────
if want simvenv; then
  say "sim venv (.venv_sim via upstream install_mujoco_sim.sh)"
  if [ -x "$DEST/.venv_sim/bin/python" ]; then
    echo "[gear-sonic] .venv_sim exists — skipping (delete it to rebuild)"
  else
    (cd "$DEST" && bash install_scripts/install_mujoco_sim.sh)
  fi
fi

# ── 3. deployment models (ONNX) ──────────────────────────────────────────────
if want models; then
  say "deployment models (download_from_hf.py)"
  if [ -f "$DEPLOY/policy/release/model_decoder.onnx" ]; then
    echo "[gear-sonic] models present — skipping"
  else
    PY="$DEST/.venv_sim/bin/python"
    [ -x "$PY" ] || PY=python3
    # uv-created venvs ship no pip — install hf_hub via uv against that python
    "$PY" -c "import huggingface_hub" 2>/dev/null || \
      uv pip install --python "$PY" --quiet huggingface_hub
    (cd "$DEST" && "$PY" download_from_hf.py)
  fi
fi

# ── 4. build g1_deploy_onnx_ref for the host arch ────────────────────────────
if want build; then
  say "build g1_deploy_onnx_ref ($(uname -m))"
  BIN="$DEPLOY/target/release/g1_deploy_onnx_ref"
  if [ -x "$BIN" ]; then
    echo "[gear-sonic] binary exists — skipping (delete target/ to rebuild)"
  else
    ONNX_INSTALL_PATH="${ONNX_INSTALL_PATH:-$DEST/.onnxruntime}"
    if [ ! -d "$ONNX_INSTALL_PATH" ]; then
      ONNX_VERSION=1.19.2
      case "$(uname -m)" in
        aarch64) ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-aarch64-${ONNX_VERSION}.tgz" ;;
        *)       ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-x64-${ONNX_VERSION}.tgz" ;;
      esac
      echo "[gear-sonic] fetching onnxruntime $ONNX_VERSION -> $ONNX_INSTALL_PATH"
      tmp=$(mktemp -d)
      curl -L --retry 3 "$ONNX_URL" -o "$tmp/ort.tgz"
      mkdir -p "$ONNX_INSTALL_PATH"
      tar xzf "$tmp/ort.tgz" -C "$ONNX_INSTALL_PATH" --strip-components=1
      rm -rf "$tmp"
    fi
    GS_BASE="$(dirname "$DEST")"           # backends/gear_sonic
    # No TensorRT tarball? Assemble one from pip wheels + OSS headers (x86_64):
    #   libs   <- tensorrt_cu12_libs wheel (pypi.nvidia.com)
    #   headers<- github.com/NVIDIA/TensorRT release/10.7 include/
    #   parser <- onnx-tensorrt NvOnnxParser.h
    #   CUDA   <- nvidia-cuda-runtime-cu12 (+ nvcc wheel's crt/ headers)
    #   msgpack<- header-only, github msgpack-c cpp-6.1.1
    # Verified to produce a working x86 build; the Jetson keeps using
    # its real TensorRT tarball via TensorRT_ROOT.
    if [ -z "${TensorRT_ROOT:-}" ] || [ ! -d "${TensorRT_ROOT:-}" ]; then
      if [ "$(uname -m)" != "x86_64" ]; then
        echo "[gear-sonic] BUILD SKIPPED — set TensorRT_ROOT (Jetson: the 10.7 tarball)"
        exit 0
      fi
      echo "[gear-sonic] TensorRT_ROOT unset — assembling from pip wheels…"
      TRT="$GS_BASE/.tensorrt"; CUDA="$GS_BASE/.cuda"
      if [ ! -f "$TRT/include/NvInfer.h" ]; then
        tmp=$(mktemp -d)
        python3 -m pip download "tensorrt_cu12_libs==10.7.0" --no-deps -d "$tmp" \
          --extra-index-url https://pypi.nvidia.com
        python3 -m pip download "nvidia-cuda-runtime-cu12==12.6.77" \
          "nvidia-cuda-nvcc-cu12==12.6.77" --no-deps -d "$tmp"
        mkdir -p "$TRT/lib" "$TRT/include" "$CUDA"
        python3 - "$tmp" "$TRT" "$CUDA" <<'PYEOF'
import glob, os, shutil, sys, zipfile
tmp, trt, cuda = sys.argv[1:4]
z = zipfile.ZipFile(glob.glob(f"{tmp}/tensorrt_cu12_libs*.whl")[0])
for n in z.namelist():
    if "/libnvinfer" in n or "/libnvonnxparser" in n:
        with z.open(n) as s, open(os.path.join(trt, "lib", os.path.basename(n)), "wb") as d:
            shutil.copyfileobj(s, d)
for whl, key, dest in [
        (glob.glob(f"{tmp}/nvidia_cuda_runtime*.whl")[0], "nvidia/cuda_runtime/", cuda),
        (glob.glob(f"{tmp}/nvidia_cuda_nvcc*.whl")[0], "nvidia/cuda_nvcc/include/",
         os.path.join(cuda, "include"))]:
    z = zipfile.ZipFile(whl)
    for n in z.namelist():
        if n.startswith(key) and not n.endswith("/") and ("include/" in n or "/lib/" in n):
            rel = n[len(key):]
            tgt = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(tgt), exist_ok=True)
            with z.open(n) as s, open(tgt, "wb") as d:
                shutil.copyfileobj(s, d)
PYEOF
        git clone --depth 1 --branch release/10.7 --filter=blob:limit=1M \
          https://github.com/NVIDIA/TensorRT.git "$tmp/oss"
        cp "$tmp/oss/include/"*.h "$TRT/include/"
        curl -sL "https://raw.githubusercontent.com/onnx/onnx-tensorrt/release/10.7-GA/NvOnnxParser.h" \
          -o "$TRT/include/NvOnnxParser.h"
        (cd "$TRT/lib" && for f in lib*.so.10; do ln -sf "$f" "${f%.10}"; done)
        (cd "$CUDA/lib" && for f in lib*.so.12; do ln -sf "$f" "${f%.12}"; done)
        rm -rf "$tmp"
      fi
      export TensorRT_ROOT="$TRT" CUDA_HOME="$CUDA"
    fi
    MSGPACK="$GS_BASE/.msgpack"
    if [ ! -f "$MSGPACK/include/msgpack.hpp" ] && [ ! -f /usr/include/msgpack.hpp ]; then
      git clone --depth 1 --branch cpp-6.1.1 https://github.com/msgpack/msgpack-c.git /tmp/msgpack-c.$$
      mkdir -p "$MSGPACK" && cp -r "/tmp/msgpack-c.$$/include" "$MSGPACK/"
      rm -rf "/tmp/msgpack-c.$$"
    fi
    # Offline machines (the robot Jetson): the deploy's CMakeLists FetchContent's
    # googletest from GitHub at configure time. Pre-seed the source at
    # backends/gear_sonic/.googletest (extracted release zip) and we point
    # FetchContent at it instead of the network.
    GTEST_SEED="$GS_BASE/.googletest"
    EXTRA_CMAKE=()
    [ -f "$GTEST_SEED/CMakeLists.txt" ] && \
      EXTRA_CMAKE+=("-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=$GTEST_SEED")
    (cd "$DEPLOY" && \
      onnxruntime_ROOT="$ONNX_INSTALL_PATH" CUDA_HOME="${CUDA_HOME:-}" \
      cmake -B build -DCMAKE_BUILD_TYPE=Release \
            -DTensorRT_ROOT="$TensorRT_ROOT" \
            -DCMAKE_PREFIX_PATH="$ONNX_INSTALL_PATH;$MSGPACK" \
            -DCMAKE_INCLUDE_PATH="$MSGPACK/include" \
            -DCMAKE_CXX_FLAGS="-I$MSGPACK/include" \
            "${EXTRA_CMAKE[@]}" && \
      cmake --build build -j"$(nproc)")
    [ -x "$BIN" ] && echo "[gear-sonic] built: $BIN" \
      || { echo "[gear-sonic] build finished but $BIN missing — check build/"; exit 1; }
  fi
fi

say "done — deploy dir: $DEPLOY"
