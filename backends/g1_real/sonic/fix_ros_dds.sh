#!/usr/bin/env bash
# Stop ROS's CycloneDDS from shadowing unitree's inside setup_env.sh.
#
# ROS Jazzy ships its OWN libddsc at /opt/ros/<distro>/lib/<arch>-linux-gnu/,
# a DIFFERENT build from the one unitree bundles (md5 dc270b69 vs bec7e5ba).
# setup_env.sh sources ROS, which prepends that directory to LD_LIBRARY_PATH —
# and LD_LIBRARY_PATH beats the binary's RUNPATH. The unitree SDK then builds
# its DataWriter against ROS's libddsc and aborts inside dds_create_writer:
#
#   free(): invalid pointer
#   #9  dds_stream_free_sample () from /opt/ros/jazzy/lib/aarch64-linux-gnu/libddsc.so.0
#   #17 dds_create_writer ()     from  "
#   #21 Dex3Hands::initialize / DdsWriter<HandCmd_>
#
# setup_env.sh already filters LD_LIBRARY_PATH one line earlier, but on
# $SYSTEM_LIB_DIR, which is not this path.
#
# Idempotent. Revert with: git checkout scripts/setup_env.sh
set -euo pipefail
F="${1:-${ASENA_SONIC_DEPLOY:-${ASENA_HOME:-/home/unitree/asena}/g1_deploy}/scripts/setup_env.sh}"
MARK="asena-ros-dds-filter"

grep -q "$MARK" "$F" && { echo "  already patched: $F"; exit 0; }

# Anchor on the existing filter rather than a line number, which drifts.
grep -q 'SYSTEM_LIB_DIR' "$F" || { echo "  FAILED: no LD_LIBRARY_PATH filter found in $F"; exit 1; }

python3 - "$F" "$MARK" <<'PYEOF'
import sys, pathlib
path, mark = sys.argv[1], sys.argv[2]
p = pathlib.Path(path); lines = p.read_text().split("\n")
out, done = [], False
for ln in lines:
    out.append(ln)
    if not done and "SYSTEM_LIB_DIR" in ln and "LD_LIBRARY_PATH" in ln:
        ind = ln[: len(ln) - len(ln.lstrip())]
        out += [
            f"{ind}# {mark}: ROS ships its own CycloneDDS under lib/<arch>-linux-gnu.",
            f"{ind}# It is a different build from unitree's and shadows it via",
            f"{ind}# LD_LIBRARY_PATH (which beats RUNPATH), aborting in dds_create_writer.",
            ind + 'export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ":" "\\n" '
                  '| grep -vE "^/opt/ros/[^/]+/lib/[a-z0-9_]+-linux-gnu/?$" '
                  '| tr "\\n" ":" | sed "s/:$//")',
        ]
        done = True
if not done:
    raise SystemExit("  FAILED: could not locate the filter line")
p.write_text("\n".join(out))
print(f"  patched {path}")
PYEOF
