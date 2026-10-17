#!/usr/bin/env bash
#
# GR00T G1 preflight — verify every precondition BEFORE launching anything.
#
# Every check here corresponds to a failure seen on the robot, each
# of which cost minutes to diagnose from a traceback and one second to catch here.
#
# SAFETY. This script is READ-ONLY: it starts nothing, stops nothing, and never
# commands the robot. Run it as often as you like.
#
# Before any motion, independent of this script: clear the area, rope/support
# the robot, keep the SONIC tmux pane in reach. 'O' there enters damping and THE
# ROBOT MAY COLLAPSE — support it. No software stop is an emergency stop.
#
# Launch order once this passes:
#   1  SONIC     (NATIVE, human-launched in your tmux — keeps 'O' reachable)
#                see backends/g1_real/SONIC_NATIVE.md
#   2  just groot-up   (the whole stack; docs/DEPLOYMENT_G1_THOR.md §5)
#   3  just groot-deck -> ARM, then START
#
# Usage: bash scripts/groot_preflight.sh [thor-host]
# The Thor's paths are the recipes' environment variables (just/g1-real.just):
# ASENA_THOR_HOST, ASENA_THOR_IP, ASENA_HOME, ASENA_ROOT, ASENA_SONIC_DEPLOY, ASENA_PY.
set -uo pipefail

HOST="${1:-${ASENA_THOR_HOST:-thor}}"
IP="${ASENA_THOR_IP:-192.168.123.166}"
ASENA_HOME="${ASENA_HOME:-/home/unitree/asena}"
ROOT="${ASENA_ROOT:-$ASENA_HOME/asena}"
DEPLOY="${ASENA_SONIC_DEPLOY:-$ASENA_HOME/g1_deploy}"
VENV="${ASENA_PY:-$ASENA_HOME/.venv/bin/python}"

pass=0; fail=0; warn=0
ok()   { printf '  \033[32mOK\033[0m    %s\n' "$1"; pass=$((pass+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; fail=$((fail+1)); }
warns(){ printf '  \033[33mWARN\033[0m  %s\n' "$1"; warn=$((warn+1)); }
sec()  { printf '\n\033[1m== %s\033[0m\n' "$1"; }

# ── 1. the link ─────────────────────────────────────────────────────────────
# The whole stack can go dark because the ethernet dropped, and it
# presents as "the camera is broken" — check reachability before anything else.
sec "Link to the robot"
if ifconfig 2>/dev/null | grep -q "inet 192.168.123."; then
    ok "local interface on 192.168.123.0/24 ($(ifconfig 2>/dev/null | grep -o 'inet 192\.168\.123\.[0-9]*' | head -1 | awk '{print $2}'))"
else
    bad "NO local interface on 192.168.123.0/24 — check the ethernet cable"
fi
ping -c 2 -W 1500 "$IP" >/dev/null 2>&1 && ok "ping $IP" || bad "cannot ping $IP"
if ! ssh -o ConnectTimeout=6 -o BatchMode=yes "$HOST" true 2>/dev/null; then
    bad "ssh $HOST failed — everything below is unverifiable"
    printf '\n  %d ok, %d failed, %d warnings\n' "$pass" "$fail" "$warn"
    exit 1
fi
ok "ssh $HOST"

# One SSH round trip for everything remote: the checks are cheap, the latency
# is not, and a per-check ssh made this take 30 s.
REMOTE=$(ssh "$HOST" bash -s <<REMOTE_EOF 2>/dev/null
ROOT="$ROOT"; DEPLOY="$DEPLOY"; VENV="$VENV"
say(){ printf '%s\t%s\n' "\$1" "\$2"; }

# SONIC deploy assets — deploy.sh appends _decoder/_encoder.onnx to --cp
[ -x "\$DEPLOY/target/release/g1_deploy_onnx_ref" ] && say BIN ok || say BIN missing
for f in policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000_decoder.onnx \
         policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000_encoder.onnx \
         policy/token/three_mode/observation_config_heading.yaml \
         planner/target_vel/V2/runtime_aibm_demo_another_carry.onnx; do
    [ -e "\$DEPLOY/\$f" ] && say ASSET "ok \$f" || say ASSET "missing \$f"
done
[ -d "\$DEPLOY/reference/all_0904_demo_4seqs" ] && say ASSET "ok reference/" || say ASSET "missing reference/"
say BRANCH "\$(git -C "\$DEPLOY" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
# The ROS-CycloneDDS filter is an UNCOMMITTED patch in the deploy tree, so a
# fresh clone / git checkout / stash silently reverts it and SONIC dies in
# dds_create_writer. Cheap to check, confusing to debug.
grep -q "asena-ros-dds-filter" "\$DEPLOY/scripts/setup_env.sh" 2>/dev/null \
    && say DDSFIX ok || say DDSFIX missing

# ASENA lane
[ -d "\$ROOT/asena" ] && say ASENA ok || say ASENA missing
[ -d "\$ROOT/backends/g1_mujoco" ] && say FACADE ok || say FACADE missing

# venv deps — msgpack is imported lazily by the facade's obs decoder, so a
# missing one does not fail at startup, it kills the reader silently;
# transformers is the stt unit's (the listen tool)
for m in zmq numpy PIL torch transformers msgpack; do
    "\$VENV" -c "import \$m" 2>/dev/null && say DEP "ok \$m" || say DEP "missing \$m"
done

# Ports: 5556 is the drive's command PUB (SONIC subscribes to it), 5557 is SONIC's own
# state PUB, 5562 is the drive REP.
for p in 5556 5557 5562; do
    if ss -ltn 2>/dev/null | grep -q ":\$p "; then say PORT "bound \$p"; else say PORT "free \$p"; fi
done

# Live processes
for n in g1_deploy_onnx_ref stream_server.py drive_server.py nav_facade.py; do
    c=\$(pgrep -fc "\$n" 2>/dev/null || echo 0)
    say PROC "\$n \$c"
done

# 360 camera — the Theta X (unit `theta`) or the Insta360 X5 (unit `insta`).
# A missing Theta is a WARN, not a FAIL: the X5 is the other accepted unit and
# groot-up's camera_check verifies whichever one is up. Delegated to
# stream/theta_state.sh, which identifies the Theta by the string it REPORTS
# rather than by vendor id — it exposes three ids and only 05ca:2717 can
# stream. Exit: 0 live, 1 wrong mode, 2 absent.
sh "\$ROOT/backends/g1_real/stream/theta_state.sh" >/tmp/_theta.$$ 2>&1
say THETA "\$?"
say THETAMSG "\$(head -1 /tmp/_theta.$$ | sed 's/^ *//')"
rm -f /tmp/_theta.$$
say DISK "\$(df -h / | awk 'NR==2{print \$4}')"
REMOTE_EOF
)

get() { printf '%s\n' "$REMOTE" | awk -F'\t' -v k="$1" '$1==k{print $2}'; }

sec "SONIC deploy (branch: $(get BRANCH))"
[ "$(get BIN)" = ok ] && ok "g1_deploy_onnx_ref built" || bad "g1_deploy_onnx_ref NOT built — run: just groot-build-native"
[ "$(get BRANCH)" = "deploy_backup" ] || warns "branch is '$(get BRANCH)', expected deploy_backup"
[ "$(get DDSFIX)" = ok ] && ok "ROS-CycloneDDS filter applied to setup_env.sh" \
    || bad "ROS-CycloneDDS filter MISSING — SONIC will abort in dds_create_writer; run: just groot-fix-rosdds"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in ok*) ok "asset ${line#ok }" ;; *) bad "asset ${line#missing }" ;; esac
done < <(get ASSET)

sec "ASENA lane on the Thor"
[ "$(get ASENA)" = ok ] && ok "asena/ present (PYTHONPATH package)" || bad "asena/ missing — just groot-sync-asena"
[ "$(get FACADE)" = ok ] && ok "backends/g1_mujoco present" || bad "backends/g1_mujoco missing — just groot-sync-nav"

sec "Python deps (the runtime venv, $VENV)"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in ok*) ok "${line#ok }" ;; *) bad "${line#missing } — just groot-venv-deps" ;; esac
done < <(get DEP)

# Label ports by who BINDS them: :5556 is bound by the DRIVE SERVER (PUB, commands
# out) and SONIC connects to it as a subscriber, while :5557 is SONIC's own state
# publisher. So the port that shows SONIC runs is 5557.
sec "Ports"
port_owner() {
    case "$1" in
        5556) echo "drive_server -> SONIC cmd" ;;
        5557) echo "SONIC state" ;;     5562) echo "drive_server API" ;;
        *) echo "?" ;;
    esac
}
while IFS= read -r line; do
    [ -z "$line" ] && continue
    set -- $line
    who=$(port_owner "$2")
    if [ "$1" = bound ]; then
        ok "$2 bound   ($who)"
    elif [ "$2" = 5557 ]; then
        warns "$2 free    ($who) — SONIC is NOT running"
    else
        ok "$2 free    ($who)"
    fi
done < <(get PORT)

sec "Processes and sensors"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    set -- $line
    if [ "${2:-0}" -gt 0 ] 2>/dev/null; then ok "$1 running"; else warns "$1 not running"; fi
done < <(get PROC)
theta=$(get THETA)
tmsg=$(get THETAMSG)
case "$theta" in
    0) ok "Theta X in LIVE mode — the 360 camera is ready" ;;
    1) bad "Theta X present but NOT streamable: ${tmsg#* }"
       bad "     select Live Streaming on the device (id must be 05ca:2717)"
       bad "     detail: just groot-theta-check" ;;
    *) warns "Theta X absent from the USB bus — fine if the X5 (insta unit) is the camera;"
       warns "     groot-up's camera_check verifies whichever 360 camera is up"
       warns "     (Theta detail: just groot-theta-check)" ;;
esac
ok "disk free: $(get DISK)"

printf '\n\033[1m  %d ok, %d failed, %d warnings\033[0m\n' "$pass" "$fail" "$warn"
if [ "$fail" -gt 0 ]; then
    printf '  \033[31mNOT READY\033[0m — fix the failures above before launching.\n'
    exit 1
fi
printf '  \033[32mREADY\033[0m — warnings are things not yet started, which is fine pre-launch.\n'
