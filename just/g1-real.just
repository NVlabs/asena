# The real Unitree G1 + Jetson Thor (backends/g1_real/): bring-up, sync,
# operator modes, deck, recordings, diagnostics. The Thor is reached over ssh by
# an alias (groot_host); the repo lives at groot_root on it. SONIC is
# human-launched. Motion goes through the drive_motion supervisor unit + ARM on
# the deck — nothing here moves the robot without that, and every recipe says
# so when it is not read-only.
#
# Every Thor location is one environment variable, read with env_var_or_default
# so that a nested `just` call sees the same value (a `just name=value` override
# would not reach it):
#   ASENA_THOR_HOST     the ssh alias of the Thor (default `thor`; define it in ~/.ssh/config)
#   ASENA_THOR_IP       the Thor's robot-LAN address (default 192.168.123.166)
#   ASENA_HOME          the Thor workspace (default /home/unitree/asena): asena/ (this
#                       repo), .venv, .venv_dds, g1_deploy, SysNav, build/
#   ASENA_ROOT          the repo on the Thor (default $ASENA_HOME/asena)
#   ASENA_PY            the runtime venv's python: facade, deck, device, stt, grasp, recorder
#   ASENA_DDS_PY        the DDS interpreter (drive, grippers, twin): cyclonedds +
#                       unitree_sdk2py, which cannot be pip-installed on the Thor
#   ASENA_SONIC_DEPLOY  the SONIC deploy tree (default $ASENA_HOME/g1_deploy)
#   SYSNAV_ROOT, THETA_SRC  the SLAM workspace and the Theta driver sources
# The recipes that launch processes on the Thor pass these on (thor_env).
# ---------------------------------------------------------------------------

groot_host := env_var_or_default("ASENA_THOR_HOST", "thor")
groot_host_ip := env_var_or_default("ASENA_THOR_IP", "192.168.123.166")
# the stamp runs AFTER each sync body, never as a prerequisite: a stamp
# written before the rsync ships anything records intent, not receipt, and a
# stamp that succeeds followed by an rsync that fails leaves the robot
# asserting code it never got.
# fail-fast ssh for sync/stamp hops: on a flapping link a bare `ssh`/`rsync`
# spends minutes in silent TCP retries that read as a wedged script; 8 s to
# connect, ~10 s to notice a mid-transfer stall
sshq := "ssh -o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=2"
asena_home := env_var_or_default("ASENA_HOME", "/home/unitree/asena")
groot_root := env_var_or_default("ASENA_ROOT", asena_home + "/asena")
groot_py := groot_root + "/backends/g1_real/venv/bin/python"
# the runtime venv: the facade, deck, device, stt, grasp and recorder run from it
asena_py := env_var_or_default("ASENA_PY", asena_home + "/.venv/bin/python")
# the deploy_backup checkout of g1_deploy (backends/g1_real/SONIC_NATIVE.md): the
# tree groot-build-native builds and groot-sonic-mirror fills; SONIC runs from it.
sonic_deploy := env_var_or_default("ASENA_SONIC_DEPLOY", asena_home + "/g1_deploy")
# the SONIC policy the deploy tree runs (groot-sonic-mirror places it, groot-sonic-cmd launches it)
sonic_policy := "sonic_release_3pt_heading_thor-20260416_052919"
sysnav_root := env_var_or_default("SYSNAV_ROOT", asena_home + "/SysNav")
theta_src := env_var_or_default("THETA_SRC", asena_home + "/build/theta-src")
# what a process launched on the Thor needs to find the tree and its interpreters
thor_env := "ASENA_HOME=" + asena_home + " ASENA_ROOT=" + groot_root + " ASENA_PY=" + asena_py + " ASENA_DDS_PY=" + groot_dds_py + " SYSNAV_ROOT=" + sysnav_root

# Push backends/g1_real/ to the Thor (safe to re-run; no --delete)
groot-sync wheels="":
    ASENA_THOR_HOST={{groot_host}} ASENA_ROOT={{groot_root}} bash scripts/g1_real_sync.sh {{wheels}}

# Create the Thor-side venv and install the camera-server deps.
# depthai has aarch64 wheels; USB access may also need a udev rule (below).
groot-env:
    ssh {{groot_host}} 'test -x {{groot_py}} || python3 -m venv {{groot_root}}/backends/g1_real/venv'
    ssh {{groot_host}} '{{groot_py}} -m pip install -q --upgrade pip'
    ssh {{groot_host}} '{{groot_py}} -m pip install -q depthai pyzmq msgpack numpy pillow'
    ssh {{groot_host}} '{{groot_py}} -c "import depthai,zmq,msgpack,numpy,PIL;print(\"deps ok\", depthai.__version__)"'

# One-time: let non-root users open the OAK over USB
groot-udev:
    ssh -t {{groot_host}} 'echo "SUBSYSTEM==\"usb\", ATTRS{idVendor}==\"03e7\", MODE=\"0666\"" | sudo tee /etc/udev/rules.d/80-movidius.rules && sudo udevadm control --reload-rules && sudo udevadm trigger'

# YAM grippers. One-time, sudo asks: builds the gs_usb driver for the
# running kernel, loads it at boot, and names the CANable dongles can_right /
# can_left by USB serial, up at 1 Mbit/s on every boot. Re-run after a JetPack
# kernel update; `--uninstall` reverses it. Sync the repo first (just groot-sync).
# The two dongle serials come from ASENA_GRIPPER_SERIAL_RIGHT / _LEFT on this Mac
# and travel on the sudo command line (sudo drops an exported variable).
groot-grippers-install *args="":
    ssh -t {{groot_host}} 'sudo REPO="{{groot_root}}" ASENA_GRIPPER_SERIAL_RIGHT="{{gripper_serial_right}}" ASENA_GRIPPER_SERIAL_LEFT="{{gripper_serial_left}}" bash "{{groot_root}}/backends/g1_real/grippers/install_grippers.sh" {{args}}'

# READ-ONLY gripper status: CAN link health + motor registers (firmware, ids,
# comm-loss watchdog, shaft position). Sends register reads only; never enables
# or moves a motor. `--full` prints every register; `right` / `left` for one side.
# The dongle serials: ASENA_GRIPPER_SERIAL_RIGHT / _LEFT from this Mac when set,
# else the Thor's ~/.asena/grippers.json.
groot-grippers *args="":
    {{sshq}} {{groot_host}} 'ASENA_GRIPPER_SERIAL_RIGHT="{{gripper_serial_right}}" ASENA_GRIPPER_SERIAL_LEFT="{{gripper_serial_left}}" python3 "{{groot_root}}/backends/g1_real/grippers/probe.py" {{args}}'

# MOVES one gripper: gentle open-and-return (default -0.5 rad, about 9 mm;
# negative opens), torque <= 0.5 Nm, disable confirmed by the motor's feedback.
# -t so Ctrl-C reaches the script, which then stops and disables cleanly.
groot-gripper-test side="right" *args="":
    {{sshq}} -t {{groot_host}} 'python3 "{{groot_root}}/backends/g1_real/grippers/gentle_move.py" {{side}} {{args}}'

# Head-OAK -> torso calibration, eye-to-hand with a ChArUco board
# clamped to one gripper, arm HAND-GUIDED (SONIC off, gantry, drive unit up for
# the body wire, every OAK server stopped: just groot-oak-stop). Read-only for
# the robot. Procedure: backends/g1_real/head_calib/README.md.
groot-headcalib-snap n="3":
    {{sshq}} -t {{groot_host}} '"{{groot_py}}" "{{groot_root}}/backends/g1_real/head_calib/capture.py" --snap {{n}}'

groot-headcalib-capture side="left" *args="":
    {{sshq}} -t {{groot_host}} '"{{groot_py}}" "{{groot_root}}/backends/g1_real/head_calib/capture.py" --side {{side}} {{args}}'

# The same capture with a web UI: a live view of the head camera,
# STILL/MOVING from the body wire, and buttons (snap the board, start left/right, capture, auto,
# undo, finish). Serves http://<thor ip>:5586 from the camera venv in tmux 'headcalib';
# writes the files capture.py writes, so pull/board/solve/install are unchanged. Read-only for
# the robot; needs the drive unit up for the joint angles and every OAK server stopped.
groot-headcalib-web port="5586":
    #!/usr/bin/env bash
    set -euo pipefail
    p="{{port}}"; p="${p#port=}"
    just groot-oak-stop
    {{sshq}} {{groot_host}} "tmux kill-session -t headcalib 2>/dev/null; tmux new-session -d -s headcalib '{{groot_py}} -u {{groot_root}}/backends/g1_real/head_calib/calib_web.py --port $p 2>&1 | tee -a /tmp/headcalib_web.log'"
    sleep 6
    {{sshq}} {{groot_host}} 'tail -4 /tmp/headcalib_web.log'
    echo "open http://{{groot_host_ip}}:$p"

# Stop the calibration web UI (closes the camera; captured sessions stay in ~/head_calib).
groot-headcalib-web-stop:
    -{{sshq}} {{groot_host}} 'tmux send-keys -t headcalib C-c 2>/dev/null; sleep 2; tmux kill-session -t headcalib 2>/dev/null; echo "[headcalib] web UI stopped"'

groot-headcalib-pull:
    mkdir -p data/head_calib && rsync -a {{groot_host}}:head_calib/ data/head_calib/ && ls data/head_calib

# Identify the board from a snap session; square_mm = one square measured with a ruler.
groot-headcalib-board session square_mm:
    .venv/bin/python backends/g1_real/head_calib/board.py identify data/head_calib/{{session}}/frames/*.png --square-mm {{square_mm}} --out data/head_calib/{{session}}/board.json

groot-headcalib-solve session board:
    .venv/bin/python backends/g1_real/head_calib/solve.py data/head_calib/{{session}} --board {{board}}

# Install solved sessions on the Thor: install.py gates each one past
# `trustworthy` (frames, rms, leave-one-out, rotation sigma, a gross miss of the
# stock slot), merges result.json with the capture's intrinsics.json into ONE
# file, checks it with the device's own loader, and only on exit 0 is the file
# shipped over ssh stdin to ~/.asena/head_oak_calib.json (umask 077, a history
# copy kept, swapped in by mv; no rsync: the sync guard in tests/test_refs.py
# allows no data/ source). The device server reads it on its next call. Two
# sessions, one per arm (a left and a right): they must agree, and the tighter
# one is installed. ONE session needs --one-arm (`just groot-headcalib-install
# <session> --one-arm`): it installs NOT cross-checked, and says so.
groot-headcalib-install +sessions:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT
    # arguments starting with -- are install.py's flags (--one-arm), the rest session names
    paths=(); flags=()
    for s in {{sessions}}; do
      case "$s" in --*) flags+=("$s") ;; *) paths+=("data/head_calib/$s") ;; esac
    done
    # ${a[@]+...}: the Mac's bash 3.2 calls an empty array unbound under set -u
    .venv/bin/python backends/g1_real/head_calib/install.py ${paths[@]+"${paths[@]}"} ${flags[@]+"${flags[@]}"} --out "$tmp"
    # exit 0 with no file (a --help) ships nothing either
    test -s "$tmp" || { echo "install.py wrote no file: nothing shipped" >&2; exit 1; }
    # the first line on stdin is the sha256 of the file install.py checked: the Thor installs
    # those bytes or nothing (a pipe that broke mid-file must not land a truncated calibration).
    # The Thor side writes its own mktemp file beside the target and verifies, keeps and renames
    # THAT file, so two installs at once never swap in one another's bytes (with one shared
    # head_oak_calib.json.tmp, upload B could overwrite A's verified bytes before A's mv); the
    # trap removes it on every failure path.
    want=$(.venv/bin/python -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$tmp")
    { printf '%s\n' "$want"; cat "$tmp"; } | {{sshq}} {{groot_host}} 'set -eu; umask 077; \
      mkdir -p ~/.asena/head_calib_history; f=~/.asena/head_oak_calib.json; \
      t=$(mktemp "$f.XXXXXX"); trap "rm -f \"\$t\"" EXIT; trap "exit 1" HUP INT TERM; \
      IFS= read -r want || want=""; cat > "$t"; \
      test -s "$t" || { echo "empty file: nothing installed" >&2; exit 1; }; \
      got=$(sha256sum "$t" | cut -d" " -f1); \
      [ "$got" = "$want" ] || { \
        echo "the upload is not the file install.py checked: nothing installed" >&2; exit 1; }; \
      id=$(printf %s "$got" | cut -c1-12); \
      cp "$t" ~/.asena/head_calib_history/$(date +%Y%m%d-%H%M%S)_$id.json; \
      mv "$t" "$f"; trap - EXIT; echo "installed $f (calib_id $id)"'

# Revoke the installed head-OAK calibration: the file moves into the history
# (nothing is deleted), and pointing and the gripper overlays refuse from the
# device server's next call on. Reinstall with groot-headcalib-install.
groot-headcalib-revoke:
    {{sshq}} {{groot_host}} 'set -eu; umask 077; f=~/.asena/head_oak_calib.json; \
      if [ -e "$f" ]; then mkdir -p ~/.asena/head_calib_history; \
        d=~/.asena/head_calib_history/$(date +%Y%m%d-%H%M%S)_revoked.json; \
        mv "$f" "$d"; echo "revoked: moved to $d"; \
      else echo "no head-OAK calibration installed: nothing to revoke"; fi'

# Shorthands: `just groot-gripper-left` / `just groot-gripper-right [--delta-rad -1.0 ...]` (MOVES).
groot-gripper-left *args="":
    just groot-gripper-test left {{args}}

# One process owns the right gripper's CAN bus at 200 Hz and the drive
# (--grippers right) gateways it, so HALT/STOP/X freeze the jaws and KILL/Select
# make them limp. While it runs, groot-grippers and groot-gripper-test report the
# gripper busy (it holds the side lock). `telemetry` never enables the motor.
# `motion` and `mode=motion` spell the same: just passes `mode=motion` as the
# positional, which would pick the TELEMETRY unit silently, so the prefix is
# trimmed before the comparison (`||` needs `set lists` in just 1.57).
# The gripper SERVICE: `telemetry` (the default), or `motion` (token-gated home/close/open)
groot-gripper-service mode="telemetry" side="right":
    uv run python scripts/g1/stack_ctl.py start \
        {{ if side == "left" { "grippers_left" } else { "grippers" } }}{{ if trim_start_matches(mode, "mode=") == "motion" { "_motion" } else { "" } }}

groot-gripper-service-stop:
    -uv run python scripts/g1/stack_ctl.py stop grippers_motion
    -uv run python scripts/g1/stack_ctl.py stop grippers
    -uv run python scripts/g1/stack_ctl.py stop grippers_left_motion
    -uv run python scripts/g1/stack_ctl.py stop grippers_left

# Verbs: state | watch | home | calibrate --yes [--w-stroke-mm X] | close
# [--hold-nm 0.4] [--expect-mm 40] | open [--width-mm 60] | release | halt | kill
# | reset. home and calibrate MOVE the jaws end to end; calibrate only with
# nothing between them. Name the side before any flag (just binds by position):
# just groot-gripper calibrate right --yes.
# Talk to the right gripper service by hand; `watch` follows its telemetry
groot-gripper verb="state" side="right" *args="":
    {{sshq}} -t {{groot_host}} '{{groot_dds_py}} "{{groot_root}}/backends/g1_real/grippers/gripper_ctl.py" {{side}} {{verb}} {{args}}'

groot-gripper-right *args="":
    just groot-gripper-test right {{args}}

# Which libddsc does the binary resolve UNDER THE SOURCED ENV? Checking with a
# bare ldd over ssh is misleading — a non-interactive ssh never sources ROS, so
# it shows unitree's winning while the real launch loads ROS's.
groot-dds-resolve:
    ssh {{groot_host}} 'cd {{sonic_deploy}} && bash -c " \
      source scripts/setup_env.sh >/dev/null 2>&1; \
      echo \"  == as the launcher will see it ==\"; \
      ldd target/release/g1_deploy_onnx_ref | grep -E \"ddsc|ddscxx\""'

# Patch setup_env.sh so ROS's CycloneDDS stops shadowing unitree's. Idempotent;
# revert with `git checkout scripts/setup_env.sh` in the deploy checkout.
groot-fix-rosdds:
    ssh {{groot_host}} 'bash {{groot_root}}/backends/g1_real/sonic/fix_ros_dds.sh \
        {{sonic_deploy}}/scripts/setup_env.sh; \
      echo "== ROS entries left on LD_LIBRARY_PATH after sourcing =="; \
      cd {{sonic_deploy}} && bash -c "source scripts/setup_env.sh >/dev/null 2>&1; \
        echo \$LD_LIBRARY_PATH | tr : \"\n\" | grep -n ros || echo \"  (none)\""'

# Native build of the deploy_backup tree into build-native/ (build/ is the
# container build's cache; both write target/release/g1_deploy_onnx_ref, so do
# not run both). Procedure: backends/g1_real/SONIC_NATIVE.md.
groot-build-native cc="gcc" cxx="g++":
    ssh {{groot_host}} 'set -e; D={{sonic_deploy}}; cd $D; \
      echo "  compiler: $({{cxx}} --version | head -1)"; \
      if [ -f build-native/CMakeCache.txt ] && \
         ! grep -q "CMAKE_CXX_COMPILER:.*{{cxx}}$" build-native/CMakeCache.txt; then \
        echo "  compiler changed -> wiping build-native/ (cmake cannot switch in place)"; \
        rm -rf build-native; fi; \
      export CUDAARCHS=110 CMAKE_CUDA_ARCHITECTURES=110 IS_THOR=true; \
      cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER={{cc}} -DCMAKE_CXX_COMPILER={{cxx}} \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON 2>&1 | tail -6; \
      cmake --build build-native -j$(nproc) 2>&1 | tail -20'

# Sensor inventory + available modes + ALL 14 lens coefficients. Stops every OAK
# server first (depthai access is exclusive) through groot-oak-stop, so a
# supervised unit is stopped by the supervisor: a bare pkill would read on the
# STACK panel as an unrequested exit. The sleep lets the closed OAK
# re-enumerate. Does NOT restart anything: `just groot-oak-up [stereo]` after.
groot-oak-caps:
    just groot-oak-stop
    ssh {{groot_host}} 'sleep 2; {{groot_py}} {{groot_root}}/backends/g1_real/stream/oak_caps.py'

# USB-level OAK diagnosis: does the KERNEL see it? Separates "not enumerating"
# (cable/port/power) from udev permissions from a depthai-library problem.
# 03e7 = Movidius; the OAK enumerates as Myriad X, and re-enumerates with a
# DIFFERENT id once booted, which is why a half-dead process can hide it.
groot-oak-usb:
    ssh {{groot_host}} 'echo "== movidius/luxonis on USB =="; \
      lsusb 2>/dev/null | grep -iE "03e7|movidius|luxonis|intel" || echo "  NONE — kernel does not see it"; \
      echo; echo "== all USB devices =="; lsusb 2>/dev/null | head -12; \
      echo; echo "== recent USB kernel messages =="; \
      (dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null) | grep -iE "usb|03e7|myriad" | tail -8 || echo "  (dmesg needs sudo)"; \
      echo; echo "== udev rule present? =="; \
      ls -l /etc/udev/rules.d/80-movidius.rules 2>&1 | head -2'

# What OAK devices does the Thor actually see?
groot-oak-list:
    ssh {{groot_host}} '{{groot_py}} -c "import depthai as dai; ds=dai.Device.getAllAvailableDevices(); print(len(ds),\"device(s)\"); [print(\" \",d.deviceId,d.name,d.state.name) for d in ds]"'

# PREFLIGHT — verify every precondition before launching anything. READ-ONLY:
# starts nothing, stops nothing, never commands the robot. Run it first, always.
# Each check maps to a failure seen on the robot.
groot-preflight host=groot_host:
    {{thor_env}} ASENA_SONIC_DEPLOY={{sonic_deploy}} ASENA_THOR_IP={{groot_host_ip}} bash scripts/groot_preflight.sh {{host}}

# Is the Mid-360 (192.168.123.120) reachable, and who on the Thor holds the
# Livox host ports? The one PASSIVE answer when slamlane's livox driver and
# `stream_server --lidar` collide (one host owns the Mid-360). READ-ONLY: never
# transmits to the lidar — a host-config command would re-point its UDP stream.
groot-lidar-probe:
    ssh {{groot_host}} 'echo "== robot-net address on the Thor =="; \
      ip -4 addr show | grep -E "inet 192\.168\.123" || echo "  (none — the wire to the robot is down)"; \
      echo; echo "== Mid-360 at 192.168.123.120 =="; \
      ping -c 1 -W 1 192.168.123.120 >/dev/null 2>&1 && echo "  UP" || echo "  no reply"; \
      ip neigh show 192.168.123.120; \
      echo; echo "== Livox host ports: who holds them =="; \
      ss -lunp 2>/dev/null | grep -E "561[0-9]{2}|56[2-5]01" || echo "  none bound (nothing is consuming a Livox stream here)"; \
      echo; echo "== consumer processes (slamlane driver vs stream_server --lidar) =="; \
      pgrep -af "[l]ivox_ros_driver2|[s]tream_server|[m]id360|[s]lam_lane" | grep -v "bash -c" || echo "  none"'

# What did I just plug in? Read-only: USB inventory, the tail of the kernel log
# (which names the device as it enumerated), and any new network interface —
# a USB-C device may present as ethernet rather than as a USB peripheral.
groot-whatsplugged:
    ssh {{groot_host}} 'echo "== USB devices =="; lsusb 2>/dev/null || echo "  (no lsusb)"; \
      echo; echo "== last 25 kernel messages (newest last) =="; \
      dmesg 2>/dev/null | tail -25 || sudo -n dmesg 2>/dev/null | tail -25 \
        || echo "  (dmesg needs privileges — try: sudo dmesg | tail -25)"; \
      echo; echo "== network interfaces =="; ip -brief link show; \
      echo; echo "== block devices (is it just storage?) =="; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT 2>/dev/null | head -12; \
      echo; echo "== video / serial nodes =="; ls -l /dev/video* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || echo "  none"'

# Ask the lidar where it currently streams. TRANSMITS a read-only query to the
# device (does NOT change config, does NOT re-point the stream) — but it does
# talk to hardware another host is probably consuming, so it is a separate
# recipe from the fully passive probes above rather than folded into them.
groot-lidar-query:
    ssh {{groot_host}} '{{groot_root}}/backends/g1_real/venv/bin/python \
      {{groot_root}}/backends/g1_real/livox/mid360.py query'

# Fully passive: decode the Mid-360's 1 Hz broadcast beacon, if it emits one.
groot-lidar-beacon seconds="6":
    ssh {{groot_host}} '{{groot_root}}/backends/g1_real/venv/bin/python \
      {{groot_root}}/backends/g1_real/livox/mid360.py beacon --seconds {{seconds}}'

# Which interpreter on the Thor can actually import cyclonedds / the unitree SDK?
# The units that need them run under {{groot_dds_py}} (drive, drive_motion,
# drive_twin, the gripper services); the twin's .venv_sim has its own pair.
groot-dds-pythons:
    ssh {{groot_host}} 'for p in \
        {{groot_dds_py}} \
        {{groot_root}}/backends/g1_real/venv/bin/python \
        {{asena_py}} \
        {{groot_twin_root}}/.venv_sim/bin/python \
        /usr/bin/python3; do \
      [ -x "$p" ] || continue; \
      c=$($p -c "import cyclonedds; print(cyclonedds.__version__)" 2>&1 | tail -1); \
      u=$($p -c "import unitree_sdk2py; print(\"yes\")" 2>&1 | tail -1); \
      echo "$p"; echo "    cyclonedds: $c"; echo "    unitree_sdk2py: $u"; \
    done; \
    echo; echo "== any cyclonedds install on disk =="; \
    find {{asena_home}} -maxdepth 6 -name "cyclonedds*" 2>/dev/null | head -8'

# Recover an OAK that has dropped off the USB bus, without touching cables.
# Escalates: running-server check -> port re-bind (power cycle) -> advice.
# The port cycle needs root, so it prints the sudo line rather than failing.
groot-oak-recover:
    ssh -t {{groot_host}} 'sudo bash {{groot_root}}/backends/g1_real/stream/oak_recover.sh \
        || bash {{groot_root}}/backends/g1_real/stream/oak_recover.sh'

# The head OAK for the coding-agent lane, ON DEMAND: never started by
# groot-up or groot-mode. mode=color starts the `oak` unit (CAM_A 1280x800
# raw, the calibration's image, on :5583, REP :5584); mode=stereo starts
# `oak_stereo` (the same, plus depth aligned to it on :5585). The two exclude
# each other in the supervisor, so switching is just the other start. Then it
# checks FRAMES, because started is not streaming: a held or absent OAK makes
# the unit exit 2 inside the start's survival window (the start reports it),
# but a present one still takes seconds to boot. 20 s covers a first open that
# fails once plus the unit's 2 s backoff and reopen.
# `stereo` and `mode=stereo` spell the same: just passes `mode=stereo` as the
# positional, so the body strips the prefix before reading it.
# The head OAK unit on demand: `color` → oak, `stereo` → oak_stereo, then waits for FRAMES.
groot-oak-up mode="color":
    #!/usr/bin/env bash
    set -euo pipefail
    m="{{mode}}"; m="${m#mode=}"
    case "$m" in
      color)  unit=oak ;;
      stereo) unit=oak_stereo ;;
      *) echo "[oak] unknown mode $m (color | stereo)"; exit 2 ;;
    esac
    uv run python scripts/g1/stack_ctl.py start $unit
    silent() {
        echo "[oak] $1 is SILENT: the unit runs but publishes nothing. Its log (the unit"
        echo "      says why: open failed, no frame, USB speed); \`just groot-oak-usb\` for the bus:"
        {{sshq}} {{groot_host}} "tail -12 /tmp/asena-stack/$unit.log" || true
        exit 1
    }
    uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} --port 5583 --topic oak_rgb --seconds 20 || silent oak_rgb
    if [ "$unit" = oak_stereo ]; then
        uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} --port 5585 --topic oak_depth --seconds 20 || silent oak_depth
    fi

# Stop the head OAK, whichever server holds it: each holds the OAK's USB handle
# (depthai access is exclusive), so a restart or another server needs this
# first. The supervisor units FIRST: a pkill of a supervised unit reads
# on the STACK panel as an unrequested exit. Then the pkill, as the fallback for
# a hand-launched head_oak_server.py, which unwinds on the signal and closes the
# device.
# Sensor-only, never touches motion.
# The supervisor is pinged first (5 s: a status pass pgreps every unit) because
# without it (before groot-up) each REQ waits out its whole
# receive timeout: a send to a closed port succeeds at once (measured: ~50 s
# for the two units at stack_ctl's default 25 s). The stop's own timeout sits
# above the units' stop_grace_s (8 s), which a supervised stop waits out.
groot-oak-stop:
    -if uv run python scripts/g1/stack_ctl.py --timeout 5 ping > /dev/null; then \
        uv run python scripts/g1/stack_ctl.py stop oak_stereo oak --timeout 12; \
    else echo "[oak] no stack supervisor on :5564: only the pkill fallback below"; fi
    ssh {{groot_host}} 'pkill -f "[o]ak_server.py" && echo "stopped a hand-launched server" || echo "no hand-launched server running"'

# What can the Thor reach? HF, GitHub and PyPI (the installers) and the coding
# agent's model APIs (Claude: api.anthropic.com; Codex: chatgpt.com). The
# wifi/deck picture is `just groot-network`; this is egress only.
groot-net:
    ssh {{groot_host}} 'for h in huggingface.co github.com pypi.org api.anthropic.com chatgpt.com; do \
        printf "%-30s " "$h"; \
        getent hosts $h >/dev/null 2>&1 && printf "dns:ok " || printf "dns:FAIL "; \
        curl -s -o /dev/null -m 8 -w "http:%{http_code}\n" https://$h 2>/dev/null || echo "http:FAIL"; \
      done; echo; echo "== default route =="; ip route show default'

# Copy the SONIC ONNX pair (model_step_100000_{encoder,decoder}.onnx) into the
# deploy tree's policy/ (sonic_deploy). The pair is not in this repo: put it on
# the Thor and name its directory with ASENA_SONIC_SRC (SONIC_NATIVE.md, step 2).
# Purely ADDITIVE (cp -n): creates a new policy/ subdir, touches
# no existing file. The relative --cp it prints is what the SONIC launch line
# uses (groot-sonic-cmd).
groot-sonic-mirror dest=sonic_deploy:
    @[ -n "{{sonic_src}}" ] || { echo "[sonic] set ASENA_SONIC_SRC to the Thor directory that holds the ONNX pair" >&2; exit 2; }
    ssh {{groot_host}} 'set -e; \
      SRC={{sonic_src}}; \
      DST={{dest}}/policy/{{sonic_policy}}/exported; \
      mkdir -p $DST; \
      cp -n $SRC/model_step_100000_encoder.onnx $DST/ 2>/dev/null || true; \
      cp -n $SRC/model_step_100000_decoder.onnx $DST/ 2>/dev/null || true; \
      ls -l $DST; \
      echo; echo "--cp, relative to the deploy tree:"; \
      echo "  policy/{{sonic_policy}}/exported/model_step_100000"'

# PRINT the SONIC launch line (never runs it — SONIC is human-launched so the
# keyboard 'O' e-stop stays reachable). The same block as the launch section of
# backends/g1_real/SONIC_NATIVE.md; scripts/g1/drive_ctl.py sends the operator
# here.
#
# Why groot-fix-rosdds must have run on this tree first: setup_env.sh
# auto-sources any ROS distro it finds, which puts /opt/ros/jazzy/lib ahead of
# unitree's bundled CycloneDDS. The process then loads unitree's libddscxx (C++
# binding) against JAZZY's libddsc (C core) — two different builds — and the
# first DDS topic it creates is freed by an allocator that never owned it:
# `free(): invalid pointer`, SIGABRT in the hardware task, ~1 ms in. Verified by
# a backtrace; groot-dds-resolve shows which libddsc wins.
groot-sonic-cmd:
    @echo 'cd {{sonic_deploy}}'
    @echo 'bash deploy.sh real \'
    @echo '  --cp policy/{{sonic_policy}}/exported/model_step_100000 \'
    @echo '  --obs-config policy/token/three_mode/observation_config_heading.yaml \'
    @echo '  --input-type zmq_manager --zmq-host localhost --zmq-port 5556'
    @echo ''
    @echo '# robot SUPPORTED for startup; wait for "Init Done" (~40 s); keep this pane'
    @echo '# focused — O is the keyboard e-stop; the remote'"'"'s X (HALT) and Select (KILL) act through the drive.'

# WHICH CODE IS ON THE ROBOT. The Thor's checkout is populated by rsync, not
# by git, so it has no .git to ask, and without a stamp the flight recorder's
# provenance has an empty commit. Every sync drops a stamp of what the MAC was
# at when it pushed; that is the only place the answer exists.
# `dirty` is scoped to the trees the sync CARRIES (see groot-sync-*), not
# the whole checkout: an edit outside the synced trees (e.g. tests/) does not
# change one byte on the robot, and a drift check that cries DIRTY whenever
# unrelated work is open gets ignored — and then a stale tree goes unnoticed.
_groot-stamp:
    @uv run python scripts/g1/stamp_sync.py {{groot_host}} {{groot_root}}

# Ship the asena/ package (a PYTHONPATH package on the Thor, not a pip install):
# the deck (asena.web.g1_real_viewer), the device server (asena.device.server)
# and the facade's helpers import it.
groot-sync-asena:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/asena'
    rsync -a -e '{{sshq}}' --exclude __pycache__ \
        --exclude '* [0-9].*' asena/ {{groot_host}}:{{groot_root}}/asena/
    @echo "[groot] synced asena/ (incl. web/static — the remote deck serves it)"
    @just _groot-stamp

# Repair the runtime venv's pure-Python deps (the venv is hand-built; torch
# stays untouched). groot-preflight points here when its deps section fails.
# Default list = what the facade, deck and recorder import at runtime; pass
# your own: `just groot-venv-deps mcap`. msgpack matters most: the obs
# decoder imports it lazily inside its read loop, so a missing msgpack does not
# fail at startup — it kills the obs THREAD while the facade reports healthy.
groot-venv-deps *pkgs="msgpack pyzmq numpy pillow fastapi uvicorn mcap":
    ssh {{groot_host}} 'export PATH=$HOME/.local/bin:$PATH; \
      uv pip install -q --python {{asena_py}} {{pkgs}} || \
        { {{asena_py}} -m ensurepip -q && \
          {{asena_py}} -m pip install -q {{pkgs}}; }; \
      {{asena_py}} -c "import msgpack, zmq, numpy, PIL; print(\"  deps ok: msgpack\", msgpack.version)"'

# Theta X 360 stream BY HAND: the same argv as the `theta` supervisor unit
# (stack_supervisor.py) — the fallback when the unit will not start; prefer
# `uv run python scripts/g1/stack_ctl.py start theta`. PUB rgb360 (equirect
# JPEG) on :5571, REP :5570 — the camera's OWN port pair, independent of the
# lidar's :5560/:5561, so either restarts without blinking the other. 5557 is
# deliberately avoided: the SONIC deploy listens there. --no-realsense/--no-depth
# because this G1 has no D435i; --no-state because the drive server owns lowstate.
#
# The Theta must be in LIVE MODE or nothing streams: USB id 05ca:2717, versus
# 05ca:0373 in still mode. theta_loop polls every 10 s and self-heals, so you can
# flip the mode on the device without restarting this.
#
# mode 2K matches the unit. Pass mode=4K for the full-resolution stream, at
# ~5 fps instead of ~10 and ~690 KB/frame instead of ~185. --theta-hz caps the
# laptop's share of the link.
#
# IF THE DECK FREEZES ON A STALE FRAME while the robot reports healthy
# streaming, it is almost certainly NOT bandwidth: a network partition leaves
# the viewer's SUB half-open and ZMQ does not always recover it. Confirm with
# `uv run python scripts/g1/camera_check.py` (asks the facade on the robot for a
# pano — a fresh frame means the robot side is fine) and then restart the
# viewer, not the camera.
groot-theta-server mode="2K" hz="2" *args="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real && \
        venv/bin/python -u stream/stream_server.py \
          --theta --theta-mode {{mode}} --theta-hz {{hz}} \
          --no-realsense --no-depth --no-state \
          --pub-port 5571 --rep-port 5570 {{args}}'

# Mount height + roll/pitch from a floor-plane fit, and the near-field self-hit
# envelope. READ-ONLY, no motion authority. --clear-space asserts nothing but
# the robot is within 1.5 m so the self-hit radius can be reported.
groot-lidar-extrinsic seconds="20" *args="":
    ssh {{groot_host}} '{{thor_env}} {{groot_dds_py}} \
        {{groot_root}}/backends/g1_real/sensor_tests/test_lidar_extrinsic.py \
        --seconds {{seconds}} {{args}}'

# Stop the supervisor WITHOUT stopping what it started.
#
# It outlives its ssh session (start_new_session on the children, and the
# supervisor itself is not reliably in the tty's process group), so closing the
# terminal leaves :5564 bound and the next launch dies with "Address already in
# use". The units keep running on purpose — they are separate sessions, and a
# supervisor restart is a control-plane action, not a stack teardown. Needed
# whenever a unit's argv changes, though the `units` property re-reads argv per
# request, so that is rare.
groot-stack-kill:
    ssh {{groot_host}} 'pkill -f "[s]tack_supervisor.py"' || true

# Start the deck ON the Thor (the `deck` supervisor unit; groot-up restarts it,
# so this is the by-hand door). Reach it at http://<thor-ip>:8092 on the wire.
# Panels that have no source say NO SIGNAL rather than vanishing, so a half-up
# stack is visible. Telemetry remotely is fine; ARM belongs to an operator at
# the robot.
groot-deck-remote:
    uv run python scripts/g1/stack_ctl.py start deck
    @echo "[deck-remote] wire:      http://{{groot_host_ip}}:8092"

# --oak-pub feeds the agent deck's HEAD CAM pane on a grasp card. The
# SUB takes every full-size oak_rgb frame while the oak or oak_stereo unit runs
# (on demand: groot-up never starts it), and nothing otherwise.
# The deck on the Mac: the agent deck at / (and /agent).
groot-deck port="8092" *args="":
    -pkill -f "asena.web.g1_real_viewer.*--port {{port}}" 2>/dev/null
    -lsof -ti:{{port}} 2>/dev/null | xargs kill -9 2>/dev/null
    @sleep 2
    uv run python -m asena.web.g1_real_viewer \
        --robot-host {{groot_host_ip}} --pub-port 5561 --rep-port 5560 \
        --theta-pub {{groot_host_ip}}:5571 \
        --lidar-pub {{groot_lidar_ep}} \
        --plan-pub {{groot_host_ip}}:5565 \
        --oak-pub {{groot_host_ip}}:5583 --body-pub {{groot_host_ip}}:5573 --oak-rep {{groot_host_ip}}:5584 \
        --drive tcp://{{groot_host_ip}}:5562 \
        --stack tcp://{{groot_host_ip}}:5564 \
        --probe tcp://{{groot_host_ip}}:5566 \
        --nav tcp://{{groot_host_ip}}:5568 \
        --port {{port}} {{args}}

# Is the Theta actually enumerated, and in which mode? Identifies by the string
# the DEVICE reports, not by vendor id — it exposes three ids and only one
# streams (see stream/theta_state.sh).
groot-theta-check:
    ssh {{groot_host}} 'sh {{groot_root}}/backends/g1_real/stream/theta_state.sh; \
      echo "  :5571 (rgb360 pub) $(ss -ltn | grep -q :5571 && echo bound || echo free)"'

# --lidar-pub is passed by DEFAULT so the feasibility verdict cannot be silently
# absent: without it the route check errors, _lidar_check swallows that and
# returns None, and the leg runs with no lidar and no complaint. That is the
# wrong default for a safety feature. Needs the lidar or slamlane unit on
# :5561; if neither is up, the check reports usable=false rather than
# pretending the lane is clear.
# MIRRORS the facade unit in stack_supervisor.py — same ports, same safety
# argv; when a flag changes there, change it here. A hand-launched facade that
# skips them is an ungated, deadman-less facade that LOOKS identical from the
# deck. Prefer `stack_ctl.py restart facade`.
groot-nav-facade *args="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_mujoco && \
        rm -f /tmp/asena-g1-nav.sock && \
        PYTHONPATH={{groot_root}} {{thor_env}} \
        {{asena_py}} -u nav_facade.py \
          --socket ipc:///tmp/asena-g1-nav.sock \
          --drive tcp://127.0.0.1:5562 --lidar-pub 127.0.0.1:5561 \
          --plan-pub 5565 --probe-port 5566 --nav-port 5568 \
          --ext-deadman-s 5 --auth-token-file ~/.asena/gate_token \
          --stream-host 127.0.0.1 --stream-port 5571 {{args}}'

# Push EVERY tree the robot runs from, in one go.
#
# The Thor's checkout is assembled from six independent rsyncs into different
# subtrees, and a bring-up needs whichever ones the day's work touched. Getting
# that wrong does not fail loudly: the process starts, serves stale code, and
# reports healthy. With `asena/nav` synced but `backends/g1_mujoco` not, for
# one, the facade runs a stale plan path while every port and process looks
# correct.
#
# Cheap (rsync ships deltas), so the habit is: sync-all, then bring up.
groot-sync-all: groot-sync groot-sync-asena groot-sync-nav groot-sync-scripts groot-sync-refs groot-sync-model
    @echo "[groot] all runtime trees synced — restart any process you changed"

# The MuJoCo Menagerie G1 model (38 MB with meshes): the upper-body validator
# refuses every trajectory without it, and groot-sync-nav excludes assets and
# *.xml on purpose (GR00T's own assets are fetched robot-side).
# rsync is incremental, so this costs nothing after the first run. The
# device server's venv also needs `pip install mujoco`.
# The model the validator uses is BUILT here first: g1_with_yam.xml, Menagerie's
# g1.xml plus refs/robot/gripper_yam.json (stdlib only, no mujoco).
groot-sync-model:
    uv run --no-sync python -m asena.device.robot_model
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/backends/g1_mujoco/assets/menagerie/unitree_g1'
    rsync -a -e '{{sshq}}' --exclude '*.png' \
        backends/g1_mujoco/assets/menagerie/unitree_g1/ \
        {{groot_host}}:{{groot_root}}/backends/g1_mujoco/assets/menagerie/unitree_g1/
    @echo "[groot] synced the G1 model with the YAM grippers (validator)"

# Back up the agent's own work from the Thor (one way) into data/coding_agent/, which
# git ignores: its workspace (notes.md, normal.md, skills/ — the memory it carries between
# tasks), a git bundle of the workspace's own history (every per-task commit, restorable with
# `git clone workspace.bundle`), the transcripts, and the small files of each task's scratch.
# ONE WAY, Thor -> Mac: the live workspace is the robot's; never push this copy back. Read-only
# on the Thor, safe during a task.
groot-pull-agent:
    @if ! {{sshq}} {{groot_host}} 'test -d /srv/asena_agent/workspace.git' 2>/dev/null; then echo "[pull] no agent workspace on the Thor (or Thor unreachable) — nothing to pull"; exit 0; fi; \
    d=data/coding_agent; mkdir -p $d/workspace $d/transcripts $d/scratch; \
    {{sshq}} {{groot_host}} 'git --git-dir=/srv/asena_agent/workspace.git bundle create /tmp/agent_workspace.bundle --all >/dev/null 2>&1 && echo "[pull] bundled $(git --git-dir=/srv/asena_agent/workspace.git rev-list --all --count) workspace commits"'; \
    rsync -a -e '{{sshq}}' {{groot_host}}:/tmp/agent_workspace.bundle $d/workspace.bundle; \
    rsync -a --delete -e '{{sshq}}' --exclude .git --exclude refs --exclude __pycache__ {{groot_host}}:/srv/asena_agent/workspace/ $d/workspace/; \
    rsync -a -e '{{sshq}}' {{groot_host}}:/srv/asena_agent/transcripts/ $d/transcripts/; \
    rsync -a -e '{{sshq}}' --max-size=1m --exclude 'claude-*' --exclude __pycache__ --exclude '*.pyc' {{groot_host}}:/srv/asena_agent/scratch/ $d/scratch/; \
    echo "[pull] $d: $(du -sh $d | cut -f1) — $(ls $d/workspace/skills 2>/dev/null | wc -l | tr -d ' ') skills · $(ls $d/transcripts | wc -l | tr -d ' ') transcripts · $(ls $d/scratch | wc -l | tr -d ' ') scratch dirs"

groot-sync-refs:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/refs'
    rsync -a -e '{{sshq}}' --exclude __pycache__ refs/ {{groot_host}}:{{groot_root}}/refs/
    @echo "[groot] synced refs/ (frozen checklists the device unit reads)"
    @just _groot-stamp

# Robot-side scripts: scripts/g1 + scripts/eval + scripts/coding_agent — WHOLE
# DIRECTORIES, not a hand-kept list: a hand-kept list sooner or later misses a
# file such as flight_recorder.py, and then the deck's REC button (which
# launches it from {{groot_root}}) cannot work on the robot no matter what else
# is fixed. The files are a few KB each; forgetting one costs a session's tape.
groot-sync-scripts:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/scripts/g1 {{groot_root}}/scripts/eval'
    rsync -a -e '{{sshq}}' --exclude __pycache__ --exclude '* [0-9].*' \
        scripts/g1/ {{groot_host}}:{{groot_root}}/scripts/g1/
    rsync -a -e '{{sshq}}' --exclude __pycache__ \
        scripts/eval/ {{groot_host}}:{{groot_root}}/scripts/eval/
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/scripts/coding_agent'
    rsync -a -e '{{sshq}}' --exclude __pycache__ scripts/coding_agent/ {{groot_host}}:{{groot_root}}/scripts/coding_agent/
    @echo "[groot] synced scripts/g1/ + scripts/eval/ (sidecars, recorder, bag_eval) + scripts/coding_agent/ (the coding agent's harness)"
    @just _groot-stamp

# The device server by hand: the supervisor's device unit is
# fixed-argv by design (never wire-supplied). This RESTARTS it (a restart picks
# up a sync, where `start` adopts the running copy) and VERIFIES by asking
# /tools what is actually served — the supervisor refuses to double-start over
# a server it did not launch ("started outside this supervisor"), which is the
# protection working. The normal door is `just groot-mode coding_agent` (or
# groot-up); this is the verified manual restart. Logs: the STACK panel, or
# `uv run python scripts/g1/stack_ctl.py tail device`.
# Every hop is timed out, route-aware and NARRATED: the supervisor ping goes
# first with 3 s, because stack_ctl's default 25 s supervisor timeout otherwise
# runs first and invisibly whenever the supervisor is down; then the restart;
# then the check against the live /tools. A recipe that can be slow must say
# which hop it is on.
groot-device toolset="raw":
    #!/usr/bin/env bash
    set -uo pipefail
    # THE DEVICE IS A SUPERVISOR UNIT: the supervisor launches
    # it, and its stop guard refuses to tear it down while a proposal is
    # approved. A server launched outside the supervisor is refused by name.
    case "{{toolset}}" in
      raw) unit=device ;;
      *) echo "[device] unknown arm {{toolset}} (raw)"; exit 2 ;;
    esac
    HOST={{groot_host_ip}}
    if ! uv run python scripts/g1/stack_ctl.py ping --host "$HOST" --timeout 3 >/dev/null 2>&1; then
        echo "[device] NO supervisor reachable at $HOST — just groot-svc-stack (or groot-up) first"; exit 1
    fi
    echo "[device] route: $HOST · unit: $unit"
    uv run python scripts/g1/stack_ctl.py restart "$unit" --host "$HOST" --timeout 20 || { \
        echo "[device] the supervisor REFUSED or failed the restart — read its reason above"; \
        echo "[device] (a device server started outside the supervisor? stop it where it was launched)"; exit 1; }
    sleep 3
    echo "[device] verifying against the live server"
    curl -s -m 5 "http://$HOST:5580/tools" | \
        python3 -c "import json,sys; d=json.load(sys.stdin); got=str(d.get('toolset','')).split('+')[0]; assert got=='{{toolset}}', got; print('[device] toolset:', d['toolset'], '| serving', len(d['tools']), 'tools')" \
        || { echo "[device] VERIFY FAILED (wrong arm or no answer)"; uv run python scripts/g1/stack_ctl.py tail "$unit" --host "$HOST" --timeout 5 | tail -8; exit 1; }
    echo "[device] done — the line above came from the live server"

# THE ONE DOOR to the operator (the deck's STACK buttons stay, so the
# supervisor's stop guard on the device unit is what actually guards it; this
# recipe is the deliberate way to start or stop the coding agent's lane).
#   just groot-mode coding_agent         # the coding agent's lane: the device unit, MANUAL only
#   just groot-mode none                 # stop the device unit -> platform
groot-mode mode:
    #!/usr/bin/env bash
    set -uo pipefail
    H={{groot_host_ip}}
    echo "[mode] before:"; uv run python scripts/g1/mode_check.py --host $H | python3 -c "import json,sys; d=json.load(sys.stdin); print('   ', d['mode'], ('— ' + d['why']) if d['why'] else '', '| proposal:', d['pending_proposal'])"
    case "{{mode}}" in
      coding_agent) start="device"; stop="" ;;
      none)         start="";       stop="device" ;;
      *) echo "[mode] unknown mode {{mode}} (coding_agent | none)"; exit 2 ;;
    esac
    if [ -n "$start" ]; then
        uv run python scripts/g1/stack_ctl.py start $start --host $H --timeout 20 || { echo "[mode] REFUSED by the supervisor — read the reason above; HALT first, then retry"; exit 1; }
    else
        uv run python scripts/g1/stack_ctl.py stop $stop --host $H --timeout 20
    fi
    sleep 2
    # verify what is SERVED, not what was asked
    case "{{mode}}" in
      coding_agent) curl -s -m 5 http://$H:5580/tools | python3 -c "import json,sys; d=json.load(sys.stdin); got=str(d['toolset']).split('+')[0]; assert got=='raw', got; print('[mode] device serves', d['toolset'], len(d.get('tools', [])), 'tools — MANUAL only: every card waits for a person to press GO')" || { echo "[mode] VERIFY FAILED: device does not serve raw"; exit 1; } ;;
    esac
    # a stale reflection gate from a crashed session must not outlive the switch
    tok=$(cat ~/.asena/gate_token 2>/dev/null || true)
    [ -n "$tok" ] && curl -s -m 3 -X POST http://$H:5580/phase -H 'Content-Type: application/json' -d "{\"params\":{\"phase\":\"idle\",\"token\":\"$tok\"}}" >/dev/null 2>&1 || true
    # `none` derives as `platform` (no operator unit) — expect that
    exp="{{mode}}"; [ "$exp" = "none" ] && exp=platform
    echo "[mode] after:"; uv run python scripts/g1/mode_check.py --host $H --expect "$exp" | python3 -c "import json,sys; d=json.load(sys.stdin); print('   ', d['mode'], ('— ' + d['why']) if d['why'] else '')"

# A stale APPROVED proposal record (the deck's tick loop is gone, the robot
# already halted) blocks a stop or restart of the device unit: clear it
# explicitly. Tokenless de-escalation on the facade's read-only probe.
groot-proposal-clear:
    uv run python - << 'PY'
    import zmq, json
    s = zmq.Context.instance().socket(zmq.REQ); s.RCVTIMEO = 3000; s.LINGER = 0
    s.connect("tcp://{{groot_host_ip}}:5566")
    s.send_json({"action": "pixel_proposal_respond", "params": {"decision": "clear", "denied_by": "human_clear"}})
    print(json.dumps(s.recv_json())[:300])
    PY

# Bind a recording to a deliberate version: tag HEAD, push nothing.
# Every bag already carries the commit; a tag names the version on purpose.
groot-tag name:
    git tag -a {{name}} -m "platform tag {{name}} ($(date -u +%Y-%m-%dT%H:%MZ))"
    @echo "[tag] {{name}} -> $(git rev-parse --short HEAD). Sync so the stamp sees it: just groot-sync-all"

# Bags live on the Thor; their evaluation runs on the Mac (scripts/eval/bag_eval.py).
groot-bags-pull:
    mkdir -p bags
    rsync -a --info=progress2 -e '{{sshq}}' \
        --include='deck-*.mcap' --include='*.eval.json' --include='*.eval.md' --exclude='*' \
        {{groot_host}}:{{groot_root}}/bags/ bags/
    @ls -lht bags/*.mcap 2>/dev/null | head -5

# The Mac's copy of the gate token: groot-mode clears a stale
# reflection gate on the device with it. 0600, never in the repo.
groot-token-pull:
    mkdir -p ~/.asena && umask 077 && {{sshq}} {{groot_host}} 'cat ~/.asena/gate_token' > ~/.asena/gate_token && chmod 600 ~/.asena/gate_token && echo "[token] pulled ($(wc -c < ~/.asena/gate_token | tr -d ' ') bytes)"

# Is the robot running THIS checkout? The Mac's repo and the Thor's rsynced
# checkout (no .git to interrogate) drift independently and silently, and a
# synced file that no process re-read is still not deployed (deploy_check.py).
groot-drift:
    @uv run python scripts/g1/deploy_check.py --host {{groot_host}} \
        --root {{groot_root}} --repo {{justfile_directory()}}

# Is the SLAM map calling the robot's OWN floor an obstacle? Live,
# every map (~2 s), over the wire by default; `just groot-map-health host=<wifi ip>`
# when the wire is out. Climbing numbers during a session = people standing on
# the robot's path long enough to be remembered — move them.
groot-map-health host=groot_host_ip:
    uv run python scripts/g1/map_health.py --host {{host}}

# The Thor's network in one block — wifi, the robot wire, which deck URL this
# Mac can open, the model provider round trip ("deck not on" has several
# different causes; this names the one in play).
groot-network:
    @uv run python scripts/g1/net_status.py --host {{groot_host}} --ip {{groot_host_ip}}

# The wifi keeper: the wifi profile retries forever, the robot's own user may
# control NetworkManager without a password (polkit), and a one-minute cron brings the profile
# back whenever the device is not connected. One sudo, once; `profile` is the NM connection name
# (default: ASENA_WIFI_PROFILE).
groot-wifi-install profile=wifi_profile:
    @[ -n "{{profile}}" ] || { echo "[wifi] name the NetworkManager connection: just groot-wifi-install <profile>, or set ASENA_WIFI_PROFILE" >&2; exit 2; }
    ssh -t {{groot_host}} 'sudo PROFILE={{profile}} bash "{{groot_root}}/backends/g1_real/scripts/wifi_keeper_install.sh"'

# Bring the wifi up now (no sudo once the keeper's polkit rule is installed) and show it.
groot-wifi-up profile=wifi_profile:
    @[ -n "{{profile}}" ] || { echo "[wifi] name the NetworkManager connection: just groot-wifi-up <profile>, or set ASENA_WIFI_PROFILE" >&2; exit 2; }
    {{sshq}} {{groot_host}} 'nmcli con up {{profile}} 2>&1 | tail -1; sleep 3; nmcli -t -f GENERAL.STATE,GENERAL.CONNECTION dev show wlP1p1s0 | tr "\n" " "; ip -br addr show wlP1p1s0 | awk "{print \$3}"; tail -n 3 /tmp/wifi_keeper.log 2>/dev/null'

# The AGENT jail's hostile probe: as asena-agent, through the seccomp wrapper.
# It covers raw CAN, packet sockets, io_uring, namespaces, the gripper lock dir, cron, groups,
# sshd, the workspace gitdir, and the controls that must keep working; it opens sockets only and
# never sends a frame. `just groot-agent-jail-probe bash` is the BEFORE run through the plain
# /bin/bash sudoers road (--expect-leak); once scripts/g1/thor_agent_jail.sh has run, sudo refuses
# that road. `road=bash` spells the same: just passes it as the positional, so the body strips
# the prefix before reading it.
groot-agent-jail-probe road="wrapper":
    #!/usr/bin/env bash
    set -uo pipefail
    r="{{road}}"; r="${r#road=}"
    py={{asena_py}}
    probe={{groot_root}}/scripts/g1/jail/agent_jail_probe.py
    if [ "$r" = "bash" ]; then
        run="sudo -n -u asena-agent -g asena /bin/bash -c 'cd /srv/asena_agent && $py $probe --expect-leak'"
    else
        run="sudo -n -u asena-agent -g asena /usr/local/libexec/asena/agent-exec -c 'cd /srv/asena_agent && $py $probe'"
    fi
    {{sshq}} {{groot_host}} "$run"

# Ship backends/g1_mujoco/ — nav_facade.py and its planner helpers are the
# facade the agent drives through, and groot-sync (g1_real only) does not carry
# them. They import no `asena` core beyond PYTHONPATH, so the runtime venv runs
# them as-is. assets/ and *.xml are excluded: the model travels by
# groot-sync-model.
groot-sync-nav:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/backends/g1_mujoco'
    rsync -a -e '{{sshq}}' --exclude __pycache__ --exclude assets --exclude '*.xml' \
        --exclude '* [0-9].*' backends/g1_mujoco/ {{groot_host}}:{{groot_root}}/backends/g1_mujoco/
    @echo "[groot] synced backends/g1_mujoco/"
    @just _groot-stamp

# Power/clock state — jetson-ai-lab's openpi-on-Thor tutorial requires
# `nvpmodel -m 0` + `jetson_clocks` for its numbers, but Thor MAXN is 130 W
# against the G1's 120 W aux rail, so max mode may be unsafe on battery (see
# groot-clocks-max for the in-budget pin). Read-only: reports, changes nothing.
groot-power:
    ssh {{groot_host}} 'echo "== nvpmodel =="; sudo -n nvpmodel -q 2>/dev/null || nvpmodel -q 2>&1 | head -4; \
      echo; echo "== L4T / JetPack =="; cat /etc/nv_tegra_release 2>/dev/null | head -1; \
      dpkg -l nvidia-l4t-core 2>/dev/null | tail -1; \
      echo; echo "== clocks =="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; \
      echo; echo "== GPU railgating (JetPack 7.0 GA gotcha) =="; \
        cat /sys/bus/pci/devices/0000:01:00.0/power/control 2>/dev/null || echo "  n/a"; \
      echo; echo "== thermal =="; \
        for z in /sys/devices/virtual/thermal/thermal_zone*/; do \
          printf "  %s %s\n" "$(cat $z/type 2>/dev/null)" "$(cat $z/temp 2>/dev/null)"; done | head -6'

# Pin clocks to max WITHIN the current nvpmodel budget (does NOT raise the
# 120 W cap, so it stays inside the G1's 120 W aux rail — unlike nvpmodel -m 0,
# which is 130 W MAXN and over budget on battery). Needs sudo; reverts on reboot.
groot-clocks-max:
    ssh -t {{groot_host}} 'sudo jetson_clocks && echo "--- after ---" && sudo jetson_clocks --show 2>/dev/null | head -8'

# The DDS python stack drive_server needs (unitree_sdk2py + cyclonedds).
#
# We do NOT build cyclonedds here. pip install cyclonedds fails on this Thor:
# the binding compiles against INTERNAL headers (dds/ddsi/ddsi_radmin.h) that
# the installed /usr/local prefix does not ship, even though it has
# lib/libddsc.so and include/dds/dds.h. A venv that already holds a working
# pair (GR00T-WholeBodyControl's, for one) is the DDS interpreter: point
# ASENA_DDS_PY at it rather than rebuild the C library.
groot_dds_py := env_var_or_default("ASENA_DDS_PY", asena_home + "/.venv_dds/bin/python")

# Can drive_server run here? Exercises the real resolver (sdk_path.py) under the
# DDS interpreter the units use. Read-only.
groot-drive-env:
    ssh {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && {{thor_env}} {{groot_dds_py}} sdk_path.py'

# Hand-launched drive server over ssh -t (the fallback for the drive/drive_motion
# supervisor units; prefer `uv run python scripts/g1/stack_ctl.py start
# drive_motion`). Motion is REFUSED unless allow="--allow-motion", and arming is
# still a separate step on the deck. Profile `real` = the hardware-validated
# config (upper body released on IDLE, MODE_IDLE turn-in-place, anchor estimator
# off).
#
# --wire legacy = deploy_backup's 1280-byte frames (its zmq_manager has no
# msgpack path, so `thor` frames would parse as garbage, not be rejected).
# --keep-external-sonic because SONIC is human-launched: spawning it
# risks a second writer on rt/lowcmd. --auth-token-file + --grippers right,left
# are the gateway flags the supervisor's drive units carry: without
# them HALT/STOP/KILL, the remote's X/Select and RELEASE never reach the jaws.
# With them the drive REFUSES TO START (fail closed) until ~/.asena/gate_token
# exists — `just groot-up` step 0 creates it.
groot-drive allow="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && \
        {{thor_env}} {{groot_dds_py}} -u drive_server.py --wire legacy --keep-external-sonic \
        --auth-token-file ~/.asena/gate_token --grippers right,left {{allow}}'

# The drive with the upper-body pose HELD across IDLE frames — the exact config
# validated on hardware (backends/g1_real/sonic/profiles/real-upperlock.json).
# Differs from `real` only there; use it if releasing the upper body misbehaves.
# Same gateway flags as groot-drive (the jaws' stop tiers ride the drive).
# Self-contained rather than delegating: groot-drive takes ONE positional.
groot-drive-upperlock allow="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && \
        {{thor_env}} {{groot_dds_py}} -u drive_server.py --wire legacy --keep-external-sonic \
        --auth-token-file ~/.asena/gate_token --grippers right,left \
        --profile real-upperlock {{allow}}'

# Is anything of ours alive on the Thor?
groot-ps:
    ssh {{groot_host}} 'pgrep -af "[o]ak_server.py|[d]rive_server.py|[g]1_deploy" || echo "nothing running"'

# Stop OUR drive units (they bind :5556/:5562) through the supervisor — a bare
# pkill of a supervised unit reads on the STACK panel as an unrequested exit.
# Never touches SONIC — that is human-launched and human-stopped.
groot-drive-stop:
    uv run python scripts/g1/stack_ctl.py stop drive drive_motion

# Theta X streaming needs gstthetauvc, which a stock Thor does not have.
# Its ONE missing dependency is libusb dev headers. ssh -t, so sudo asks for
# its password on the Thor (never on a command line).
groot-theta-apt:
    ssh -t {{groot_host}} 'sudo apt-get install -y libusb-1.0-0-dev 2>&1 | tail -3; \
      echo "--- verify ---"; \
      pkg-config --exists libusb-1.0 && echo "  libusb-1.0 $(pkg-config --modversion libusb-1.0)" \
        || echo "  STILL MISSING"; \
      echo "--- nvjpegenc (the real pipeline uses this, not jpegenc) ---"; \
      gst-inspect-1.0 nvjpegenc >/dev/null 2>&1 && echo "  ok" || echo "  MISSING"'

# Build the Theta X streaming driver on the Thor (once). Needs groot-theta-apt.
# Upstreams: ricohapi/libuvc-theta + nickel110/gstthetauvc.
# Sources land in THETA_SRC ($ASENA_HOME/build/theta-src); artifacts in backends/g1_real/thirdparty.
groot-theta-build *args="":
    ssh {{groot_host}} '{{thor_env}} THETA_SRC={{theta_src}} bash {{groot_root}}/backends/g1_real/install_theta.sh {{args}}'

# The Theta diagnostic: is the theta unit up, are the two install dirs there
# (the plugin in thirdparty/gst-plugins, the libs in thirdparty/theta-install —
# two DIFFERENT directories, install_theta.sh), does the element load, and run
# theta_loop's EXACT gst pipeline by hand to see its stderr (the server
# swallows it: fdsink fd=1 is the frame stream, so errors go nowhere visible).
groot-theta-pipeline:
    -uv run python scripts/g1/stack_ctl.py status theta
    ssh {{groot_host}} 'T={{groot_root}}/backends/g1_real/thirdparty; \
      echo "== install dirs =="; ls -l $T/theta-install/lib $T/gst-plugins 2>&1 | head; \
      export GST_PLUGIN_PATH=$T/gst-plugins; \
      export LD_LIBRARY_PATH=$T/theta-install/lib:$LD_LIBRARY_PATH; \
      echo; echo "== does the element load now? =="; \
      gst-inspect-1.0 thetauvcsrc 2>&1 | head -6; \
      echo; echo "== run the pipeline for 5 s =="; \
      timeout 5 gst-launch-1.0 thetauvcsrc mode=2K ! queue ! h264parse ! \
        nvv4l2decoder ! nvvidconv ! nvjpegenc quality=80 ! fakesink 2>&1 | head -20'

# libusb needs read-WRITE on the Theta's USB node, which is root:plugdev 0664.
# `unitree` is not in plugdev, so gstthetauvc reports "Theta not found" — a
# permissions failure wearing a device-missing message. Adds the user to the
# group that ALREADY owns the node: no new udev rule, no world access, nothing
# Ricoh-specific. Takes effect on the next ssh, since each one is a fresh
# session. ssh -t, so sudo asks on the Thor. Undo: sudo gpasswd -d unitree plugdev
groot-theta-perms:
    ssh -t {{groot_host}} 'sudo usermod -aG plugdev unitree && echo "added"'
    ssh {{groot_host}} 'echo "groups now: $(id -nG)"'

# What does each USB device call ITSELF? lsusb prints its ids database, which
# guesses; sysfs carries the strings the device actually reports.
groot-usb-names:
    ssh {{groot_host}} 'for d in /sys/bus/usb/devices/*/; do \
        v=$(cat $d/idVendor 2>/dev/null); p=$(cat $d/idProduct 2>/dev/null); \
        [ -n "$v" ] || continue; \
        m=$(cat $d/manufacturer 2>/dev/null); n=$(cat $d/product 2>/dev/null); \
        case "$v" in 1d6b|0bda) continue;; esac; \
        printf "  %s:%s  %-26s %s\n" "$v" "$p" "$m" "$n"; done'

# The lidar/slam ZMQ pub (:5561) — the `lidar` topic the deck and recorder read.
groot_lidar_ep := groot_host_ip + ":5561"

# ═══ THE ONE-COMMAND BRING-UP ════════════════════════════════════════════════
# Robot/Thor reboots wipe every tmux session, and each dead lane then gets
# rediscovered one confusing symptom at a time ("map stale", "rerun empty",
# "cycle error: connection refused").
# This is the whole stack, in dependency order, one command.
# The Mid-360 reboot is unconditional: after a power cycle it reliably sits
# in the answers-commands-pushes-nothing error state (~20 s, always safe).
# Drive comes up as drive_motion: motion PERMITTED once ARMED on the deck —
# arming is the operator's act, at the robot. The platform itself starts NO
# operator; the coding agent's device unit is started by ONE door,
# `just groot-mode`, which this recipe runs last. Ends in coding_agent by
# default; `just groot-up none` leaves `platform`.
# `none` and `mode=none` spell the same: just passes `mode=none` as the
# positional, so each line that reads it strips the prefix first (the recipe
# has no shebang, so no shell variable survives from line to line).
# THE bring-up, one command: the platform in dependency order, then the operator (coding_agent; `none` leaves platform).
groot-up mode="coding_agent":
    @echo "[up] 0   gate token (escalation verbs need it; printed ONCE for the deck)"
    @ssh {{groot_host}} 'umask 077; mkdir -p ~/.asena; [ -s ~/.asena/gate_token ] || openssl rand -hex 16 > ~/.asena/gate_token; echo "[up]     gate token: $(cat ~/.asena/gate_token)"'
    @echo "[up] 1   Mid-360 reboot (clears the post-power-up error state)"
    ssh {{groot_host}} 'cd {{groot_root}}/backends/g1_real && venv/bin/python livox/mid360.py reboot 2>&1 | tail -1'
    @echo "[up] 2   stack supervisor (THE launch authority — units live in its dict)"
    just groot-svc-stack
    @echo "[up] 3   SLAM lane (via supervisor; excludes handle the lidar-unit swap)"
    uv run python scripts/g1/stack_ctl.py start slamlane
    @sleep 8
    @echo "[up] 3b  verify the lidar wire (started != streaming)"
    just _groot-up-wire-verify
    @echo "[up] 3c  verify the SLAM pose (registered scans -> pose; the bridge relaunches a silent arise_slam)"
    @uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} --topic slam_pose --seconds 30 --min-frames 5 || \
      echo "[up] *** SLAM POSE SILENT after 30 s — lidar flows but arise_slam is not registering; the bridge relaunches it within ~1 min (watch the SLAM LED on the deck; RESET MAP also restarts the lane)"
    @echo "[up] 4   facade · drive_motion (motion PERMITTED once ARMED on the deck) · camera (by lsusb) · stt"
    @# WHICHEVER 360 CAMERA IS ON THE MAST — X5 BY DEFAULT (the X5 is the
    @# standing camera). theta and insta are
    @# mutually exclusive (both publish rgb360 on :5571). The X5 enumerates
    @# as 2e1a:0005 only in webcam mode, so a freshly-booted X5 can be
    @# INVISIBLE mid-switch — which is exactly why the default must be
    @# insta: pick theta only when a Theta positively enumerates (05ca:,
    @# live or still mode). Both units self-heal by polling USB every 10 s,
    @# so a wrong pick costs one stop/start, not a broken stack.
    @# RESTART, not start: `start` ADOPTS an already-running unit, so after a
    @# sync the old binary keeps serving while every surface looks healthy —
    @# the deck attaches tokens an old facade ignores, and the safety argv
    @# (token, ext-deadman) is silently absent. Units that carry CODE get
    @# restarted; the camera lane is only started.
    @cam=$(ssh {{groot_host}} 'lsusb | grep -q 05ca: && echo theta || echo insta');      echo "[up]     camera unit: $cam";      uv run python scripts/g1/stack_ctl.py restart facade drive_motion;      uv run python scripts/g1/stack_ctl.py start $cam
    @# speech-to-text, the listen tool's backend: BEST EFFORT — a failed start
    @# leaves listen off and the bring-up going
    @-uv run python scripts/g1/stack_ctl.py start stt
    @# VERIFY FRAMES, don't just report the unit as started. The X5
    @# enumerates only in webcam mode, so the lsusb pick can be right at
    @# boot and wrong a minute later — then a camera unit polls for a
    @# device that is not there while groot-up says "ok". A started camera
    @# that publishes nothing is a dead stack with a green light.
    @uv run python scripts/g1/camera_check.py || true
    @echo "[up] 4b  grippers (READ-ONLY: CAN links + motor registers; never moves them)"
    @-just groot-grippers
    @# deck is RESTARTED too: it carries code (the LINK_MARK relays and the
    @# 2 s link beat that feed the ext-deadman). An adopted pre-sync deck
    @# marks nothing, so every campaign would self-halt at 5 s.
    @m="{{mode}}"; m="${m#mode=}"; echo "[up] 5   deck (ON the robot). The operator comes next (mode=$m; mode=none leaves platform)"
    uv run python scripts/g1/stack_ctl.py restart deck
    @echo "[up] 6   mode (the one door: groot-mode)"
    @uv run python scripts/g1/mode_check.py --host {{groot_host_ip}} | python3 -c "import json,sys; d=json.load(sys.stdin); print('[up]     mode:', d['mode'], ('— ' + d['why']) if d['why'] else '')"
    @m="{{mode}}"; m="${m#mode=}"; if [ "$m" != "none" ]; then just groot-mode "$m"; fi
    @echo "[up] 7   network (wifi · which deck URL works from this Mac · provider rtt)"
    @-uv run python scripts/g1/net_status.py --host {{groot_host}} --ip {{groot_host_ip}}
    @echo "[up] done — open http://{{groot_host_ip}}:8092 (wire; or: just groot-deck-open) · 3D: just groot-rerun"

# Open the deck once it answers: polls http://<host>:<port>/ (the deck unit
# takes a moment after groot-up restarts it; a tab opened too early never loads
# and reads as a broken stack). Default host = the wire IP.
groot-deck-open host=groot_host_ip port="8092":
    @url=http://{{host}}:{{port}}; \
     for i in $(seq 1 40); do \
       code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 $url/ || true); \
       [ "$code" = "200" ] && { echo "[deck] $url is live"; open $url 2>/dev/null || \
         xdg-open $url 2>/dev/null || echo "[deck] open $url"; exit 0; }; \
       echo "[deck] waiting for $url (got $code) ... $i/40"; sleep 3; \
     done; \
     echo "[deck] never came up. Is the deck unit up? (uv run python scripts/g1/stack_ctl.py status deck)"; exit 1

# Lidar wire verification with ONE retry. Observed flake: after
# a Mid-360 reboot the sensor reaches 'sampling' but pushes nothing until a
# host-config write lands, and the driver's receive path can wedge from the
# starvation — a re-claim plus lane relaunch clears both.
_groot-up-wire-verify:
    @uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} || ( \
      echo "[up] lidar wire silent — full reclaim: stop lane, reboot, CLAIM, relaunch"; \
      uv run python scripts/g1/stack_ctl.py stop slamlane; \
      ssh {{groot_host}} 'cd {{groot_root}}/backends/g1_real && \
        venv/bin/python livox/mid360.py reboot 2>&1 | tail -1 && sleep 14 && \
        venv/bin/python livox/mid360.py claim 2>&1 | tail -1'; \
      uv run python scripts/g1/stack_ctl.py start slamlane; sleep 15; \
      uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} )

# Back to the normal topology: SLAM lane down, stream_server re-claims.
# RESTART SLAM AND MEAN IT — see scripts/g1/slam_reset.py for why a plain
# `restart slamlane` is not enough (the lane comes back empty; everything
# built on top of it survives as ghosts in the old frame).
groot-slam-reset:
    @echo "[slam-reset] clearing consumers (terrain map, trajectory)"
    -ssh {{groot_host}} '{{asena_py}} {{groot_root}}/scripts/g1/slam_reset.py'
    @echo "[slam-reset] restarting the SLAM lane"
    uv run python scripts/g1/stack_ctl.py restart slamlane
    @echo "[slam-reset] done — the map is empty; drive a little to refill it"

# Live SLAM pose vs drive odom, side by side — the bag-free acceptance test:
# walk a taped closed loop, read both gaps at the end.
groot-slam-pose:
    uv run python scripts/g1/slam_pose_watch.py

# The stack supervisor, DETACHED in tmux so it outlives the ssh session. Without
# it the deck's STACK panel (launch / relaunch / logs per component) never
# appears — the card shows only when :5564 answers, so a supervisor launched by
# a foreground `ssh -t` quietly "vanishes" from the deck whenever nobody has
# that ssh session open. Every other service is a supervisor UNIT (stack_ctl /
# the STACK panel); tmux holds only this, SONIC (yours) and the long installs.
# stdout: /tmp/stacksup.log (just groot-svc-log). Kills any orphan
# first: the supervisor outlives its ssh session and a stale one keeps :5564
# bound. Units it started keep running — killing the control plane is not a
# stack teardown.
groot-svc-stack:
    -ssh {{groot_host}} 'pkill -f "[s]tack_supervisor.py"'
    ssh {{groot_host}} 'tmux kill-session -t stacksup 2>/dev/null; sleep 1; \
      tmux new-session -d -s stacksup "{{thor_env}} {{groot_dds_py}} -u \
        {{groot_root}}/backends/g1_real/stack_supervisor.py --port 5564 \
        2>&1 | tee /tmp/stacksup.log"'
    @sleep 2; just groot-svc-list

# tmux sessions on the Thor: stacksup · sonic (yours) · twin-install · headcalib.
# Units' logs are /tmp/asena-stack/<unit>.log (`stack_ctl.py tail <unit>`).
groot-svc-list:
    @ssh {{groot_host}} 'tmux ls 2>/dev/null || echo "  (no tmux sessions)"'

groot-svc-log name="stacksup" n="40":
    @ssh {{groot_host}} 'tail -{{n}} /tmp/{{name}}.log 2>/dev/null || echo "no /tmp/{{name}}.log"'

groot-svc-attach name="stacksup":
    ssh -t {{groot_host}} 'tmux attach -t {{name}}'

groot-svc-kill name="stacksup":
    @ssh {{groot_host}} 'tmux kill-session -t {{name}} 2>/dev/null && echo "killed {{name}}" || echo "{{name}} not running"'

# Kill ALL robot tmux sessions except the known ones (sonic/stacksup/
# twin-install/headcalib). sonic is ALWAYS kept — it is human-launched by design
# and its keyboard e-stop must stay under a hand. Use this to clean up
# orphaned sessions left by failed restarts.
groot-svc-clean:
    @ssh {{groot_host}} 'tmux list-sessions -F "#{session_name}" 2>/dev/null \
      | grep -v -E "^(sonic|stacksup|twin-install|headcalib)$" \
      | while read s; do tmux kill-session -t "$s" 2>/dev/null && echo "killed $s"; done; \
      echo "[clean] done"; tmux list-sessions 2>/dev/null || echo "  (no sessions)"'

# Flight recorder from the LAPTOP: every wire of a live session into
# ONE MCAP — lidar, camera, lowstate IMU, facade plans, the facade's proposals,
# operator events, drive pose. Pure subscriber: claims nothing, runs during a
# normal session. The deck's REC button runs the same recorder ON the Thor
# (bags land in {{groot_root}}/bags; `just groot-bags-pull`). Open the result in
# Foxglove Studio, or asena.nav.offline.flightbag.
# Needs: uv sync --extra bags. Examples:
#   just g1-flight-record                       until Ctrl-C
#   just g1-flight-record "--seconds 300 --out bags/loop1"
g1-flight-record *args="":
    uv run python scripts/g1/flight_recorder.py --host {{groot_host_ip}} {{args}}

# ---------------------------------------------------------------------------
# Generic ssh passthrough to the Thor.
#
# The dedicated recipes above each encode one vetted command. This one does
# not, so it carries the guard that the specific recipes get for free: it
# REFUSES anything that could start a motion-capable process.
#
# That is not decoration: SONIC is human-launched so its keyboard
# 'O' e-stop stays under a hand, and there must be exactly one writer on
# rt/lowcmd. A generic remote-exec that could launch it would quietly undo
# both. Motion still goes through the drive_motion unit + ARM on the deck, or a
# human terminal.
#
#   just thor hostname                     # read-only, the normal case
#   just thor 'ls -d /opt/ros/*; nproc'    # quote if it has shell metachars
#   just thor-sh scripts/foo.sh            # run a LOCAL script on the robot
# ---------------------------------------------------------------------------

# Values only a person can supply, with no default (each recipe that needs one says so):
#   ASENA_WIFI_PROFILE                the Thor's NetworkManager wifi connection name
#   ASENA_GRIPPER_SERIAL_RIGHT/_LEFT  the USB serials of the two CANable gripper dongles
#   ASENA_SONIC_SRC                   the Thor directory that holds the SONIC ONNX pair
wifi_profile := env_var_or_default("ASENA_WIFI_PROFILE", "")
gripper_serial_right := env_var_or_default("ASENA_GRIPPER_SERIAL_RIGHT", "")
gripper_serial_left := env_var_or_default("ASENA_GRIPPER_SERIAL_LEFT", "")
sonic_src := env_var_or_default("ASENA_SONIC_SRC", "")

# Commands that can put the robot in motion, or contend for rt/lowcmd.
thor_denylist := "deploy\\.sh|g1_deploy|--allow-motion|sonic_load|damp_now|LocoClient|rt/lowcmd|lowcmd"

# Run a command on the Thor over ssh (motion-capable commands refused).
thor +cmd:
    #!/usr/bin/env bash
    set -euo pipefail
    cmd={{quote(cmd)}}
    if grep -Eqi '{{thor_denylist}}' <<<"$cmd"; then
        echo "[thor] REFUSED: '$cmd'" >&2
        echo "[thor] matches the motion denylist. SONIC and rt/lowcmd writers" >&2
        echo "[thor] are human-launched by design — use" >&2
        echo "[thor] the drive_motion unit + ARM on the deck, or a terminal on the robot." >&2
        exit 1
    fi
    # the tree and interpreter paths, exported (a non-interactive ssh shell has none); never the
    # SONIC deploy path, which would let a command dodge the literal names the denylist matches
    ssh {{groot_host}} "export {{thor_env}}; $cmd"

# Run a LOCAL script on the Thor via stdin — no quoting games, nothing left
# behind in /tmp. Same denylist, applied to the script's contents.
thor-sh script *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    if grep -Eqi '{{thor_denylist}}' {{quote(script)}}; then
        echo "[thor-sh] REFUSED: {{script}} matches the motion denylist" >&2
        grep -Eni '{{thor_denylist}}' {{quote(script)}} >&2
        exit 1
    fi
    ssh {{groot_host}} 'bash -s' -- {{args}} < {{quote(script)}}

# One-shot situation report: who am I, what ROS, how much disk/cores, is the
# lidar link up, what is already running. Read-only.
thor-status:
    #!/usr/bin/env bash
    set -euo pipefail
    ssh {{groot_host}} '
        echo "host:    $(hostname)  $(uname -m)  $(uname -r)"
        echo "ros:     $(ls -d /opt/ros/* 2>/dev/null | tr "\n" " " || echo none)"
        echo "cores:   $(nproc)"
        echo "disk:    $(df -h "$HOME" | awk "NR==2{print \$4\" free of \"\$2}")"
        echo "slam ws: $(test -f "{{sysnav_root}}/install/setup.bash" \
                        && echo built || echo "not built")"
        echo "lidar:   $(ping -c1 -W1 192.168.123.120 >/dev/null 2>&1 \
                        && echo "192.168.123.120 up" || echo "no reply")"
        # -a -f matches our own bash -c, so drop the pid of this shell and its
        # parent; without that every report lists itself twice as "running".
        echo "running: $(pgrep -a -f "sonic|drive_server|stream_server|ros2|mid360" \
                        | grep -v "^$$ \|^$PPID \|echo \"host:" \
                        | cut -c1-70 | tr "\n" "|")"
    '

# Soak the facade: concurrent probes while the live-plan loop runs, then check
# every port still answers. This is the gate for the ZMQ thread-safety crash
# (one socket touched by two threads aborts the process, and the poller dies
# silently). Run it after any change to facade threading or sockets.
groot-soak secs="25" threads="4":
    uv run python {{justfile_directory()}}/scripts/g1/facade_soak.py {{secs}} {{threads}}

# Rerun 3D deck: accumulated SLAM cloud + robot trail + the four
# cardinal camera crops, in one scrubbable 3D scene. Companion to the deck (2D
# console), not a replacement.
# Needs: uv sync --extra viz; slamlane (+ theta for the crops).
groot-rerun *args="":
    uv run python scripts/g1/rerun_deck.py --host {{groot_host_ip}} {{args}}

# ---------------------------------------------------------------------------
# THE PHYSICS TWIN ON THE THOR. Sim side only: the public
# GR00T-WholeBodyControl at the pinned commit (PIN_SHA in scripts/g1/twin_install.sh)
# + its MuJoCo .venv_sim, INSIDE the mirror at the canonical path (groot-sync
# never deletes). The controller is
# the robot's own SONIC, launched by a human in sim mode — never by these.
# Motion-free by construction (tests/test_twin_install.py pins it).
# ---------------------------------------------------------------------------

# Start the install detached in a tmux session on the Thor (a dropped ssh
# cannot kill a long LFS pull); only the worker file travels, not the tree.
groot-twin-install stages="clone simvenv verify":
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/scripts/g1'
    rsync -a -e '{{sshq}}' scripts/g1/twin_install.sh {{groot_host}}:{{groot_root}}/scripts/g1/
    if {{sshq}} {{groot_host}} 'tmux has-session -t twin-install 2>/dev/null'; then
        echo "[twin] an install is already running — just groot-twin-install-log"; exit 0
    fi
    {{sshq}} {{groot_host}} 'tmux new -d -s twin-install "ASENA_ROOT={{groot_root}} bash {{groot_root}}/scripts/g1/twin_install.sh {{stages}}; sleep 30"'
    echo "[twin] started on {{groot_host}} (tmux session twin-install, log /tmp/twin-install.log)"
    echo "[twin] follow: just groot-twin-install-log"

# Tail the install log and say whether the session is still running.
groot-twin-install-log n="40":
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'tail -n {{n}} /tmp/twin-install.log 2>/dev/null || echo "[twin] no log yet"'
    if {{sshq}} {{groot_host}} 'tmux has-session -t twin-install 2>/dev/null'; then
        echo "[twin] still running"; else echo "[twin] session finished"; fi

groot_twin_root := groot_root + "/backends/gear_sonic/GR00T-WholeBodyControl"

# What is installed and what runs: checkout pin, sim venv, the twin units,
# the sim loop's state and the carton's pose (when up). Read-only.
groot-twin-status:
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'd={{groot_twin_root}}; \
      if [ -d "$d/.git" ]; then echo "checkout: $(git -C "$d" rev-parse --short HEAD) ($(du -sh "$d" | cut -f1))"; else echo "checkout: none"; fi; \
      if [ -x "$d/.venv_sim/bin/python" ]; then echo -n "venv_sim: mujoco "; "$d/.venv_sim/bin/python" -c "import mujoco,gear_sonic,unitree_sdk2py;print(mujoco.__version__)"; else echo "venv_sim: none"; fi; \
      [ -f "$d/gear_sonic/data/robot_model/model_data/g1/asena_twin_box.xml" ] && echo "scene: asena_twin_box.xml" || echo "scene: none (just groot-twin-scene)"'
    uv run python - <<'PY'
    import json, zmq
    s = zmq.Context.instance().socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 8000); s.setsockopt(zmq.LINGER, 0)
    s.connect("tcp://{{groot_host_ip}}:5564"); s.send_json({"action": "status"})
    try:
        r = s.recv_json()
    except zmq.Again:
        print("units: supervisor not answering (:5564)"); raise SystemExit(0)
    units = r.get("units", r)
    for u in ("sim_loop", "drive_twin", "drive", "drive_motion", "deck"):
        st = units.get(u, {}) if isinstance(units, dict) else {}
        print(f"unit {u:12s} running={st.get('running')}")
    PY
    just groot-twin-ctl state 2>/dev/null || echo "sim_loop: not answering (down?)"
    uv run python scripts/g1/drive_ctl.py status --drive tcp://{{groot_host_ip}}:5662 2>/dev/null | head -4 \
        || echo "drive_twin: not answering (:5662)"

# The twin's world file: the bag's table + a FREE carton, written into
# upstream's model dir on the Thor (a generated artifact inside the gitignored
# clone) and compiled there in .venv_sim as the check. Args pass through to
# scripts/g1/twin_box_scene.py (--mass, --carton-center, ...).
groot-twin-scene *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_box_scene.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_twin_root}}/.venv_sim/bin/python {{groot_root}}/scripts/g1/twin_box_scene.py --gear-root {{groot_twin_root}} --check {{args}}'

# Talk to the twin's sim loop: state | bodies | body carton | reset carton
# [--pos X Y Z] | drop. Sim-only (the band and the scene's free bodies).
groot-twin-ctl *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py {{args}}'

# Twin UP — BESIDE the real world. Starts the sim world and the
# twin drive on their own ports (REP :5662, planner :5656, SONIC state :5657,
# body :5673); the real drive, deck and stack stay as they are. Makes the world
# file if missing. Then prints the HUMAN steps: sim SONIC on the twin's ports,
# arm+start the twin drive, drop the band. The supervisor must know the twin
# units: `just groot-sync && just groot-svc-stack` after a change.
groot-twin-up:
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'test -f {{groot_twin_root}}/gear_sonic/data/robot_model/model_data/g1/asena_twin_box.xml' \
        || just groot-twin-scene
    echo "[twin] sim_loop + drive_twin (the real drive is untouched)…"
    uv run python scripts/g1/stack_ctl.py start sim_loop drive_twin
    echo "[twin] up. Three HUMAN steps, in this order:"
    echo "  1. SONIC in SIM mode on the TWIN's ports, in a tmux pane of your own — the robot-day"
    echo "     launch with 'sim' in place of 'real' (= loopback + --disable-crc-check) PLUS:"
    echo "        --zmq-port 5656 --zmq-out-port 5657"
    echo "     (without those two flags it would subscribe to the REAL drive's port 5556)"
    echo "  2. just groot-twin-arm        # arm + start the twin drive (your act, token on the Thor)"
    echo "  3. just groot-twin-ctl drop   # the band: the simulated robot lands and stands"
    echo "  then: just groot-twin-status · just groot-twin-ctl scene"
    echo "  down: just groot-twin-down"

# Arm and start the TWIN drive (:5662). A person's act, like the deck's ARM →
# START for the real one: runs where the gate token lives (the Thor). The twin
# drive refuses both while a real-interface SONIC sits on its planner port.
groot-twin-arm *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/drive_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/drive_ctl.py arm --drive tcp://127.0.0.1:5662 \
        && {{groot_dds_py}} {{groot_root}}/scripts/g1/drive_ctl.py start --drive tcp://127.0.0.1:5662 {{args}}'

# Twin DOWN: the sim world and the twin drive off. The real world is untouched.
groot-twin-down:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run python scripts/g1/stack_ctl.py stop drive_twin sim_loop || true
    echo "[twin] down — the real drive, deck and stack were never touched"

# Place objects in the twin from a JSON file on the Mac (a list of
# {name, center, size, yaw_deg?, fixed?, mass_kg?, friction?, frame?}); the
# file travels to the Thor and twin_ctl reads it there — JSON on a just
# command line does not survive the ssh quoting. --add keeps what is placed.
groot-twin-set file *flags="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' {{file}} {{groot_host}}:/tmp/twin_objects.json
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py set @/tmp/twin_objects.json {{flags}}'

# Prove the twin's DDS never mixes with the robot's: subscribers
# only, three seconds per interface. The sim-only topic must be silent on the
# wire, the robot-only topic silent on loopback. Read-only, no motion.
groot-twin-isolation seconds="3":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_isolation_probe.py {{groot_host}}:{{groot_root}}/scripts/g1/
    for i in lo wire; do
        {{sshq}} {{groot_host}} 'cd {{groot_root}} && LD_LIBRARY_PATH=/usr/local/lib {{groot_dds_py}} scripts/g1/twin_isolation_probe.py --iface '"$i"' --seconds {{seconds}}' || true
    done

# One rendered frame of the twin, pulled to the Mac: data/twin_<view>.png
# (view: third | front | side | top | head). The sim loop renders offscreen (EGL).
groot-twin-view view="third":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py render --view {{view}} --out /tmp/twin_view.png' | tail -c 300; echo
    mkdir -p data
    rsync -a -e '{{sshq}}' {{groot_host}}:/tmp/twin_view.png data/twin_{{view}}.png
    echo "[twin] data/twin_{{view}}.png"

# ---------------------------------------------------------------------------
# GRASP PERCEPTION ON THE THOR (the runbook is docs/GRASP_PERCEPTION.md)
# SAM: a point or a box on the head camera's frame -> the object's mask and its
# torso_link points. GraspGenX: those points -> 6-DOF grasps for the YAM
# gripper. Software only: none of these three commands the robot.
# ---------------------------------------------------------------------------

# The weights and the GraspGenX clone, Mac -> Thor: about 2.8 GB the first time,
# seconds after that. They live under ~/.asena/ on both machines, outside the
# repo, so the copying is in scripts/g1/grasp_sync.sh and not on a line here:
# the sync guard in tests/test_refs.py lets a recipe push only named subtrees of
# the repo. It ends by comparing sha256 on both machines. The repo's own grasp
# code (backends/g1_real/grasp/, asena/) travels with `just groot-sync-all`.
# The grasp lane's weights + the GraspGenX clone, Mac -> Thor (~2.8 GB once)
groot-grasp-sync:
    ASENA_THOR_HOST={{groot_host}} bash scripts/g1/grasp_sync.sh

# Install on the Thor (scripts/g1/install_grasp_thor.sh; idempotent, no sudo,
# never writes into the runtime venv): the SAM weights checked and SAM smoke-tested
# in the runtime venv (ASENA_PY); a venv of its own for GraspGenX (.venv_graspgenx, on
# the runtime venv's torch: GraspGenX's torch<2.7 pin is NOT honoured, and the
# script says so), the checkpoints, the YAM gripper description, and a GPU smoke
# test that prints the inference time. Stages: sam sam3 ggx smoke (default: all).
# A stage that fails names its step and what the lane falls back on. The log
# stays on the Thor in /tmp/grasp-install.log.
# Install SAM + GraspGenX on the Thor; stages: sam sam3 ggx smoke (default all)
groot-grasp-install *stages="":
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/scripts/g1'
    rsync -a -e '{{sshq}}' scripts/g1/install_grasp_thor.sh {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} 'test -f {{groot_root}}/backends/g1_real/grasp/selftest.py && test -f {{groot_root}}/asena/sensors/oak_geometry.py' \
        || { echo "[grasp] the mirror lacks backends/g1_real/grasp/ or asena/sensors/: just groot-sync-all first" >&2; exit 1; }
    {{sshq}} -t {{groot_host}} 'bash -o pipefail -c "{{thor_env}} bash {{groot_root}}/scripts/g1/install_grasp_thor.sh {{stages}} 2>&1 | tee /tmp/grasp-install.log"'

# Which of SAM 2.1 / SAM 3 / GraspGenX are usable on the Thor, found by running
# them: SAM's selftest and GraspGenX's box smoke test, about a minute.
# `just groot-grasp-check --quick` looks at files and imports only (seconds).
# It installs nothing.
# Which of SAM 2.1 / SAM 3 / GraspGenX are usable on the Thor (READ-ONLY; --quick)
groot-grasp-check *args="":
    {{sshq}} {{groot_host}} 'f={{groot_root}}/scripts/g1/install_grasp_thor.sh; test -f "$f" || { echo "[grasp] $f is not on the Thor: just groot-grasp-install first" >&2; exit 1; }; {{thor_env}} bash "$f" check {{args}}'
