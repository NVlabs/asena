# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

groot_host := env_var_or_default("ASENA_THOR_HOST", "thor")
groot_host_ip := env_var_or_default("ASENA_THOR_IP", "192.168.123.166")
sshq := "ssh -o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=2"
asena_home := env_var_or_default("ASENA_HOME", "/home/unitree/asena")
groot_root := env_var_or_default("ASENA_ROOT", asena_home + "/asena")
groot_py := groot_root + "/backends/g1_real/venv/bin/python"
asena_py := env_var_or_default("ASENA_PY", asena_home + "/.venv/bin/python")
sonic_deploy := env_var_or_default("ASENA_SONIC_DEPLOY", asena_home + "/g1_deploy")
sonic_policy := "sonic_release_3pt_heading_thor-20260416_052919"
sysnav_root := env_var_or_default("SYSNAV_ROOT", asena_home + "/SysNav")
theta_src := env_var_or_default("THETA_SRC", asena_home + "/build/theta-src")
thor_env := "ASENA_HOME=" + asena_home + " ASENA_ROOT=" + groot_root + " ASENA_PY=" + asena_py + " ASENA_DDS_PY=" + groot_dds_py + " SYSNAV_ROOT=" + sysnav_root

# Push backends/g1_real/ to the Thor (safe to re-run; no --delete)
groot-sync wheels="":
    ASENA_THOR_HOST={{groot_host}} ASENA_ROOT={{groot_root}} bash scripts/g1_real_sync.sh {{wheels}}

# Create the Thor-side venv and install the camera-server deps.
groot-env:
    ssh {{groot_host}} 'test -x {{groot_py}} || python3 -m venv {{groot_root}}/backends/g1_real/venv'
    ssh {{groot_host}} '{{groot_py}} -m pip install -q --upgrade pip'
    ssh {{groot_host}} '{{groot_py}} -m pip install -q depthai pyzmq msgpack numpy pillow'
    ssh {{groot_host}} '{{groot_py}} -c "import depthai,zmq,msgpack,numpy,PIL;print(\"deps ok\", depthai.__version__)"'

# One-time: let non-root users open the OAK over USB
groot-udev:
    ssh -t {{groot_host}} 'echo "SUBSYSTEM==\"usb\", ATTRS{idVendor}==\"03e7\", MODE=\"0666\"" | sudo tee /etc/udev/rules.d/80-movidius.rules && sudo udevadm control --reload-rules && sudo udevadm trigger'

# Install the gripper CAN driver and udev rules on the Thor (one time, sudo)
groot-grippers-install *args="":
    ssh -t {{groot_host}} 'sudo REPO="{{groot_root}}" ASENA_GRIPPER_SERIAL_RIGHT="{{gripper_serial_right}}" ASENA_GRIPPER_SERIAL_LEFT="{{gripper_serial_left}}" bash "{{groot_root}}/backends/g1_real/grippers/install_grippers.sh" {{args}}'

# Read-only gripper status: CAN link health and motor registers
groot-grippers *args="":
    {{sshq}} {{groot_host}} 'ASENA_GRIPPER_SERIAL_RIGHT="{{gripper_serial_right}}" ASENA_GRIPPER_SERIAL_LEFT="{{gripper_serial_left}}" python3 "{{groot_root}}/backends/g1_real/grippers/probe.py" {{args}}'

# Moves one gripper: a gentle open-and-return (default -0.5 rad, about 9 mm)
groot-gripper-test side="right" *args="":
    {{sshq}} -t {{groot_host}} 'python3 "{{groot_root}}/backends/g1_real/grippers/gentle_move.py" {{side}} {{args}}'

# Head-OAK -> torso calibration, eye-to-hand with a ChArUco board clamped to one gripper.
groot-headcalib-snap n="3":
    {{sshq}} -t {{groot_host}} '"{{groot_py}}" "{{groot_root}}/backends/g1_real/head_calib/capture.py" --snap {{n}}'

groot-headcalib-capture side="left" *args="":
    {{sshq}} -t {{groot_host}} '"{{groot_py}}" "{{groot_root}}/backends/g1_real/head_calib/capture.py" --side {{side}} {{args}}'

# The same capture with a web UI: a live view of the head camera, STILL/MOVING from the body wire.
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

# Install solved head-camera calibration sessions on the Thor (untrustworthy ones are refused)
groot-headcalib-install +sessions:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT
    paths=(); flags=()
    for s in {{sessions}}; do
      case "$s" in --*) flags+=("$s") ;; *) paths+=("data/head_calib/$s") ;; esac
    done
    .venv/bin/python backends/g1_real/head_calib/install.py ${paths[@]+"${paths[@]}"} ${flags[@]+"${flags[@]}"} --out "$tmp"
    test -s "$tmp" || { echo "install.py wrote no file: nothing shipped" >&2; exit 1; }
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

# Revoke the installed head-OAK calibration.
groot-headcalib-revoke:
    {{sshq}} {{groot_host}} 'set -eu; umask 077; f=~/.asena/head_oak_calib.json; \
      if [ -e "$f" ]; then mkdir -p ~/.asena/head_calib_history; \
        d=~/.asena/head_calib_history/$(date +%Y%m%d-%H%M%S)_revoked.json; \
        mv "$f" "$d"; echo "revoked: moved to $d"; \
      else echo "no head-OAK calibration installed: nothing to revoke"; fi'

# Moves the left gripper: groot-gripper-test left
groot-gripper-left *args="":
    just groot-gripper-test left {{args}}

# Start the gripper service of one side (mode: telemetry or motion)
groot-gripper-service mode="telemetry" side="right":
    uv run python scripts/g1/stack_ctl.py start \
        {{ if side == "left" { "grippers_left" } else { "grippers" } }}{{ if trim_start_matches(mode, "mode=") == "motion" { "_motion" } else { "" } }}

groot-gripper-service-stop:
    -uv run python scripts/g1/stack_ctl.py stop grippers_motion
    -uv run python scripts/g1/stack_ctl.py stop grippers
    -uv run python scripts/g1/stack_ctl.py stop grippers_left_motion
    -uv run python scripts/g1/stack_ctl.py stop grippers_left

# Talk to a gripper service by hand (`watch` follows its telemetry)
groot-gripper verb="state" side="right" *args="":
    {{sshq}} -t {{groot_host}} '{{groot_dds_py}} "{{groot_root}}/backends/g1_real/grippers/gripper_ctl.py" {{side}} {{verb}} {{args}}'

# Moves the right gripper: groot-gripper-test right
groot-gripper-right *args="":
    just groot-gripper-test right {{args}}

# Which libddsc does the binary resolve UNDER THE SOURCED ENV?
groot-dds-resolve:
    ssh {{groot_host}} 'cd {{sonic_deploy}} && bash -c " \
      source scripts/setup_env.sh >/dev/null 2>&1; \
      echo \"  == as the launcher will see it ==\"; \
      ldd target/release/g1_deploy_onnx_ref | grep -E \"ddsc|ddscxx\""'

# Patch setup_env.sh so ROS's CycloneDDS stops shadowing unitree's.
groot-fix-rosdds:
    ssh {{groot_host}} 'bash {{groot_root}}/backends/g1_real/sonic/fix_ros_dds.sh \
        {{sonic_deploy}}/scripts/setup_env.sh; \
      echo "== ROS entries left on LD_LIBRARY_PATH after sourcing =="; \
      cd {{sonic_deploy}} && bash -c "source scripts/setup_env.sh >/dev/null 2>&1; \
        echo \$LD_LIBRARY_PATH | tr : \"\n\" | grep -n ros || echo \"  (none)\""'

# Build SONIC natively into build-native/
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

# The head OAK's sensors, modes and lens coefficients
groot-oak-caps:
    just groot-oak-stop
    ssh {{groot_host}} 'sleep 2; {{groot_py}} {{groot_root}}/backends/g1_real/stream/oak_caps.py'

# USB-level OAK diagnosis: does the kernel see it?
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

# Read-only readiness check before a session
groot-preflight host=groot_host:
    {{thor_env}} ASENA_SONIC_DEPLOY={{sonic_deploy}} ASENA_THOR_IP={{groot_host_ip}} bash scripts/groot_preflight.sh {{host}}

# Is the Mid-360 (192.168.123.120) reachable, and who on the Thor holds the Livox host ports?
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

# What did I just plug in?
groot-whatsplugged:
    ssh {{groot_host}} 'echo "== USB devices =="; lsusb 2>/dev/null || echo "  (no lsusb)"; \
      echo; echo "== last 25 kernel messages (newest last) =="; \
      dmesg 2>/dev/null | tail -25 || sudo -n dmesg 2>/dev/null | tail -25 \
        || echo "  (dmesg needs privileges — try: sudo dmesg | tail -25)"; \
      echo; echo "== network interfaces =="; ip -brief link show; \
      echo; echo "== block devices (is it just storage?) =="; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT 2>/dev/null | head -12; \
      echo; echo "== video / serial nodes =="; ls -l /dev/video* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || echo "  none"'

# Ask the lidar where it currently streams.
groot-lidar-query:
    ssh {{groot_host}} '{{groot_root}}/backends/g1_real/venv/bin/python \
      {{groot_root}}/backends/g1_real/livox/mid360.py query'

# Fully passive: decode the Mid-360's 1 Hz broadcast beacon, if it emits one.
groot-lidar-beacon seconds="6":
    ssh {{groot_host}} '{{groot_root}}/backends/g1_real/venv/bin/python \
      {{groot_root}}/backends/g1_real/livox/mid360.py beacon --seconds {{seconds}}'

# Which interpreter on the Thor can actually import cyclonedds / the unitree SDK?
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
groot-oak-recover:
    ssh -t {{groot_host}} 'sudo bash {{groot_root}}/backends/g1_real/stream/oak_recover.sh \
        || bash {{groot_root}}/backends/g1_real/stream/oak_recover.sh'

# Start the head OAK on demand (groot-up never starts it)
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

# Stop the head OAK, whichever server holds it.
groot-oak-stop:
    -if uv run python scripts/g1/stack_ctl.py --timeout 5 ping > /dev/null; then \
        uv run python scripts/g1/stack_ctl.py stop oak_stereo oak --timeout 12; \
    else echo "[oak] no stack supervisor on :5564: only the pkill fallback below"; fi
    ssh {{groot_host}} 'pkill -f "[o]ak_server.py" && echo "stopped a hand-launched server" || echo "no hand-launched server running"'

# What can the Thor reach?
groot-net:
    ssh {{groot_host}} 'for h in huggingface.co github.com pypi.org api.anthropic.com chatgpt.com; do \
        printf "%-30s " "$h"; \
        getent hosts $h >/dev/null 2>&1 && printf "dns:ok " || printf "dns:FAIL "; \
        curl -s -o /dev/null -m 8 -w "http:%{http_code}\n" https://$h 2>/dev/null || echo "http:FAIL"; \
      done; echo; echo "== default route =="; ip route show default'

# Copy the SONIC ONNX pair (model_step_100000_{encoder,decoder}.onnx) into the deploy tree's policy/.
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

# Print the SONIC launch line (it never runs it)
groot-sonic-cmd:
    @echo 'cd {{sonic_deploy}}'
    @echo 'bash deploy.sh real \'
    @echo '  --cp policy/{{sonic_policy}}/exported/model_step_100000 \'
    @echo '  --obs-config policy/token/three_mode/observation_config_heading.yaml \'
    @echo '  --input-type zmq_manager --zmq-host localhost --zmq-port 5556'
    @echo ''
    @echo '# robot SUPPORTED for startup; wait for "Init Done" (~40 s); keep this pane'
    @echo '# focused — O is the keyboard e-stop; the remote'"'"'s X (HALT) and Select (KILL) act through the drive.'

# Stamp which checkout the Thor carries
_groot-stamp:
    @uv run python scripts/g1/stamp_sync.py {{groot_host}} {{groot_root}}

# Ship the asena/ package (a PYTHONPATH package on the Thor, not a pip install).
groot-sync-asena:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/asena'
    rsync -a -e '{{sshq}}' --exclude __pycache__ \
        --exclude '* [0-9].*' asena/ {{groot_host}}:{{groot_root}}/asena/
    @echo "[groot] synced asena/ (incl. web/static — the remote deck serves it)"
    @just _groot-stamp

# Repair the runtime venv's pure-Python deps (the venv is hand-built; torch stays untouched).
groot-venv-deps *pkgs="msgpack pyzmq numpy pillow fastapi uvicorn mcap":
    ssh {{groot_host}} 'export PATH=$HOME/.local/bin:$PATH; \
      uv pip install -q --python {{asena_py}} {{pkgs}} || \
        { {{asena_py}} -m ensurepip -q && \
          {{asena_py}} -m pip install -q {{pkgs}}; }; \
      {{asena_py}} -c "import msgpack, zmq, numpy, PIL; print(\"  deps ok: msgpack\", msgpack.version)"'

# Theta X 360 stream BY HAND: the same argv as the `theta` supervisor unit (stack_supervisor.py).
groot-theta-server mode="2K" hz="2" *args="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real && \
        venv/bin/python -u stream/stream_server.py \
          --theta --theta-mode {{mode}} --theta-hz {{hz}} \
          --no-realsense --no-depth --no-state \
          --pub-port 5571 --rep-port 5570 {{args}}'

# Mount height + roll/pitch from a floor-plane fit, and the near-field self-hit envelope.
groot-lidar-extrinsic seconds="20" *args="":
    ssh {{groot_host}} '{{thor_env}} {{groot_dds_py}} \
        {{groot_root}}/backends/g1_real/sensor_tests/test_lidar_extrinsic.py \
        --seconds {{seconds}} {{args}}'

# Stop the supervisor WITHOUT stopping what it started.
groot-stack-kill:
    ssh {{groot_host}} 'pkill -f "[s]tack_supervisor.py"' || true

# Start the deck on the Thor by hand (the `deck` unit)
groot-deck-remote:
    uv run python scripts/g1/stack_ctl.py start deck
    @echo "[deck-remote] wire:      http://{{groot_host_ip}}:8092"

# The deck on the Mac, at / and /agent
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

# Is the Theta actually enumerated, and in which mode?
groot-theta-check:
    ssh {{groot_host}} 'sh {{groot_root}}/backends/g1_real/stream/theta_state.sh; \
      echo "  :5571 (rgb360 pub) $(ss -ltn | grep -q :5571 && echo bound || echo free)"'

# Run the nav facade by hand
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

# Sync every tree the robot runs from, in one go
groot-sync-all: groot-sync groot-sync-asena groot-sync-nav groot-sync-scripts groot-sync-refs groot-sync-model
    @echo "[groot] all runtime trees synced — restart any process you changed"

# Build the robot model with the YAM grippers and sync it to the Thor
groot-sync-model:
    uv run --no-sync python -m asena.device.robot_model
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/backends/g1_mujoco/assets/menagerie/unitree_g1'
    rsync -a -e '{{sshq}}' --exclude '*.png' \
        backends/g1_mujoco/assets/menagerie/unitree_g1/ \
        {{groot_host}}:{{groot_root}}/backends/g1_mujoco/assets/menagerie/unitree_g1/
    @echo "[groot] synced the G1 model with the YAM grippers (validator)"

# Back up the agent's own work from the Thor (one way) into data/coding_agent/, which git ignores.
groot-pull-agent:
    @if ! {{sshq}} {{groot_host}} 'test -d /srv/asena_agent/workspace' 2>/dev/null; then echo "[pull] no agent workspace on the Thor (or Thor unreachable) — nothing to pull"; exit 0; fi; \
    d=data/coding_agent; mkdir -p $d/workspace $d/transcripts $d/scratch; \
    g=$({{sshq}} {{groot_host}} 'for g in "${ASENA_AGENT_GITDIR:-}" ~/.asena_agent/srv_asena_agent/workspace.git /srv/asena_agent/workspace.git; do [ -n "$g" ] && [ -d "$g" ] && { echo "$g"; break; }; done' 2>/dev/null); \
    if [ -n "$g" ]; then {{sshq}} {{groot_host}} "git --git-dir=$g bundle create /tmp/agent_workspace.bundle --all >/dev/null 2>&1 && echo \"[pull] bundled \$(git --git-dir=$g rev-list --all --count) workspace commits\"" && rsync -a -e '{{sshq}}' {{groot_host}}:/tmp/agent_workspace.bundle $d/workspace.bundle; else echo "[pull] no workspace history on the Thor yet"; fi; \
    rsync -a --delete -e '{{sshq}}' --exclude .git --exclude refs --exclude __pycache__ {{groot_host}}:/srv/asena_agent/workspace/ $d/workspace/; \
    rsync -a -e '{{sshq}}' {{groot_host}}:/srv/asena_agent/transcripts/ $d/transcripts/; \
    rsync -a -e '{{sshq}}' --max-size=1m --exclude 'claude-*' --exclude __pycache__ --exclude '*.pyc' {{groot_host}}:/srv/asena_agent/scratch/ $d/scratch/; \
    echo "[pull] $d: $(du -sh $d | cut -f1) — $(ls $d/workspace/skills 2>/dev/null | wc -l | tr -d ' ') skills · $(ls $d/transcripts | wc -l | tr -d ' ') transcripts · $(ls $d/scratch | wc -l | tr -d ' ') scratch dirs"

groot-sync-refs:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/refs'
    rsync -a -e '{{sshq}}' --exclude __pycache__ refs/ {{groot_host}}:{{groot_root}}/refs/
    @echo "[groot] synced refs/ (frozen checklists the device unit reads)"
    @just _groot-stamp

# Sync the robot-side scripts (scripts/g1, scripts/eval, scripts/coding_agent)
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

# The device server by hand: the supervisor's device unit is fixed-argv by design (never wire-supplied).
groot-device toolset="raw":
    #!/usr/bin/env bash
    set -uo pipefail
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

# Switch the operator mode: coding_agent or none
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
    case "{{mode}}" in
      coding_agent) curl -s -m 5 http://$H:5580/tools | python3 -c "import json,sys; d=json.load(sys.stdin); got=str(d['toolset']).split('+')[0]; assert got=='raw', got; print('[mode] device serves', d['toolset'], len(d.get('tools', [])), 'tools — MANUAL only: every card waits for a person to press GO')" || { echo "[mode] VERIFY FAILED: device does not serve raw"; exit 1; } ;;
    esac
    tok=$(cat ~/.asena/gate_token 2>/dev/null || true)
    [ -n "$tok" ] && curl -s -m 3 -X POST http://$H:5580/phase -H 'Content-Type: application/json' -d "{\"params\":{\"phase\":\"idle\",\"token\":\"$tok\"}}" >/dev/null 2>&1 || true
    exp="{{mode}}"; [ "$exp" = "none" ] && exp=platform
    echo "[mode] after:"; uv run python scripts/g1/mode_check.py --host $H --expect "$exp" | python3 -c "import json,sys; d=json.load(sys.stdin); print('   ', d['mode'], ('— ' + d['why']) if d['why'] else '')"

# Clear a stale pixel proposal on the facade
groot-proposal-clear:
    uv run python - << 'PY'
    import zmq, json
    s = zmq.Context.instance().socket(zmq.REQ); s.RCVTIMEO = 3000; s.LINGER = 0
    s.connect("tcp://{{groot_host_ip}}:5566")
    s.send_json({"action": "pixel_proposal_respond", "params": {"decision": "clear", "denied_by": "human_clear"}})
    print(json.dumps(s.recv_json())[:300])
    PY

# Bind a recording to a deliberate version: tag HEAD, push nothing.
groot-tag name:
    git tag -a {{name}} -m "platform tag {{name}} ($(date -u +%Y-%m-%dT%H:%MZ))"
    @echo "[tag] {{name}} -> $(git rev-parse --short HEAD). Sync so the stamp sees it: just groot-sync-all"

# Pull the recordings from the Thor to the Mac
groot-bags-pull:
    mkdir -p bags
    rsync -a --info=progress2 -e '{{sshq}}' \
        --include='deck-*.mcap' --include='*.eval.json' --include='*.eval.md' --exclude='*' \
        {{groot_host}}:{{groot_root}}/bags/ bags/
    @ls -lht bags/*.mcap 2>/dev/null | head -5

# Copy the gate token from the Thor to the Mac (mode 600)
groot-token-pull:
    mkdir -p ~/.asena && umask 077 && {{sshq}} {{groot_host}} 'cat ~/.asena/gate_token' > ~/.asena/gate_token && chmod 600 ~/.asena/gate_token && echo "[token] pulled ($(wc -c < ~/.asena/gate_token | tr -d ' ') bytes)"

# Is the robot running THIS checkout?
groot-drift:
    @uv run python scripts/g1/deploy_check.py --host {{groot_host}} \
        --root {{groot_root}} --repo {{justfile_directory()}}

# Is the SLAM map calling the robot's OWN floor an obstacle?
groot-map-health host=groot_host_ip:
    uv run python scripts/g1/map_health.py --host {{host}}

# The Thor's network in one block — wifi, the robot wire, which deck URL this Mac can open.
groot-network:
    @uv run python scripts/g1/net_status.py --host {{groot_host}} --ip {{groot_host_ip}}

# Install the wifi keeper on the Thor (sudo)
groot-wifi-install profile=wifi_profile:
    @[ -n "{{profile}}" ] || { echo "[wifi] name the NetworkManager connection: just groot-wifi-install <profile>, or set ASENA_WIFI_PROFILE" >&2; exit 2; }
    ssh -t {{groot_host}} 'sudo PROFILE={{profile}} bash "{{groot_root}}/backends/g1_real/scripts/wifi_keeper_install.sh"'

# Bring the wifi up now (no sudo once the keeper's polkit rule is installed) and show it.
groot-wifi-up profile=wifi_profile:
    @[ -n "{{profile}}" ] || { echo "[wifi] name the NetworkManager connection: just groot-wifi-up <profile>, or set ASENA_WIFI_PROFILE" >&2; exit 2; }
    {{sshq}} {{groot_host}} 'nmcli con up {{profile}} 2>&1 | tail -1; sleep 3; nmcli -t -f GENERAL.STATE,GENERAL.CONNECTION dev show wlP1p1s0 | tr "\n" " "; ip -br addr show wlP1p1s0 | awk "{print \$3}"; tail -n 3 /tmp/wifi_keeper.log 2>/dev/null'

# The AGENT jail's hostile probe: as asena-agent, through the seccomp wrapper.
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

# Sync backends/g1_mujoco/ (the facade) to the Thor
groot-sync-nav:
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/backends/g1_mujoco'
    rsync -a -e '{{sshq}}' --exclude __pycache__ --exclude assets --exclude '*.xml' \
        --exclude '* [0-9].*' backends/g1_mujoco/ {{groot_host}}:{{groot_root}}/backends/g1_mujoco/
    @echo "[groot] synced backends/g1_mujoco/"
    @just _groot-stamp

# Show the Thor's power mode and clocks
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

# Pin the clocks to max within the current power budget
groot-clocks-max:
    ssh -t {{groot_host}} 'sudo jetson_clocks && echo "--- after ---" && sudo jetson_clocks --show 2>/dev/null | head -8'

groot_dds_py := env_var_or_default("ASENA_DDS_PY", asena_home + "/.venv_dds/bin/python")

# Can drive_server run here?
groot-drive-env:
    ssh {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && {{thor_env}} {{groot_dds_py}} sdk_path.py'

# Launch the drive server by hand over ssh -t (the fallback for the drive units)
groot-drive allow="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && \
        {{thor_env}} {{groot_dds_py}} -u drive_server.py --wire legacy --keep-external-sonic \
        --auth-token-file ~/.asena/gate_token --grippers right,left {{allow}}'

# The drive by hand, with the upper-body pose held across idle frames
groot-drive-upperlock allow="":
    ssh -t {{groot_host}} 'cd {{groot_root}}/backends/g1_real/sonic && \
        {{thor_env}} {{groot_dds_py}} -u drive_server.py --wire legacy --keep-external-sonic \
        --auth-token-file ~/.asena/gate_token --grippers right,left \
        --profile real-upperlock {{allow}}'

# Is anything of ours alive on the Thor?
groot-ps:
    ssh {{groot_host}} 'pgrep -af "[o]ak_server.py|[d]rive_server.py|[g]1_deploy" || echo "nothing running"'

# Stop OUR drive units (they bind :5556/:5562) through the supervisor.
groot-drive-stop:
    uv run python scripts/g1/stack_ctl.py stop drive drive_motion

# Install the apt packages for the Theta X streaming build
groot-theta-apt:
    ssh -t {{groot_host}} 'sudo apt-get install -y libusb-1.0-0-dev 2>&1 | tail -3; \
      echo "--- verify ---"; \
      pkg-config --exists libusb-1.0 && echo "  libusb-1.0 $(pkg-config --modversion libusb-1.0)" \
        || echo "  STILL MISSING"; \
      echo "--- nvjpegenc (the real pipeline uses this, not jpegenc) ---"; \
      gst-inspect-1.0 nvjpegenc >/dev/null 2>&1 && echo "  ok" || echo "  MISSING"'

# Build the Theta X streaming driver on the Thor (once).
groot-theta-build *args="":
    ssh {{groot_host}} '{{thor_env}} THETA_SRC={{theta_src}} bash {{groot_root}}/backends/g1_real/install_theta.sh {{args}}'

# Diagnose the Theta stream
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

# Add the robot user to plugdev so libusb can open the Theta
groot-theta-perms:
    ssh -t {{groot_host}} 'sudo usermod -aG plugdev unitree && echo "added"'
    ssh {{groot_host}} 'echo "groups now: $(id -nG)"'

# What does each USB device call ITSELF?
groot-usb-names:
    ssh {{groot_host}} 'for d in /sys/bus/usb/devices/*/; do \
        v=$(cat $d/idVendor 2>/dev/null); p=$(cat $d/idProduct 2>/dev/null); \
        [ -n "$v" ] || continue; \
        m=$(cat $d/manufacturer 2>/dev/null); n=$(cat $d/product 2>/dev/null); \
        case "$v" in 1d6b|0bda) continue;; esac; \
        printf "  %s:%s  %-26s %s\n" "$v" "$p" "$m" "$n"; done'

groot_lidar_ep := groot_host_ip + ":5561"

# Bring up the whole stack after a reboot (mode: coding_agent or none)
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

# Open the deck once it answers: polls http://<host>:<port>/.
groot-deck-open host=groot_host_ip port="8092":
    @url=http://{{host}}:{{port}}; \
     for i in $(seq 1 40); do \
       code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 $url/ || true); \
       [ "$code" = "200" ] && { echo "[deck] $url is live"; open $url 2>/dev/null || \
         xdg-open $url 2>/dev/null || echo "[deck] open $url"; exit 0; }; \
       echo "[deck] waiting for $url (got $code) ... $i/40"; sleep 3; \
     done; \
     echo "[deck] never came up. Is the deck unit up? (uv run python scripts/g1/stack_ctl.py status deck)"; exit 1

# Verify the lidar wire, with one retry
_groot-up-wire-verify:
    @uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} || ( \
      echo "[up] lidar wire silent — full reclaim: stop lane, reboot, CLAIM, relaunch"; \
      uv run python scripts/g1/stack_ctl.py stop slamlane; \
      ssh {{groot_host}} 'cd {{groot_root}}/backends/g1_real && \
        venv/bin/python livox/mid360.py reboot 2>&1 | tail -1 && sleep 14 && \
        venv/bin/python livox/mid360.py claim 2>&1 | tail -1'; \
      uv run python scripts/g1/stack_ctl.py start slamlane; sleep 15; \
      uv run python scripts/g1/wire_check.py --host {{groot_host_ip}} )

# Clear the SLAM map: reset its consumers, then restart the SLAM lane
groot-slam-reset:
    @echo "[slam-reset] clearing consumers (terrain map, trajectory)"
    -ssh {{groot_host}} '{{asena_py}} {{groot_root}}/scripts/g1/slam_reset.py'
    @echo "[slam-reset] restarting the SLAM lane"
    uv run python scripts/g1/stack_ctl.py restart slamlane
    @echo "[slam-reset] done — the map is empty; drive a little to refill it"

# Live SLAM pose vs drive odom, side by side.
groot-slam-pose:
    uv run python scripts/g1/slam_pose_watch.py

# The stack supervisor, DETACHED in tmux so it outlives the ssh session.
groot-svc-stack:
    -ssh {{groot_host}} 'pkill -f "[s]tack_supervisor.py"'
    ssh {{groot_host}} 'tmux kill-session -t stacksup 2>/dev/null; sleep 1; \
      tmux new-session -d -s stacksup "{{thor_env}} {{groot_dds_py}} -u \
        {{groot_root}}/backends/g1_real/stack_supervisor.py --port 5564 \
        2>&1 | tee /tmp/stacksup.log"'
    @sleep 2; just groot-svc-list

# tmux sessions on the Thor: stacksup · sonic (yours) · twin-install · headcalib.
groot-svc-list:
    @ssh {{groot_host}} 'tmux ls 2>/dev/null || echo "  (no tmux sessions)"'

groot-svc-log name="stacksup" n="40":
    @ssh {{groot_host}} 'tail -{{n}} /tmp/{{name}}.log 2>/dev/null || echo "no /tmp/{{name}}.log"'

groot-svc-attach name="stacksup":
    ssh -t {{groot_host}} 'tmux attach -t {{name}}'

groot-svc-kill name="stacksup":
    @ssh {{groot_host}} 'tmux kill-session -t {{name}} 2>/dev/null && echo "killed {{name}}" || echo "{{name}} not running"'

# Kill ALL robot tmux sessions except the known ones (sonic/stacksup/ twin-install/headcalib).
groot-svc-clean:
    @ssh {{groot_host}} 'tmux list-sessions -F "#{session_name}" 2>/dev/null \
      | grep -v -E "^(sonic|stacksup|twin-install|headcalib)$" \
      | while read s; do tmux kill-session -t "$s" 2>/dev/null && echo "killed $s"; done; \
      echo "[clean] done"; tmux list-sessions 2>/dev/null || echo "  (no sessions)"'

# Flight recorder from the LAPTOP: every wire of a live session into ONE MCAP.
g1-flight-record *args="":
    uv run python scripts/g1/flight_recorder.py --host {{groot_host_ip}} {{args}}

wifi_profile := env_var_or_default("ASENA_WIFI_PROFILE", "")
gripper_serial_right := env_var_or_default("ASENA_GRIPPER_SERIAL_RIGHT", "")
gripper_serial_left := env_var_or_default("ASENA_GRIPPER_SERIAL_LEFT", "")
sonic_src := env_var_or_default("ASENA_SONIC_SRC", "")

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
    ssh {{groot_host}} "export {{thor_env}}; $cmd"

# Run a LOCAL script on the Thor via stdin — no quoting games, nothing left behind in /tmp.
thor-sh script *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    if grep -Eqi '{{thor_denylist}}' {{quote(script)}}; then
        echo "[thor-sh] REFUSED: {{script}} matches the motion denylist" >&2
        grep -Eni '{{thor_denylist}}' {{quote(script)}} >&2
        exit 1
    fi
    ssh {{groot_host}} 'bash -s' -- {{args}} < {{quote(script)}}

# One-shot situation report: who am I, what ROS, how much disk/cores, is the lidar link up.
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

# Soak the facade: concurrent probes while the live-plan loop runs, then check every port still answers.
groot-soak secs="25" threads="4":
    uv run python {{justfile_directory()}}/scripts/g1/facade_soak.py {{secs}} {{threads}}

# Rerun 3D deck: accumulated SLAM cloud + robot trail + the four cardinal camera crops.
groot-rerun *args="":
    uv run python scripts/g1/rerun_deck.py --host {{groot_host_ip}} {{args}}

# Start the install detached in a tmux session on the Thor (a dropped ssh cannot kill a long LFS pull).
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

# What is installed and what runs: checkout pin, sim venv, the twin units.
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

# The twin's world file: the bag's table + a FREE carton.
groot-twin-scene *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_box_scene.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_twin_root}}/.venv_sim/bin/python {{groot_root}}/scripts/g1/twin_box_scene.py --gear-root {{groot_twin_root}} --check {{args}}'

# Talk to the twin's sim loop: state | bodies | body carton | reset carton [--pos X Y Z] | drop.
groot-twin-ctl *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py {{args}}'

# Bring the twin up beside the real robot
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

# Arm and start the TWIN drive (:5662).
groot-twin-arm *args="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/drive_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/drive_ctl.py arm --drive tcp://127.0.0.1:5662 \
        && {{groot_dds_py}} {{groot_root}}/scripts/g1/drive_ctl.py start --drive tcp://127.0.0.1:5662 {{args}}'

# Twin DOWN: the sim world and the twin drive off.
groot-twin-down:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run python scripts/g1/stack_ctl.py stop drive_twin sim_loop || true
    echo "[twin] down — the real drive, deck and stack were never touched"

# Place objects in the twin from a JSON file on the Mac
groot-twin-set file *flags="":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' {{file}} {{groot_host}}:/tmp/twin_objects.json
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py set @/tmp/twin_objects.json {{flags}}'

# Prove the twin's DDS never mixes with the robot's: subscribers only, three seconds per interface.
groot-twin-isolation seconds="3":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_isolation_probe.py {{groot_host}}:{{groot_root}}/scripts/g1/
    for i in lo wire; do
        {{sshq}} {{groot_host}} 'cd {{groot_root}} && LD_LIBRARY_PATH=/usr/local/lib {{groot_dds_py}} scripts/g1/twin_isolation_probe.py --iface '"$i"' --seconds {{seconds}}' || true
    done

# Render one frame of the twin to data/twin_<view>.png
groot-twin-view view="third":
    #!/usr/bin/env bash
    set -euo pipefail
    rsync -a -e '{{sshq}}' scripts/g1/twin_ctl.py {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} '{{groot_dds_py}} {{groot_root}}/scripts/g1/twin_ctl.py render --view {{view}} --out /tmp/twin_view.png' | tail -c 300; echo
    mkdir -p data
    rsync -a -e '{{sshq}}' {{groot_host}}:/tmp/twin_view.png data/twin_{{view}}.png
    echo "[twin] data/twin_{{view}}.png"

# The weights and the GraspGenX clone, Mac -> Thor: about 2.8 GB the first time, seconds after that.
groot-grasp-sync:
    ASENA_THOR_HOST={{groot_host}} bash scripts/g1/grasp_sync.sh

# Install the grasp lane on the Thor (scripts/g1/install_grasp_thor.sh)
groot-grasp-install *stages="":
    #!/usr/bin/env bash
    set -euo pipefail
    {{sshq}} {{groot_host}} 'mkdir -p {{groot_root}}/scripts/g1'
    rsync -a -e '{{sshq}}' scripts/g1/install_grasp_thor.sh {{groot_host}}:{{groot_root}}/scripts/g1/
    {{sshq}} {{groot_host}} 'test -f {{groot_root}}/backends/g1_real/grasp/selftest.py && test -f {{groot_root}}/asena/sensors/oak_geometry.py' \
        || { echo "[grasp] the mirror lacks backends/g1_real/grasp/ or asena/sensors/: just groot-sync-all first" >&2; exit 1; }
    {{sshq}} -t {{groot_host}} 'bash -o pipefail -c "{{thor_env}} bash {{groot_root}}/scripts/g1/install_grasp_thor.sh {{stages}} 2>&1 | tee /tmp/grasp-install.log"'

# Which of SAM 2.1 / SAM 3 / GraspGenX are usable on the Thor, found by running them.
groot-grasp-check *args="":
    {{sshq}} {{groot_host}} 'f={{groot_root}}/scripts/g1/install_grasp_thor.sh; test -f "$f" || { echo "[grasp] $f is not on the Thor: just groot-grasp-install first" >&2; exit 1; }; {{thor_env}} bash "$f" check {{args}}'
