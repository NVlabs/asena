#!/usr/bin/env python3
"""Start/stop the robot stack's units on the Thor, over ZMQ. NO MOTION AUTHORITY.

The sensor and model processes get restarted often during a session —
bouncing the Theta after it drops off USB, restarting the facade after a sync.
This puts them behind the same REP-socket pattern the drive server uses, so the
deck can do it without an ssh round trip from a laptop.

WHAT IT DELIBERATELY CANNOT DO. There is no unit for SONIC, and there will not
be one: SONIC is the process that writes rt/lowcmd, and it is launched by a
human in a terminal so its keyboard 'O' e-stop stays under a hand. Nothing here
can start it, and the drive units pass --keep-external-sonic so nothing here
can kill the one you started either.

The drive server IS here, under the rule "no unit may grant motion
implicitly". It
is a client of SONIC, not a mover: with SONIC down it serves pose and refuses
motion. It is split into two units so the choice is visible in the panel rather
than buried in argv, and both come up DISARMED.

Units are an ALLOWLIST of fixed argv. Nothing here takes a command, a path or a
shell string from the wire — the request selects a name, and unknown names are
refused. That is the whole security model, and it is why it is short.

    $ASENA_DDS_PY -u stack_supervisor.py --port 5564

Paths (one scheme, every one overridable from the environment): ASENA_ROOT is
this repository (derived from this file when unset), ASENA_HOME the robot's
workspace (default /home/unitree/asena), ASENA_PY the runtime venv's python
(default $ASENA_HOME/.venv/bin/python: facade, deck, device, stt) and
ASENA_DDS_PY the DDS interpreter (default $ASENA_HOME/.venv_dds/bin/python:
drive, grippers).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import zmq

ROOT = Path(os.environ.get("ASENA_ROOT") or Path(__file__).resolve().parents[2])
HOME = Path(os.environ.get("ASENA_HOME") or "/home/unitree/asena")
G1 = ROOT / "backends/g1_real"
PY = os.environ.get("ASENA_PY") or str(HOME / ".venv/bin/python")
SONIC = ROOT / "backends/g1_real/sonic"
DDS_PY = os.environ.get("ASENA_DDS_PY") or str(HOME / ".venv_dds/bin/python")
# the physics twin: upstream's checkout inside the mirror + its sim venv
GEAR = ROOT / "backends/gear_sonic/GR00T-WholeBodyControl"
SIM_PY = str(GEAR / ".venv_sim/bin/python")
TWIN_SCENE = str(GEAR / "gear_sonic/data/robot_model/model_data/g1/asena_twin_box.xml")
SIMLOOP_SOCK = "ipc:///tmp/asena-simloop.sock"
DECK_ARGV = [PY, "-u", "-m", "asena.web.g1_real_viewer",
                     "--robot-host", "127.0.0.1",
                     "--pub-port", "5561", "--rep-port", "5560",
                     "--theta-pub", "127.0.0.1:5571",
                     "--lidar-pub", "127.0.0.1:5561",
                     "--plan-pub", "127.0.0.1:5565",
                     # the head OAK's colour: the HEAD CAM pane on a grasp
                     # card. Nothing arrives until the oak or oak_stereo unit is up.
                     "--oak-pub", "127.0.0.1:5583",
                     # the body wire (the frame's pose under a grasp card's jaws) and the
                     # OAK unit's REP (the robot's clock for the frame's age)
                     "--body-pub", "127.0.0.1:5573",
                     "--oak-rep", "127.0.0.1:5584",
                     "--drive", "tcp://127.0.0.1:5562",
                     "--stack", "tcp://127.0.0.1:5564",
                     "--probe", "tcp://127.0.0.1:5566",
                     "--nav", "tcp://127.0.0.1:5568",
                     # every interface: the operator's laptop reaches the deck over
                     # the robot network (the viewer itself defaults to 127.0.0.1)
                     "--port", "8092", "--host", "0.0.0.0"]


def dds_env() -> dict:
    """LD_LIBRARY_PATH with ROS's CycloneDDS removed.

    ROS 2 Jazzy ships its own libddsc.so.0, built from a different commit than
    unitree's, and LD_LIBRARY_PATH wins over RPATH — so anything that links
    unitree_sdk2py while ROS is on the path resolves half its DDS symbols
    against the wrong allocator and segfaults inside dds_stream_free_sample.
    SONIC_NATIVE.md documents this as THE ONE GOTCHA.

    It matters more here than at a `just` recipe, because this supervisor
    inherits the environment of whichever ssh session started it and then hands
    that environment to every child. A poisoned LD_LIBRARY_PATH would therefore
    be invisible at launch and fatal at the first DDS read — which reads as a
    dead robot, not a bad path. Strip it at the point of use instead of trusting
    the shell that got us here.
    """
    parts = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    keep = [d for d in parts
            if d and not re.fullmatch(r"/opt/ros/[^/]+/lib/[^/]+-linux-gnu", d)]
    return {"LD_LIBRARY_PATH": ":".join(keep)}


def _units() -> dict[str, dict]:
    """name -> {argv, cwd, env, about}. Fixed argv, never wire-supplied."""
    return {
        # theta and lidar are INDEPENDENT processes on independent port pairs
        # (camera:5570/:5571, lidar:5560/:5561) — restarting one must not
        # blink the other. One stream_server on one port pair couples them
        # (handovers reading as units killing each other, exit badges, BEV
        # gaps on camera restarts). The one true exclusivity is per SENSOR:
        # two processes may not claim the same Mid-360 or the same camera,
        # which unit identity expresses directly — theta is theta, lidar is
        # lidar. Match disambiguation is by flag, not excludes: a camera-only
        # cmdline has no "--lidar", and vice versa.
        "theta": {
            "argv": [str(G1 / "venv/bin/python"), "-u",
                     str(G1 / "stream/stream_server.py"),
                     "--theta", "--theta-mode", "2K",
                     "--no-realsense", "--no-depth", "--no-state",
                     "--pub-port", "5571", "--rep-port", "5570"],
            "cwd": str(G1),
            "match": "stream_server.py",
            "match_extra": "--theta",
            "excludes": ["insta"],
            "about": "camera — Theta X 2K → :5571",
        },
        # The OTHER 360 camera. Mutually exclusive with "theta": both publish
        # 'rgb360' on:5571, and two writers on one topic is a silent
        # interleave, not an error. Swap by hardware — start whichever is on
        # the mast and the excludes stop the other.
        "insta": {
            "argv": [str(G1 / "venv/bin/python"), "-u",
                     str(G1 / "stream/stream_server.py"),
                     # 180: the X5 is clamped to the mast facing BACKWARDS
                     # (measured). Explicit here rather than left to
                     # the flag's default so `stack status` shows the mount.
                     "--insta", "--insta-size", "2880x1440",
                     "--insta-lon-deg", "180",
                     "--no-realsense", "--no-depth", "--no-state",
                     "--pub-port", "5571", "--rep-port", "5570"],
            "cwd": str(G1),
            "match": "stream_server.py",
            "match_extra": "--insta",
            "excludes": ["theta"],
            "about": "camera — Insta360 X5 webcam mode, 2880x1440 equirect → :5571",
        },
        # The head OAK, ON DEMAND: neither unit is named by groot-up or
        # groot-mode — `just groot-oak-up [stereo]` starts
        # one, `just groot-oak-stop` stops both. Both serve CAM_A at its native
        # 1280x800, raw: the image the head calibration (head_calib/) is solved in. They
        # exclude each other because depthai access is exclusive (one process per
        # OAK). Told apart by flag: every depth flag lives ONLY in oak_stereo's
        # argv, because match_not is a substring test and a "--depth..." flag in
        # `oak` would hide it from its own pgrep. 8 s grace, not 5: the unit
        # closes the device on SIGINT, and a SIGKILL mid-close is what knocks the
        # Myriad X off the USB bus (head_oak_server._install_sigterm). No env: the
        # server imports no asena, like theta/insta.
        "oak": {
            "argv": [str(G1 / "venv/bin/python"), "-u",
                     str(G1 / "stream/head_oak_server.py"),
                     "--fps", "10", "--jpeg-quality", "90",
                     "--port", "5583", "--rep-port", "5584"],
            "cwd": str(G1 / "stream"),
            "match": "head_oak_server.py",
            "match_not": "--depth",
            "excludes": ["oak_stereo"],
            "stop_grace_s": 8.0,
            "about": "head OAK — CAM_A 1280x800 raw (the calibration's image) → :5583 · "
                     "REP :5584 — on demand, not in groot-up",
        },
        # The same image plus stereo depth aligned to it: 640x400 monos,
        # subpixel, ImageAlign to the one CAM_A output the encoder encodes; the
        # host publishes every 2nd depth frame, u16 mm on its own port.
        "oak_stereo": {
            "argv": [str(G1 / "venv/bin/python"), "-u",
                     str(G1 / "stream/head_oak_server.py"),
                     "--fps", "10", "--jpeg-quality", "90",
                     "--port", "5583", "--rep-port", "5584",
                     "--depth", "--depth-port", "5585", "--depth-every", "2",
                     # 1280x800 monos (a depth check vs the calibration board): the desk's
                     # median +27 mm -> +2..+4 mm, 28 % -> 55-58 % within 2 cm; 10 fps over USB 2.0
                     "--mono-size", "1280", "800", "--subpixel",
                     "--align", "imagealign"],
            "cwd": str(G1 / "stream"),
            "match": "head_oak_server.py",
            "match_extra": "--depth",
            "excludes": ["oak"],
            "stop_grace_s": 8.0,
            "about": "head OAK + stereo — CAM_A 1280x800 raw → :5583, depth aligned to it "
                     "→ :5585 · REP :5584 — on demand, not in groot-up",
        },
        "lidar": {
            # THE ONLY lidar argv: nothing else launches stream_server.py
            # with --lidar (unit drift is the failure class that keeps
            # biting: probe ports, the dead:5563 feed).
            "argv": [str(G1 / "venv/bin/python"), "-u",
                     str(G1 / "stream/stream_server.py"),
                     "--lidar", "--lidar-force",
                     "--no-realsense", "--no-depth",
                     "--pub-port", "5561", "--rep-port", "5560"],
            "cwd": str(G1),
            "match": "stream_server.py",
            "match_extra": "--lidar",
            "about": "lidar driver — Mid-360 raw points → :5561 (the BEV draws this)",
            "excludes": ["slamlane"],
        },
        # SLAM lane: livox_ros_driver2 + arise_slam + ROS->ZMQ bridge. Owns
        # the Mid-360 INSTEAD of the lidar unit (per-point timestamps only
        # the ROS driver produces); the bridge keeps:5561 byte-compatible and
        # adds slam_pose/slam_map. Zero motion authority.
        "slamlane": {
            "argv": ["bash", str(ROOT / "backends/g1_real/slam/slam_lane.sh")],
            "cwd": str(ROOT / "backends/g1_real/slam"),
            "match": "slam_lane.sh",
            "about": ("SLAM lane — arise_slam odometry + global map "
                      "→ :5561 (swaps with lidar)"),
            "excludes": ["lidar"],
        },
        "facade": {
            "argv": [PY, "-u", str(ROOT / "backends/g1_mujoco/nav_facade.py"),
                     "--socket", "ipc:///tmp/asena-g1-nav.sock",
                     "--drive", "tcp://127.0.0.1:5562",
                     "--lidar-pub", "127.0.0.1:5561",
                     "--plan-pub", "5565",
                     "--probe-port", "5566", "--nav-port", "5568",
                     # Thor-side ext-deadman: a real campaign
                     # halts ≤5 s after the last external caller goes silent
                     # (Mac sleep, Wi-Fi drop) — the Thor stops itself.
                     "--ext-deadman-s", "5",
                     # Capability token: escalation verbs need
                     # it on every socket; groot-up generates the file.
                     "--auth-token-file", "~/.asena/gate_token",
                     "--stream-host", "127.0.0.1",
                     "--stream-port", "5571"],
            "cwd": str(ROOT / "backends/g1_mujoco"),
            "env": {"PYTHONPATH": str(ROOT)},
            "match": "nav_facade.py",  # basename, NOT argv[2]: that is an ABSOLUTE
            # path and a relative launch — launched relative ("nav_facade.py") by just groot-nav-facade — never matches it,
            # so an already-running service would report as stopped and
            # invite a second start on a bound port.
            "about": "nav core — terrain map · A* · guard · safety ladder (reads :5561 + :5571, drives :5562)",
        },
        # Speech-to-text: Parakeet behind HTTP on the Thor, fed by
        # the THETA X's built-in mic (its USB audio interface registers an
        # ALSA capture card). This is the ON-DEMAND path — the `listen` tool.
        # Perception only.
        "stt": {
            "argv": [PY, "-u", str(ROOT / "scripts/g1/stt_service.py"),
                     "--port", "8095"],
            "cwd": str(ROOT),
            "env": {"PYTHONPATH": str(ROOT)},
            "match": "stt_service.py",
            "about": "speech-to-text — Parakeet on :8095 (the listen tool)",
        },
        # the coding agent's device server: raw sensors in, proposals out; the server
        # beacons its lane to the facade, which refuses arm and jaw cards while it is stale.
        # GUARDED: a stop or restart of the RUNNING unit is refused while a proposal is
        # APPROVED (the robot may be walking), unless forced (Supervisor._operator_guard).
        "device": {
            "argv": [PY, "-u", "-m", "asena.device.server",
                     "--toolset", "raw",
                     "--twin-drive", "tcp://127.0.0.1:5662",
                     "--twin-socket", SIMLOOP_SOCK,
                     "--twin-body-wire", "tcp://127.0.0.1:5673"],
            "cwd": str(ROOT),
            "env": {"PYTHONPATH": str(ROOT)},
            "match": "asena.device.server",
            "match_extra": "--toolset raw",
            "guarded": True,
            "about": "device toolbox — the coding agent's tools (raw sensors, legs, upper "
                     "body, grippers, grasp lane, the twin) — :5580",
        },
        # The deck, Thor-resident: asena.web.g1_real_viewer against localhost
        # wires, on:8092 over the robot network. Started by groot-up (or the
        # STACK panel row this entry adds). The deck grants nothing by itself
        # — GO flows through the armed drive + guard chain.
        "deck": {
            "argv": DECK_ARGV,
            "cwd": str(ROOT),
            "env": {"PYTHONPATH": str(ROOT)},
            "match": "asena.web.g1_real_viewer",
            "about": "the deck — :8092 on the robot network",
        },
        # --- the drive link -------------------------------------------------
        #
        # A web page must not become a route to motion authority, so the rule
        # is "no unit may GRANT motion implicitly" (not "no motion units").
        # The drive server does not move anything by itself: it is a CLIENT of
        # SONIC, and SONIC is launched by a human in their own terminal
        # precisely so its keyboard 'O' e-stop stays under a hand. Without SONIC
        # up, this process is a pose/telemetry server with a motion API that
        # returns errors.
        # Hence two units instead of one flag: the deck shows which one is
        # running, and choosing motion is a click on a differently-named button
        # rather than an argv detail nobody re-reads. Both still come up
        # DISARMED, arming is a further explicit step, and neither can start
        # while the other (or a hand-launched one) holds:5562.
        "drive": {
            "argv": [DDS_PY, "-u", str(SONIC / "drive_server.py"),
                     "--wire", "legacy", "--keep-external-sonic",
                     "--auth-token-file", "~/.asena/gate_token", "--grippers", "right,left"],
            "cwd": str(SONIC),
            "env": dds_env(),
            "about": "drive link → SONIC — telemetry/pose only, motion REFUSED",
            "stop_grace_s": 12.0,
            "match": "drive_server.py",
            "match_not": "--profile twin",
            "excludes": ["drive_motion"],
        },
        "drive_motion": {
            "argv": [DDS_PY, "-u", str(SONIC / "drive_server.py"),
                     "--wire", "legacy", "--keep-external-sonic",
                     "--auth-token-file", "~/.asena/gate_token", "--grippers", "right,left",
                     "--allow-motion"],
            "cwd": str(SONIC),
            "env": dds_env(),
            "about": "drive link → SONIC — motion PERMITTED once armed",
            "stop_grace_s": 12.0,
            "match": "drive_server.py",
            "match_extra": "--allow-motion",
            "match_not": "--profile twin",
            "excludes": ["drive"],
        },
        # --- the YAM grippers: one service per side, the drive their gateway ---------------
        # One process per side owns the CAN bus (the side lock) at 200 Hz; the drive's
        # --grippers link carries every stop tier to it. The same two-unit rule as the
        # drive: `grippers` never enables the motor (telemetry and register reads only);
        # `grippers_motion` accepts token-gated motion (home, close, open), still one card or
        # one recipe at a time. The left side has the same two units, `grippers_left` /
        # `grippers_left_motion`, and
        # the drive links both sides (--grippers right,left: a side whose server is down just
        # reads absent — the link is a socket, not a precondition).
        "grippers": {
            "argv": [DDS_PY, "-u", str(G1 / "grippers/gripper_server.py"), "right",
                     "--auth-token-file", "~/.asena/gate_token"],
            "cwd": str(G1 / "grippers"),
            "about": "right YAM gripper — telemetry only, the motor never enabled",
            "stop_grace_s": 5.0,
            "match": "gripper_server.py right",
            "match_not": "--allow-motion",
            "excludes": ["grippers_motion"],
        },
        "grippers_motion": {
            "argv": [DDS_PY, "-u", str(G1 / "grippers/gripper_server.py"), "right",
                     "--auth-token-file", "~/.asena/gate_token", "--allow-motion"],
            "cwd": str(G1 / "grippers"),
            "about": "right YAM gripper — token-gated motion PERMITTED (home / close / open)",
            "stop_grace_s": 5.0,
            "match": "gripper_server.py right",
            "match_extra": "--allow-motion",
            "excludes": ["grippers"],
        },
        "grippers_left": {
            "argv": [DDS_PY, "-u", str(G1 / "grippers/gripper_server.py"), "left",
                     "--auth-token-file", "~/.asena/gate_token"],
            "cwd": str(G1 / "grippers"),
            "about": "left YAM gripper — telemetry only, the motor never enabled",
            "stop_grace_s": 5.0,
            "match": "gripper_server.py left",
            "match_not": "--allow-motion",
            "excludes": ["grippers_left_motion"],
        },
        "grippers_left_motion": {
            "argv": [DDS_PY, "-u", str(G1 / "grippers/gripper_server.py"), "left",
                     "--auth-token-file", "~/.asena/gate_token", "--allow-motion"],
            "cwd": str(G1 / "grippers"),
            "about": "left YAM gripper — token-gated motion PERMITTED (home / close / open)",
            "stop_grace_s": 5.0,
            "match": "gripper_server.py left",
            "match_extra": "--allow-motion",
            "excludes": ["grippers_left"],
        },
        # --- the physics twin -------------------------------------------------
        # The robot's own SONIC, launched by a human in SIM mode (loopback),
        # drives upstream's MuJoCo sim loop on this very computer — BESIDE the
        # real world: the twin drive has ports of its own (REP:5662, planner
        # PUB:5656, SONIC state:5657, body PUB:5673) and the sim SONIC is
        # launched with --zmq-port 5656 --zmq-out-port 5657. Isolation is by
        # interface: the twin binds loopback, the real robot's DDS is on the
        # wire. The one hazard — a REAL-interface SONIC pointed at the twin's
        # port — is refused by the sim loop at start and by the twin drive at
        # arm and before every motion (twin_guard.py). SONIC itself stays
        # human-launched; the twin drive comes up DISARMED.
        "sim_loop": {
            "argv": [SIM_PY, "-u", str(SONIC / "sim_loop.py"),
                     "--socket", SIMLOOP_SOCK, "--robot-scene", TWIN_SCENE,
                     "--twin-sonic-port", "5656"],
            "cwd": str(GEAR),
            "env": {**dds_env(), "MUJOCO_GL": "egl"},  # offscreen renders for twin_view
            "match": "sim_loop.py",
            "about": "physics twin — upstream MuJoCo world on loopback DDS, the agent-editable "
                     "scene pool; SONIC in sim mode is yours to launch",
        },
        "drive_twin": {
            "argv": [DDS_PY, "-u", str(SONIC / "drive_server.py"),
                     "--wire", "legacy", "--keep-external-sonic",
                     "--auth-token-file", "~/.asena/gate_token",
                     "--allow-motion", "--profile", "twin", "--iface", "lo",
                     "--port", "5662", "--sonic-port", "5656",
                     "--sonic-state-port", "5657", "--body-port", "5673"],
            "cwd": str(SONIC),
            "env": dds_env(),
            "about": "drive link → SONIC-in-sim on loopback (:5662) — motion PERMITTED once "
                     "armed; rehearsals only ever move the simulated robot",
            "stop_grace_s": 12.0,
            "match": "drive_server.py",
            "match_extra": "--profile twin",
        },
    }


class Supervisor:
    def __init__(self, log_dir: Path) -> None:
        self.procs: dict[str, subprocess.Popen] = {}
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def units(self) -> dict[str, dict]:
        """Re-read on every access, because the argv here is EDITED between
        restarts and then rsynced to the robot.

        Snapshotted in __init__, a synced change would do nothing until
        somebody also restarted the supervisor, and the panel would report
        success either way (a unit coming back up with its old argv, a
        "restarted" toast and a log line stating the old values). _units() is
        pure, so re-deriving it costs nothing.
        """
        return _units()

    def _pidfile(self, name: str) -> Path:
        return self.log_dir / f"{name}.pid"

    def _owned_pid(self, name: str) -> int | None:
        """A pid THIS supervisor started, including in a previous life.

        Ownership has to outlive the supervisor process. It gets restarted
        whenever a unit's argv changes, and without this every unit it had
        started comes back as "external" — which `_start` refuses to touch and
        `_stop` reports as "not running". The panel then answers `restart` with
        an error while showing the unit as running, so the deck silently stops
        being able to control the stack it just launched (a facade restart
        appears to succeed and the old process keeps serving).

        The pid is re-validated against the unit's argv before being trusted —
        pids are recycled, and killing an unrelated process because a stale
        file named it is far worse than declining to.
        """
        f = self._pidfile(name)
        if not f.exists():
            return None
        try:
            pid = int(f.read_text().strip())
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(
                errors="replace").replace("\0", " ")
        except (ValueError, OSError):
            return None
        u = self.units[name]
        pat = u.get("match") or u["argv"][2]
        extra = u.get("match_extra", "")
        if pat not in cmd or (extra and extra not in cmd):
            return None
        return pid

    def _external_pid(self, name: str) -> int | None:
        """A matching process this supervisor did NOT start.

        Everything here is routinely launched by hand over ssh, and a panel that
        reported those as stopped would invite a second start — which means two
        processes on one port, or two models on one GPU. Adopting them for
        REPORTING is enough; we still refuse to stop what we did not spawn,
        because their owner may be watching a terminal.
        """
        u = self.units[name]
        pat = u.get("match") or u["argv"][2]        # the script path
        extra = u.get("match_extra", "")
        try:
            out = subprocess.run(["pgrep", "-af", pat], capture_output=True,
                                 text=True, timeout=3).stdout
        except Exception:                            # noqa: BLE001
            return None
        for line in out.splitlines():
            if extra and extra not in line:
                continue
            if u.get("match_not") and u["match_not"] in line:
                continue          # the twin's sibling: same script, other flags
            # Skip the sibling unit: drive / drive_motion (and each gripper
            # pair) share a script and differ only by a flag (match_extra).
            if not extra and any(
                    self.units[o].get("match_extra", "") in line and
                    self.units[o].get("match_extra") for o in u.get("excludes", [])):
                continue
            pid = line.split(None, 1)[0]
            if pid.isdigit() and int(pid) != os.getpid():
                return int(pid)
        return None

    def status(self) -> dict:
        out = {}
        for name, u in self.units.items():
            p = self.procs.get(name)
            alive = p is not None and p.poll() is None
            own = None if alive else self._owned_pid(name)
            ext = None if (alive or own) else self._external_pid(name)
            out[name] = {"running": bool(alive or own or ext), "about": u["about"],
                         "pid": (p.pid if alive else (own or ext)),
                         "external": bool(ext),
                         "adopted": bool(own and not alive),
                         "guarded": bool(u.get("guarded")),
                         "exit": (p.poll() if p is not None and not alive else None)}
        return out

    #: How long a fresh child must survive before "start" is allowed to claim
    #: success. A process that dies inside this window died of its ARGV or its
    #: environment — a bound port, a wedged sensor claim, a missing model — and
    #: reporting "ok, pid N" for it makes the stack look haunted: the
    #: unit silently reads "stopped" at some later poll, so the casualty is
    #: blamed on whatever the operator clicks next ("starting the facade shut
    #: down the theta") while the theta has been dead since its own
    #: phantom-success start.
    _SURVIVE_S = 1.5

    #: The facade's read-only probe, Thor-local — what the guard reads before a
    #: guarded unit may be stopped.
    FACADE_PROBE = "tcp://127.0.0.1:5566"

    def _facade_proposal(self) -> dict | None:
        """The facade's current proposal record, {} when none, None when the
        probe did not answer (facade down or hung — the caller decides).

        The probe has its own serving thread in the facade (it answers while
        an action is in flight); the short retry covers a probe action that
        is itself slow."""
        for attempt in range(2):
            sock = zmq.Context.instance().socket(zmq.REQ)
            sock.setsockopt(zmq.RCVTIMEO, 1500)
            sock.setsockopt(zmq.SNDTIMEO, 500)
            sock.setsockopt(zmq.LINGER, 0)
            try:
                sock.connect(self.FACADE_PROBE)
                sock.send_json({"action": "pixel_proposal", "params": {}})
                r = sock.recv_json()
                if not isinstance(r, dict) or r.get("status") == "error":
                    return {}
                return r.get("proposal") or {}
            except Exception:                  # noqa: BLE001
                if attempt == 0:
                    continue
                return None
            finally:
                sock.close(linger=0)
        return None

    def _facade_running(self) -> bool:
        """Light: this supervisor's own knowledge of the facade unit — no
        20-unit pgrep sweep inside the REP loop."""
        p = self.procs.get("facade")
        if p is not None and p.poll() is None:
            return True
        return bool(self._owned_pid("facade") or self._external_pid("facade"))

    def _operator_guard(self, name: str, verb: str) -> dict | None:
        """The condition under which a GUARDED unit (the device) may not be
        stopped or restarted (unless the human says force): a proposal is
        APPROVED, so the robot may be walking. A facade that runs but whose
        probe does not answer is refused too (unknown, not clear). Returns
        the refusal dict, or None."""
        prop = self._facade_proposal() if self._facade_running() else {}
        if prop is None:
            return {"status": "error",
                    "message": f"cannot {verb} {name}: the facade is up but "
                               "its probe did not answer (twice) — retry"}
        if str(prop.get("state", "")) == "approved":
            return {"status": "error",
                    "message": f"cannot {verb} {name}: a proposal is "
                               "APPROVED (the robot may be walking) — HALT on "
                               "the deck; if it already halted, `just "
                               "groot-proposal-clear`"}
        return None

    def _start(self, name: str) -> dict:
        u = self.units[name]
        stopped = []
        for other in u.get("excludes", []):
            # Exclusion must see ALL THREE ownership states, not just this
            # process's live children. Excluding units share a resource: lidar
            # and slamlane both claim the Mid-360 and:5561, theta and insta
            # both publish on:5571, the two drive units both bind:5562. A
            # sibling running from a PREVIOUS supervisor life (pidfile-owned)
            # or launched by hand must be visible here — otherwise the new unit
            # spawns onto bound ports and dies instantly, and its --lidar-force
            # claim can wedge the very sibling it lost to. Owned siblings are
            # stopped like our own; an EXTERNAL sibling is refused by name,
            # because its owner may be watching a terminal (same rule as
            # stopping it directly).
            alive = self.procs.get(other) and self.procs[other].poll() is None
            owned = None if alive else self._owned_pid(other)
            if alive or owned:
                self._stop(other, _swap=True)
                stopped.append(other)
                continue
            ext = self._external_pid(other)
            if ext:
                return {"status": "error",
                        "message": f"{name} conflicts with {other} (pid {ext}),"
                                   " started outside this supervisor — stop it"
                                   f" where it was launched, or force-stop"
                                   f" {other} here first"}
        if self.procs.get(name) and self.procs[name].poll() is None:
            return {"status": "ok", "note": "already running",
                    "pid": self.procs[name].pid}
        own = self._owned_pid(name)
        if own:
            return {"status": "ok", "note": "already running", "pid": own}
        ext = self._external_pid(name)
        if ext:
            return {"status": "error",
                    "message": f"{name} already running as pid {ext}, started "
                               "outside this supervisor — stop it there first"}
        env = dict(os.environ)
        env.update(u.get("env", {}))
        logf = open(self.log_dir / f"{name}.log", "ab", buffering=0)  # noqa: SIM115
        logf.write(f"\n=== start {time.strftime('%H:%M:%S')} ===\n".encode())
        p = subprocess.Popen(u["argv"], cwd=u.get("cwd"), env=env,
                             stdout=logf, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.procs[name] = p
        self._pidfile(name).write_text(str(p.pid))
        # A start that died is an ERROR with the evidence attached, not an ok.
        deadline = time.monotonic() + self._SURVIVE_S
        while time.monotonic() < deadline:
            if p.poll() is not None:
                tail = self.tail(name, 12).get("lines", [])
                self._pidfile(name).unlink(missing_ok=True)
                return {"status": "error",
                        "message": f"{name} exited immediately "
                                   f"(code {p.poll()})",
                        "log": tail,
                        **({"stopped": stopped} if stopped else {})}
            time.sleep(0.1)
        out = {"status": "ok", "pid": p.pid}
        if stopped:
            # Tell the operator WHY the sibling went down — a lidar row going
            # dark the moment slamlane starts must read as the designed handover,
            # not as the units fighting.
            out["stopped"] = stopped
            out["note"] = f"stopped {', '.join(stopped)} first (shared port)"
        return out

    def _stop(self, name: str, force: bool = False, _swap: bool = False) -> dict:
        p = self.procs.get(name)
        pid = p.pid if (p is not None and p.poll() is None) else self._owned_pid(name)
        if (pid is not None and self.units[name].get("guarded")
                and not force and not _swap):
            # a stop/restart of a GUARDED unit (the device) is refused while the
            # robot may be walking: a STACK-row click never tears it down under
            # a walk. Only a RUNNING unit is asked about, so a stopped device
            # restarts without asking the facade. `force` is the human saying
            # otherwise.
            refused = self._operator_guard(name, "stop")
            if refused:
                return refused
        external = False
        if pid is None and force:
            # Explicit opt-in to stopping a process we did NOT start. The
            # default stays "refuse", because the owner may be watching a
            # terminal — but refusing unconditionally leaves hand-launched and
            # pre-pidfile processes permanently unmanageable, which is how the
            # deck ends up showing a running unit it cannot touch. Forcing is a
            # decision, so it is a parameter, not a fallback.
            pid = self._external_pid(name)
            external = True
        if pid is None:
            # Drop any dead Popen too: a unit stopped on purpose (a button, or
            # a lidar<->slamlane handover) would otherwise keep its corpse in
            # self.procs, and status() would wear its exit code as a red
            # "exit 0" badge forever — a designed handover displayed as a crash. The exit
            # badge is reserved for children that died WITHOUT being asked.
            self.procs.pop(name, None)
            self._pidfile(name).unlink(missing_ok=True)
            return {"status": "ok", "note": "not running"}

        def _signal(sig: int) -> None:
            # THE KILL SCOPE IS THE WHOLE HAZARD. Group-kill is
            # right for OUR children: start_new_session gives each its own
            # session, so the group is exactly the unit and its pipeline. It
            # is WRONG for an adopted external pid: its group belongs to
            # whatever launched it — an orphaned tmux-pane group, a shell, a
            # RECYCLED pgid now led by someone else entirely. killpg on an
            # adopted stream orphan can take down the Thor's whole tmux server,
            # and with it the human-launched SONIC session — the one process
            # this file's own docstring promises never to touch. The robot
            # then loses its whole-body controller while standing.
            #
            # So: externals get exactly ONE process signalled, and no group is
            # ever signalled that this supervisor is itself a member of — that
            # second rule is cheap and absolute, and it holds even if the
            # ownership bookkeeping above is ever wrong.
            if external:
                os.kill(pid, sig)
                return
            pgid = os.getpgid(pid)
            if pgid == os.getpgid(0):
                raise RuntimeError(
                    f"unit '{name}' pid {pid} shares the supervisor's own "
                    f"process group — refusing to signal it")
            os.killpg(pgid, sig)

        # SIGINT first: these are Python servers with cleanup to do (the facade
        # unlinks its ipc socket, the model frees the GPU). SIGKILL only if it
        # will not go, and never as the first move.
        try:
            _signal(signal.SIGINT)
        except ProcessLookupError:
            self.procs.pop(name, None)
            self._pidfile(name).unlink(missing_ok=True)
            return {"status": "ok", "note": "gone"}
        except RuntimeError as e:
            return {"status": "error", "message": str(e)}
        # Per-unit grace, because 5 s is wrong for the drive link. Its SIGINT
        # handler cancels the job, tells SONIC to stop, sleeps 0.5 s, then
        # unloads SONIC with a 5 s timeout — so the clean path can need ~5.5 s
        # and a flat 5 s deadline SIGKILLs it mid-unload, which is the single
        # worst moment to lose the process that is telling the robot to stop.
        grace = float(self.units[name].get("stop_grace_s", 5.0))
        for _ in range(int(grace / 0.1)):
            try:
                os.kill(pid, 0)
            except OSError:
                self.procs.pop(name, None)
                self._pidfile(name).unlink(missing_ok=True)
                return {"status": "ok"}
            time.sleep(0.1)
        try:
            _signal(signal.SIGKILL)
        except (ProcessLookupError, RuntimeError):
            pass
        self.procs.pop(name, None)
        self._pidfile(name).unlink(missing_ok=True)
        return {"status": "ok", "note": f"killed after {grace:g}s"}

    def tail(self, name: str, n: int = 40) -> dict:
        f = self.log_dir / f"{name}.log"
        if not f.exists():
            # An EXTERNAL process has no log here and never will: its output
            # goes to whichever terminal launched it. An empty list is
            # indistinguishable from "running quietly", so a healthy green
            # unit would look like it had lost its logs. Say which it is.
            st = self.status().get(name) or {}
            if st.get("external"):
                note = ("started outside the supervisor, so its output goes to "
                        "the terminal that launched it. Restart it from this "
                        "panel to capture logs here.")
            elif st.get("running"):
                note = "running, but no log file yet — it has not written output."
            else:
                note = "never started by this supervisor, so there is no log."
            return {"status": "ok", "lines": [], "note": note}
        data = f.read_bytes()[-20000:].decode(errors="replace").splitlines()
        return {"status": "ok", "lines": data[-n:]}

    #: Host load, sampled cheaply. CPU comes from /proc/stat deltas between
    #: status polls; RAM from /proc/meminfo (unified memory on the Jetson, so
    #: it covers the GPU too); GPU utilization from nvidia-smi ON A
    #: BACKGROUND THREAD — it takes ~1 s, and this REP loop is single
    #: threaded, so calling it inline would stall every deck poll.
    _LOAD: dict = {"prev": None, "gpu": None}

    @classmethod
    def _cpu_pct(cls) -> float | None:
        try:
            with open("/proc/stat") as f:
                v = [int(x) for x in f.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle, total = v[3] + v[4], sum(v)
        prev = cls._LOAD["prev"]
        cls._LOAD["prev"] = (idle, total)
        if not prev or total <= prev[1]:
            return None
        return round(100.0 * (1 - (idle - prev[0]) / (total - prev[1])), 1)

    @classmethod
    def _start_gpu_poll(cls) -> None:
        import threading

        def loop() -> None:
            while True:
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10).stdout
                    line = out.strip().splitlines()
                    cls._LOAD["gpu"] = float(line[0]) if line else None
                except Exception:  # noqa: BLE001
                    cls._LOAD["gpu"] = None
                time.sleep(5)
        threading.Thread(target=loop, daemon=True).start()

    @staticmethod
    def host_info() -> dict:
        """Thor-host facts the deck surfaces: temperature, CPU, GPU and memory,
        read from /sys and /proc — no shelling out on a status poll."""
        # Thor thermals: hottest zone + name (tegra zones: cpu/gpu/tj/...)
        hot, hot_zone = None, None
        try:
            for z in Path("/sys/class/thermal").glob("thermal_zone*"):
                try:
                    t = int((z / "temp").read_text().strip()) / 1000.0
                    name = (z / "type").read_text().strip()
                except (OSError, ValueError):
                    continue
                if -20 < t < 150 and (hot is None or t > hot):
                    hot, hot_zone = round(t, 1), name
        except OSError:
            pass
        mem_used = mem_total = None
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    info[k] = float(v.split()[0]) / 1048576.0     # kB -> GiB
            mem_total = round(info.get("MemTotal", 0), 1)
            mem_used = round(mem_total - info.get("MemAvailable", 0), 1)
        except (OSError, ValueError, IndexError):
            pass
        return {"temp_c": hot, "temp_zone": hot_zone,
                "cpu_pct": Supervisor._cpu_pct(),
                "gpu_pct": Supervisor._LOAD["gpu"],
                "mem_used_gb": mem_used, "mem_total_gb": mem_total}

    def handle(self, req: dict) -> dict:
        action = str(req.get("action", ""))
        if action in ("ping", "status"):
            return {"status": "ok", "units": self.status(),
                    "host": self.host_info()}
        name = str(req.get("unit", ""))
        if name not in self.units:
            # The allowlist IS the security model; say so rather than hinting.
            return {"status": "error",
                    "message": f"unknown unit {name!r}; allowed: "
                               f"{sorted(self.units)}"}
        if action == "start":
            return {**self._start(name), "units": self.status()}
        if action == "stop":
            return {**self._stop(name, bool(req.get("force"))),
                    "units": self.status()}
        if action == "restart":
            st = self._stop(name, bool(req.get("force")))
            if st.get("status") == "error":
                return {**st, "units": self.status()}
            return {**self._start(name), "units": self.status()}
        if action == "tail":
            return self.tail(name, int(req.get("lines", 40)))
        return {"status": "error", "message": f"unknown action {action!r}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5564)
    ap.add_argument("--log-dir", default="/tmp/asena-stack")
    a = ap.parse_args()

    sup = Supervisor(Path(a.log_dir))
    Supervisor._start_gpu_poll()   # noqa: SLF001 — own class, own thread
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://0.0.0.0:{a.port}")
    print(f"[stack] REP :{a.port}  units: {sorted(sup.units)}", flush=True)
    print("[stack] SONIC is NOT a unit — it stays human-launched (e-stop)",
          flush=True)
    print("[stack] drive units start DISARMED; 'drive' refuses motion outright",
          flush=True)
    while True:
        try:
            req = sock.recv_json()
        except Exception:                       # noqa: BLE001 — bad frame
            continue
        try:
            rep = sup.handle(req if isinstance(req, dict) else {})
        except Exception as e:                  # noqa: BLE001 — never die
            rep = {"status": "error", "message": repr(e)}
        sock.send_json(json.loads(json.dumps(rep, default=str)))


if __name__ == "__main__":
    raise SystemExit(main())
