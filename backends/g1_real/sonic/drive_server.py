"""G1 drive server — the safety authority between the web UI / agent and SONIC.

Runs ON the robot's Jetson (ZMQ REP, default tcp://0.0.0.0:5562). Translates
delta x/y/theta and velocity commands into SONIC planner frames, closed-loop on
the firmware's DDS odometry. The acceptance contract is
`move_delta {dx, dy, dtheta_deg}` — a body-frame delta.

Safety model (all layers independent):
- Server starts DISARMED; `arm` only works when launched with --allow-motion.
- Hard clamps: speed <= SPEED_MAX (SLOW_WALK band), per-command distance/rotation
  budgets, per-job timeout. SONIC applies NO clamps on the ZMQ path — we are it.
- Deadman chain: UI/agent must keep polling (any request is a heartbeat); silence
  aborts the job -> IDLE frames. Our own crash/silence trips SONIC's built-in 1 s
  staleness -> balance-stand. Keyboard 'O' in the SONIC terminal remains the
  human layer outside this process (the wireless remote's X / Select reach the
  drive over DDS: _remote_estop).
- `stop` is always accepted, never queued: REP handlers never block (motion runs
  in the executor thread; commands return immediately and are polled via status).

Launch: the supervisor's `drive` / `drive_motion` units (`just groot-up`), or by
hand `just groot-drive --allow-motion`.
SONIC itself is launched separately BY A HUMAN (keeps keyboard 'O' live):
  see backends/g1_real/SONIC_NATIVE.md (the native deploy_backup build).
"""

import argparse
import hmac
import json
import math
import os
import re
import signal
import subprocess
import threading
import time

import sonic_wire as wire
import zmq

# Capability-token boundary: without it this REP accepts arm/move from any
# LAN client once the server runs with --allow-motion, so code in the agent's
# workspace could drive the robot directly. Escalation verbs need the
# human-held token; every stop/read/speech verb stays open to every caller,
# always. No token file configured = gating disabled (sim/dev).
DRIVE_TOKEN_REQUIRED = frozenset({
    "arm", "move_delta", "move_forward", "turn_by", "set_velocity",
    "follow_path", "set_gait", "set_tunables", "sonic_load", "sonic_start",
    "upper_body_traj", "upper_body_release",   # arm motion
    "gripper",                                  # every jaw motion; gripper_release is open
})
#: the gripper service's token-gated verbs the drive forwards, and their parameters
GRIPPER_VERBS = frozenset({"home", "calibrate", "open", "close", "reset"})
GRIPPER_PARAMS = ("width_mm", "hold_nm", "expect_width_mm", "confirm_clear", "w_stroke_mm")


def gripper_links(sides: str, token: str | None) -> dict:
    """{side: GripperLink} for `--grippers right[,left]`, each started."""
    import sys as _sys
    from pathlib import Path as _Path

    gdir = str(_Path(__file__).resolve().parent.parent / "grippers")
    if gdir not in _sys.path:
        _sys.path.insert(0, gdir)
    from link import GripperLink

    out = {}
    for side in [x.strip() for x in (sides or "").split(",") if x.strip()]:
        if side not in ("right", "left"):
            raise SystemExit(f"[drive] --grippers: unknown side {side!r}")
        out[side] = GripperLink(side, token=token)
        out[side].start()
    return out


def check_drive_auth(action: str, p: dict | None, token: str | None
                     ) -> dict | None:
    """None = allowed; dict = structured auth refusal. Pops p['token'] so
    the secret never reaches the handlers or the logs."""
    supplied = str((p or {}).pop("token", "") or "")
    if not token or action not in DRIVE_TOKEN_REQUIRED:
        return None
    if supplied and hmac.compare_digest(supplied, token):
        return None
    return {"status": "error", "error": "auth",
            "message": f"arming token required for '{action}' — stops, "
                       "reads and speech stay open"}

# ---- hard limits (this server is the only clamp on the SONIC ZMQ path) --------
# These are the REAL-robot defaults; a profile file (profiles/{real,sim}.json,
# --profile) overrides them at startup so sim-tuned values and hardware-measured
# values live in versioned configs with an identical structure — the servo logic
# below never knows which world it is in.
SPEED_MAX = 0.35         # m/s — low half of SLOW_WALK's 0.1–0.8 band
SPEED_NEAR = 0.25        # m/s below SPEED_FAR_DIST_M — measured floor: 0.15 barely moves
SPEED_FAR_DIST_M = 0.5   # remaining distance above which SPEED_MAX is used
SPEED_MIN = 0.12         # just above the SLOW_WALK band floor
DELTA_MAX_M = 2.0        # per-command translation budget
DTHETA_MAX_DEG = 180.0   # per-command rotation budget
JOB_TIMEOUT_S = 25.0     # hard per-job ceiling
SETVEL_MAX_S = 2.0       # set_velocity auto-expires
ARRIVE_TOL_M = 0.10
YAW_TOL_DEG = 4.0
STALL_S = 4.0            # no progress for this long -> abort
STALL_GRACE_S = 3.0      # gait spin-up allowance before the stall detector arms
                         # (short commands otherwise stall out before the first step)
HEARTBEAT_TIMEOUT_S = 3.0
PUB_HZ = 10.0
FACE_TRAVEL_MIN_M = 0.5  # walk facing travel direction beyond this distance
T_BRAKE_S = 0.6          # momentum lead: stop commanding this early (times speed)
SETTLE_V = 0.05          # m/s — "physically stopped" threshold
SETTLE_VYAW = 0.10       # rad/s
SETTLE_MAX_S = 2.0       # settle-phase ceiling
MAX_CORRECTIONS = 3      # walk<->rotate refinement iterations per job
PATH_LOOKAHEAD_M = 0.40  # follow_path: pure-pursuit carrot distance along the polyline
PATH_TIMEOUT_S = 45.0    # follow_path: per-job ceiling (paths are longer than deltas)
PATH_MAX_WAYPOINTS = 16  # follow_path: per-command waypoint budget
PATH_MAX_LEN_M = 6.0     # follow_path: per-command path-length budget

# ---- SONIC anchor-drift auto-calibration -------------------------------------
# SONIC realizes movement/facing in ITS anchor frame (heading captured inside
# the deploy binary at planner start) and its internal heading estimate DRIFTS
# from odometry as walked distance accumulates (~20 deg after a few tens of
# meters, measured in simulation). A stale anchor shows up as crab-walk
# cross-track during chase and as a constant facing offset the rotate phase can
# never close (commanding through the wrong frame has an irreducible bias).
# Fix: estimate the offset online — intended vs realized direction — and apply
# it in the planner-frame transform (effective anchor = anchor_yaw - anchor_err).
# Re-sending command{start} mid-session does NOT re-anchor the binary (verified
# on the robot: it ignores it) — online estimation is the only seamless option.
ANCHOR_CAL_GAIN_MOVE = 0.03   # per 10 Hz tick, walking: velocity-direction signal
ANCHOR_CAL_GAIN_FACE = 0.05   # per tick at rotate equilibrium: direct offset signal
ANCHOR_ERR_MAX = math.radians(45.0)

# ---- gait mode (set_gait) -----------------------------------------------------
# Motion frames default to MODE_SLOW_WALK (all our tuning/battery coverage lives
# there). WALK mode is selectable per session for the fast-traversal regime: used
# ONLY while far from the goal — the approach (< SPEED_FAR_DIST_M + brake lead),
# braking and rotation always fall back to SLOW_WALK so the precision servo stays
# in its tested band. WALK speed hard-clamped to [0.8, 1.5] m/s (band floor..
# conservative top; SONIC itself does NOT clamp on the ZMQ path).
GAIT_MODE = wire.MODE_SLOW_WALK
GAIT_WALK_SPEED = 0.9
WALK_SPEED_MIN, WALK_SPEED_MAX = 0.8, 1.5
# Rotate-equilibrium evidence must be GATED: during a turn's gait spin-up the
# base is momentarily still while the "error" is the full remaining rotation —
# integrating that inflates anchor_err by roughly the turn magnitude. Measured
# on hardware: a string of pure turns ran the estimate to +34 deg
# and the worst 45-deg turn missed by 27 deg. Only trust "face" evidence once
# the SAME facing target has been commanded long enough for SONIC to have
# realized it AND the base has been continuously still — then the residual is
# the true anchor error (SONIC believes it has arrived; odometry disagrees).
FACE_CAL_WARMUP_S = 3.0   # same facing target commanded at least this long
                          # (>= STALL_GRACE_S: clears the slowest gait spin-up)
FACE_CAL_STILL_S = 0.5    # continuous |yaw_speed| < threshold at least this long

# The binary captures its zero-yaw reference on the control tick AFTER it
# receives command{start}. Commanding facing before that capture completes makes
# the planner interpret the vector against the OLD reference and ROTATE THE
# ROBOT — nav_eval's _init_planner (run_nav_real_manual.py:546) calls this out
# explicitly and sleeps 0.5 s before its first facing command. sonic_start waits
# the same before it returns, so the next move_delta cannot stream facing into
# the capture. Matches the reference; raise it if starts still look off.
START_SETTLE_S = 0.5


def apply_profile(name_or_path: str) -> dict:
    """Load a tunables profile (JSON) and override the module constants above.

    `name_or_path` is either a name under profiles/ ("real", "sim") or a path.
    Only keys matching an existing UPPERCASE constant are applied — a typo'd key
    is a hard error, not a silent no-op. Returns the applied dict for logging.
    """
    import json
    path = name_or_path
    if os.path.sep not in name_or_path and not name_or_path.endswith(".json"):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "profiles", f"{name_or_path}.json")
    with open(path) as f:
        prof = json.load(f)
    g = globals()
    applied = {}
    for k, v in prof.items():
        if k.startswith("_"):
            continue
        if k not in g or not k.isupper():
            raise KeyError(f"profile key '{k}' is not a known tunable")
        g[k] = type(g[k])(v)
        applied[k] = g[k]
    return {"world": prof.get("_world", "?"), "path": path, "applied": applied}


# Runtime-tunable keys (set_tunables) with HARD bounds the API clamps to —
# a tuner may sweep inside these, never outside. Keys absent here
# (budgets, deadman, PUB_HZ,...) are startup-profile-only by design.
TUNE_LIMITS = {
    "SPEED_MAX": (0.10, 0.50),          # SLOW_WALK band, conservative top
    "SPEED_NEAR": (0.10, 0.50),
    "SPEED_MIN": (0.05, 0.30),
    "SPEED_FAR_DIST_M": (0.10, 2.00),
    "T_BRAKE_S": (0.00, 1.50),
    "ARRIVE_TOL_M": (0.05, 0.30),
    "YAW_TOL_DEG": (2.0, 10.0),
    "SETTLE_V": (0.02, 0.15),
    "SETTLE_VYAW": (0.05, 0.30),
    "SETTLE_MAX_S": (0.5, 4.0),
    "MAX_CORRECTIONS": (0, 5),
    "PATH_LOOKAHEAD_M": (0.15, 1.00),
    "UB_KEEP_MAX_S": (0.0, 30.0),       # the keep window's CEILING: a tuner lowers it
                                        # between holds, never mid-job; the window itself is
                                        # the facade's STAGE_KEEP_S request, clamped to this
}


#: the robot's workspace root (the piper binary and voices live under it)
ASENA_HOME = os.environ.get("ASENA_HOME") or "/home/unitree/asena"


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(v: tuple[float, float], a: float) -> tuple[float, float]:
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


# NOTE on upper body: the module default does not send upper_body_position — it
# takes over arm control (zmq_manager.hpp:259 sets has_upper_body_control_ purely
# from its presence) and freezes the natural planner-generated walk swing. Without
# it the planner motion drives the whole body, arms included. "Dance arms" come
# from the deploy's token-state fallback, a separate failure.
#
# The reference navigation stack (nav_eval) does the OPPOSITE:
# run_nav_real_manual.py:699 sends a fixed arms-down pose on every WALK command.
# The no-upper-body default is tuned on the `main` binary and the reference is
# validated on deploy_backup, so on this build parity is worth testing.
# SEND_UPPER_BODY enables parity (profiles/real.json sets it); profiles can flip
# it without a code change.
SEND_UPPER_BODY = False

#: nav_eval's UPPER_BODY_DEFAULT verbatim (zmq_vel_streamer.py:73), in its
#: UPPER_BODY_JOINT_ORDER:
#:   waist yaw/roll/pitch, shoulder pitch L/R, shoulder roll L/R,
#:   shoulder yaw L/R, elbow L/R, wrist roll L/R, wrist pitch L/R, wrist yaw L/R
UPPER_BODY_POSE = (
    0.0, 0.0, 0.0,
    0.2, 0.2,
    0.2, -0.2,
    0.0, 0.0,
    0.9, 0.9,      # elbow straight downwards
    0.0, 0.0,
    0.0, 0.0,
    0.0, 0.0,
)


#: Hold the pinned pose across IDLE frames too?
#:
#: DEFAULT FALSE — matching nav_eval exactly. It sends upper_body ONLY from its
#: WALK branch (run_nav_real_manual.py:697); the rot branch (:728) and the
#: idle/hold branch (:672) send none, which RELEASES upper-body control and lets
#: the planner move the torso and arms. That release is what makes their demo
#: look alive: waist_yaw/roll/pitch are pinned to 0 while walking, and free the
#: rest of the time.
#:
#: TRUE stops an arm-wave seen on hardware, but it over-corrects: it is
#: stricter than BOTH references — locked always, where they are locked only
#: while walking (the torso then never moves).
#:
#: Set True only if the release produces the deploy's token-state fallback
#: (a reference dance clip) rather than natural planner motion. That is a
#: DIFFERENT failure from "the arms move", and worth telling apart before
#: reaching for this.
#:
#: Note this composes with ROTATE_MODE: with ROTATE_MODE=0 (IDLE, the default),
#: rotate frames are MODE_IDLE and therefore also release — exactly as nav_eval
#: does. The two settings together give branch-for-branch parity.
UPPER_BODY_ON_IDLE = False

#: Locomotion mode for TURN-IN-PLACE (zero movement vector, changing facing).
#:
#: nav_eval's rot branch (run_nav_real_manual.py:728) sends **MODE_IDLE** with
#: movement=zeros and a rotating facing — "turn on the spot". MODE_SLOW_WALK
#: with a zero movement vector asks the planner to WALK while re-facing, the
#: likely source of the stepping-in-place seen on hardware. Set to 0 (IDLE)
#: for parity (the profiles do); 1 (SLOW_WALK) walks while re-facing.
#: Profile-overridable so both are testable.
ROTATE_MODE = wire.MODE_SLOW_WALK


#: A HELD upper-body pose (the coding agent's arm motion): set by an upper_body_traj job that asked to hold its
#: final pose, consumed by every frame any job sends until released (upper_body_release, stop), HALT
#: or KILL. This is what lets the robot walk through a door with its arms tucked. Module-level
#: because jobs build frames without a server reference; one drive server per process.
#: The pose is tracked only while frames stream. Between jobs the executor goes silent and SONIC's
#: 1 s staleness watchdog relaxes the arms to its own idle (measured on the rope: the tuck relaxes
#: at +4.3 s). Nothing streams the hold between jobs: the next job's frames re-tuck the arms,
#: slewed from the measured joints (_slew_ub). A KEEPING arm job (UB_KEEP_MAX_S) is
#: not a gap: it is the play's own stream, extended for a bounded window.
UB_HOLD: dict = {"pose": None}
#: the last upper-body vector actually sent, and when: every vector any job sends is slewed
#: against it (UB_SLEW_RAD_S), so a released hold or a new job never snaps the arms. Silence and
#: frames without an upper body clear it (SONIC then owns the arms); the next vector is slewed from
#: the MEASURED joints instead, so a re-tuck after a gap ramps rather than jumping in one frame.
UB_SENT: dict = {"pose": None, "t": None}
UB_SLEW_RAD_S = 2.5
#: rt/lowstate motor_state[:29] -> SONIC's 17 upper_body_position slots. The same map as
#: asena/device/upper_body.UB_FROM_BODY, which this process cannot import (a test pins them equal).
UB_FROM_BODY = (12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
#: a lowstate sample older than the slew's own step window cannot say where the arms are now
UB_SEED_MAX_AGE_S = 0.25
#: the lowstate reader the slew seeds from (DriveServer installs its remote monitor's snapshot)
UB_MEASURED: dict = {"read": None}
#: Without fresh measured joints a re-grab is DEFERRED on the robot: the frame carries no upper body
#: (SONIC keeps its own idle arms) and the next tick tries again. An arm job blocked longer than
#: UB_REGRAB_GRACE_S fails; a walk that should carry a held pose stands still meanwhile and is
#: aborted after the same grace. Only the simulator (--sim: no lowstate at all) sends unslewed.
UB_SEED_POLICY: dict = {"unslewed_fallback": False}
#: why the last re-grab was deferred, when it was logged, and since when a HELD pose is blocked
UB_REGRAB: dict = {"why": "", "last_log": 0.0, "hold_blocked_since": None}
UB_REGRAB_GRACE_S = 0.5
UB_REGRAB_LOG_EVERY_S = 2.0
#: SONIC's own resting upper body (SONIC order), MEASURED: the pose its native idle holds once no
#: upper body streams (asena/device/upper_body.SONIC_IDLE, which this process cannot import; a
#: test pins them equal)
SONIC_IDLE_UB = (
    -0.018,
    0.026,
    0.135,
    -0.026,
    0.004,
    0.272,
    -0.26,
    -0.554,
    0.539,
    1.04,
    1.063,
    -0.112,
    -0.336,
    -0.141,
    0.313,
    0.088,
    -0.131,
)
#: The gentle way home: the arms never jump directly to the idle/rest pose; they move back slowly,
#: also when the operator denies a pose or presses HALT or STOP. Whenever an arm
#: job leaves the arms out — its own end without a hold, a keep that expires, a release, a stop, a
#: HALT, the battery floor, a lost client — the drive streams the arms back to SONIC_IDLE_UB, eased
#: in and out, no joint faster than UB_RECOVER_RATE_RAD_S (unless the way is longer than UB_MAX_S
#: allows: recover_rows), and only then goes silent. Going silent
#: with the arms out let SONIC's 1 s staleness watchdog snap them to its idle in one motion,
#: through the desk. KILL is not softened: it cuts control.
UB_RECOVER_RATE_RAD_S = 0.35
UB_RECOVER_MIN_S = 2.0
UB_RECOVER_ROWS = 11
#: within this of SONIC_IDLE_UB on every joint the arms are home: nothing to stream
UB_RECOVER_HOME_RAD = 0.06


def recover_rows(start) -> list | None:
    """The rows of the gentle way home: from `start` (17 joints, SONIC order) to SONIC_IDLE_UB on a
    cosine ease, timed so the joint that moves most peaks at UB_RECOVER_RATE_RAD_S (a cosine's peak
    is pi/2 times its mean), at least UB_RECOVER_MIN_S. A way longer than UB_MAX_S would allow is
    cut to UB_MAX_S and peaks faster: pi/2 * far / UB_MAX_S, about 0.6 rad/s for the ~pi rad a
    joint can be from idle at most — still a fraction of SONIC's own relax. None when the arms
    are home already or `start` is not 17 finite numbers."""
    try:
        a = [float(v) for v in start]
    except (TypeError, ValueError):
        return None
    if len(a) != len(SONIC_IDLE_UB) or not all(math.isfinite(v) for v in a):
        return None
    d = [b - x for x, b in zip(a, SONIC_IDLE_UB)]
    far = max(abs(v) for v in d)
    if far < UB_RECOVER_HOME_RAD:
        return None
    dur = min(UB_MAX_S, max(UB_RECOVER_MIN_S, (math.pi / 2) * far / UB_RECOVER_RATE_RAD_S))
    rows = []
    for k in range(UB_RECOVER_ROWS):
        u = k / (UB_RECOVER_ROWS - 1)
        w = 0.5 - 0.5 * math.cos(math.pi * u)
        rows.append([round(dur * u, 4)] + [x + w * dv for x, dv in zip(a, d)])
    return rows


def measured_ub(body: dict | None, now_wall: float) -> tuple[list[float], float]:
    """The 17 measured upper-body joints (SONIC order) and the sample's age in seconds, from a
    lowstate body sample (remote.body_from_lowstate). Raises ValueError naming why it cannot."""
    if not body:
        raise ValueError("no lowstate body sample")
    q = body.get("q")
    if not isinstance(q, list) or len(q) != 29:
        raise ValueError(f"lowstate q has {len(q) if isinstance(q, list) else 'no'} joints, not 29")
    try:
        age = now_wall - float(body["t"])
        ub = [float(q[i]) for i in UB_FROM_BODY]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed lowstate sample: {exc!r}") from None
    if not all(math.isfinite(v) for v in ub):
        raise ValueError("lowstate upper-body joints are not finite")
    if not math.isfinite(age) or abs(age) > UB_SEED_MAX_AGE_S:
        raise ValueError(f"lowstate sample is {age:.2f} s old (max {UB_SEED_MAX_AGE_S} s)")
    return ub, max(age, 0.0)


def _ub_seed(now: float) -> tuple[list[float] | None, float | None, str]:
    """Where the arms ARE, as a slew reference (pose, monotonic time of the sample, ""), or
    (None, None, why) when the measured joints cannot say."""
    read = UB_MEASURED["read"]
    try:
        if read is None:
            raise ValueError("no lowstate reader installed")
        ub, age = measured_ub(read(), time.time())
    except Exception as exc:  # noqa: BLE001 — a bad sample defers the re-grab, it never raises
        return None, None, str(exc)
    return ub, now - age, ""


def _regrab_blocked(now: float, why: str) -> None:
    UB_REGRAB["why"] = why
    if now - UB_REGRAB["last_log"] >= UB_REGRAB_LOG_EVERY_S:
        UB_REGRAB["last_log"] = now
        print(f"[drive] upper-body re-grab DEFERRED (measured joints unavailable: {why}); "
              "SONIC keeps the arms until fresh joints arrive", flush=True)


def _slew_ub(ub: list | None) -> list | None:
    if ub is None:
        UB_SENT["pose"] = None
        UB_SENT["t"] = None
        UB_REGRAB["hold_blocked_since"] = None
        return None
    now = time.monotonic()
    prev, t_prev = UB_SENT["pose"], UB_SENT["t"]
    if prev is None:
        prev, t_prev, why = _ub_seed(now)
        if prev is None:
            if not UB_SEED_POLICY["unslewed_fallback"]:
                _regrab_blocked(now, why)
                return None
            print(f"[drive] upper-body re-grab NOT slewed (sim, measured joints unavailable: "
                  f"{why}); the first vector goes out as commanded", flush=True)
    if prev is not None and t_prev is not None and len(prev) == len(ub):
        step = UB_SLEW_RAD_S * min(max(now - t_prev, 1e-3), 0.25)
        ub = [p + max(-step, min(step, q - p)) for p, q in zip(prev, ub)]
    UB_SENT["pose"] = list(ub)
    UB_SENT["t"] = now
    return ub


def _frame(mode: int, movement: tuple, facing: tuple, speed: float = -1.0,
           upper_body: list | None = None) -> bytes:
    held = upper_body is None and UB_HOLD["pose"] is not None
    if upper_body is None:
        upper_body = UB_HOLD["pose"]
    ub = (upper_body if upper_body is not None else
          list(UPPER_BODY_POSE)
          if SEND_UPPER_BODY and (UPPER_BODY_ON_IDLE or mode != wire.MODE_IDLE)
          else None)
    sent = _slew_ub(ub)
    if held and sent is None:
        # the held pose (arms tucked through a door) could not be re-established: stand still
        # rather than walk with the arms down; the executor aborts the job after the grace
        if UB_REGRAB["hold_blocked_since"] is None:
            UB_REGRAB["hold_blocked_since"] = time.monotonic()
        mode, movement, speed = wire.MODE_IDLE, (0.0, 0.0, 0.0), -1.0
    else:
        UB_REGRAB["hold_blocked_since"] = None
    return wire.planner_frame(mode, movement, facing, speed=speed, upper_body=sent)


def _argv_port(cmd: str, default: int = 5562) -> int:
    """The --port a drive server was launched with (its REP; the default when absent)."""
    m = re.search(r"--port(?:=|\s+)(\d+)", cmd)
    return int(m.group(1)) if m else default


def cleanup_predecessors(keep_external_sonic: bool = False, port: int = 5562) -> None:
    """Kill stale drive servers OF THIS WORLD and orphaned SONIC deploys before we start.

    Orphans happen when a previous drive server died without unloading its child
    (the child lives in its own session by design, so e-stops stay insulated).
    Stale participants also spam every DDS reader with 'take sample' errors.

    Two worlds live on one Thor: the real drive on :5562 and the twin
    drive on :5662. A drive server is "stale" only if it holds OUR REP port; the
    other world's drive is left alone (without this check the two kill each
    other at every start).
    """
    me, parent = os.getpid(), os.getppid()
    out = subprocess.run(["pgrep", "-af", "drive_server.py|g1_deploy_onnx_ref"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid_s, _, cmd = line.partition(" ")
        pid = int(pid_s)
        if pid in (me, parent):
            continue
        is_sonic = "g1_deploy_onnx_ref" in cmd
        is_server = "drive_server.py" in cmd and "python" in cmd.split()[0]
        if is_sonic and keep_external_sonic:
            print(f"[drive] leaving external SONIC pid {pid} alone "
                  f"(--keep-external-sonic)", flush=True)
            continue
        if is_server and _argv_port(cmd) != int(port):
            print(f"[drive] leaving drive server pid {pid} alone (another world, "
                  f":{_argv_port(cmd)} — ours is :{port})", flush=True)
            continue
        if is_sonic or is_server:
            kind = "orphan SONIC" if is_sonic else "stale drive server"
            print(f"[drive] cleaning up {kind} pid {pid}", flush=True)
            try:
                os.kill(pid, signal.SIGINT)
                for _ in range(25):
                    time.sleep(0.2)
                    os.kill(pid, 0)  # raises when gone
                else:
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class SonicLink:
    """Owns the PUB the SONIC binary subscribes to, and its :5557 feedback SUB.

    Two wire protocols, selected by --wire (see the module docstring):

    legacy  one-shot frames of [topic][1280 B header][f32 fields]. The executor
            publishes one per 10 Hz tick and SILENCE between jobs is meaningful.
    thor    msgpack maps on the `command` topic, f64, which the binary re-reads
            every 50 Hz tick and acts on the NEWEST. A 10 Hz one-shot send is
            very likely never seen, so sticky state is held by a CommandStream
            whose own thread republishes at 50 Hz. The executor still updates at
            10 Hz; the stream fills the gaps.
    """

    def __init__(self, ctx: zmq.Context, pub_port: int, state_port: int,
                 codec: str = "legacy") -> None:
        self.codec = codec
        self.stream = None
        self.pub = None
        if codec == "thor":
            import thor_wire
            self.stream = thor_wire.CommandStream(port=pub_port)
            self.stream.start()
        else:
            self.pub = ctx.socket(zmq.PUB)
            self.pub.bind(f"tcp://0.0.0.0:{pub_port}")
        self._lock = threading.Lock()
        self.last_feedback_t: float | None = None   # g1_debug: control running
        self.last_any_t: float | None = None        # any topic: process alive
        self._state_raw: bytes | None = None        # newest g1_debug frame
        self._state_seq = 0
        threading.Thread(target=self._state_loop, args=(ctx, state_port),
                         daemon=True).start()

    def state_snapshot(self) -> tuple[int, dict] | None:
        """The newest decoded policy state as (seq, fields), or None.

        Decoded HERE, on demand (the body wire asks at ~20 Hz), not in the
        1 kHz-class state loop. Field names are build-dependent
        (thor_wire.py), so the fields are passed through as the binary names
        them; a frame that will not decode is reported as None."""
        raw, seq = self._state_raw, self._state_seq
        if raw is None:
            return None
        try:
            fields = policy_fields(wire.decode_state(raw))
        except Exception:  # noqa: BLE001 — a codec mismatch is not a drive fault
            return None
        return (seq, fields) if fields is not None else None

    def send(self, msg) -> None:
        """Publish a frame. legacy: bytes, sent once. thor: a dict, made sticky."""
        with self._lock:
            if self.stream is not None:
                self.stream.set(**msg)
            else:
                self.pub.send(msg)

    def silence(self) -> None:
        """Stop streaming entirely — the safe idle on BOTH protocols.

        SONIC's 1 s planner-staleness watchdog then drops into its native
        balance-stand. Never send stop=true for this: on the thor build that
        TERMINATES the controller (confirmed on hardware — "received stop=true;
        requesting input exit"), which cuts control and drops the robot.
        """
        with self._lock:
            if self.stream is not None:
                self.stream.clear()

    def _state_loop(self, ctx: zmq.Context, port: int) -> None:
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.subscribe(b"")     # ALL topics — see `alive` vs `connected` below
        sub.connect(f"tcp://127.0.0.1:{port}")
        while True:
            try:
                raw = sub.recv()
            except zmq.Again:
                continue
            now = time.monotonic()
            self.last_any_t = now
            # Before command{start},:5557 carries only a ~0.7 Hz `robot_config`
            # heartbeat; the per-tick `g1_debug` state appears once control
            # runs. Distinguishing them lets the UI say "SONIC is up but idle"
            # instead of "not loaded".
            if raw.startswith(wire.STATE_TOPIC):
                self.last_feedback_t = now
                self._state_raw = raw
                self._state_seq += 1

    @property
    def connected(self) -> bool:
        """Control is RUNNING (per-tick g1_debug within 1 s)."""
        return (self.last_feedback_t is not None
                and time.monotonic() - self.last_feedback_t < 1.0)

    @property
    def alive(self) -> bool:
        """The SONIC PROCESS is up, whether or not control has started.

        Window is 3 s because the pre-start heartbeat is only ~0.7 Hz — a 1 s
        window would flap.
        """
        return (self.last_any_t is not None
                and time.monotonic() - self.last_any_t < 3.0)


class MoveDeltaJob:
    """Odometry-closed servo for one body-frame (dx, dy, dtheta) command.

    Momentum-aware: the walk phase stops commanding a braking-lead early
    (tol/2 + v*T_BRAKE), then a settle phase waits for the robot to physically
    stop before re-measuring; residual error triggers correction iterations
    (up to MAX_CORRECTIONS) — this is what makes executed distance track the
    commanded delta instead of overshooting with gait momentum.
    """

    def __init__(self, odom: dict,
                 dx: float, dy: float, dtheta_rad: float,
                 enforce_yaw: bool = True) -> None:
        self.cal = None   # ("move", odom dir) | ("face", odom yaw) | None —
                          # intended realization, read by the executor's
                          # anchor-drift estimator after each tick
        self.commanded = {"dx": dx, "dy": dy,
                          "dtheta_deg": round(math.degrees(dtheta_rad), 1)}
        yaw0 = odom["yaw"]
        gx, gy = rot((dx, dy), yaw0)  # body delta -> odom frame
        self.target = (odom["position"][0] + gx, odom["position"][1] + gy)
        self.yaw_target = wrap(yaw0 + dtheta_rad)
        #: Whether to hold that heading with a rotate phase AFTER the walk.
        #:
        #: A TRANSLATION IS NOT A HEADING REQUEST. The navigation tools name a
        #: PLACE (a coordinate) and never an end yaw, so they send
        #: dtheta_deg = 0 meaning "just go there". Treating 0 as a commanded
        #: heading makes the robot, having drifted a few degrees during the
        #: walk, rotate back to it once stopped: it arrives, pauses, and turns
        #: slightly for no reason the operator can see. Only fire
        #: for a caller that actually asked to face somewhere.
        self.enforce_yaw = bool(enforce_yaw)
        self.start_pos = tuple(odom["position"][:2])
        self.t_start = time.monotonic()
        self.phase = "walk" if math.hypot(dx, dy) > ARRIVE_TOL_M else "rotate"
        self.iters = 0
        self._settle_t0 = 0.0
        self._hold_yaw: float | None = None
        self.result: dict | None = None
        self._best_err = math.inf
        self._t_progress = self.t_start

    def _finish(self, status: str, odom: dict) -> None:
        ex = self.target[0] - odom["position"][0]
        ey = self.target[1] - odom["position"][1]
        tx = odom["position"][0] - self.start_pos[0]
        ty = odom["position"][1] - self.start_pos[1]
        self.result = {
            "status": status,
            "err_m": round(math.hypot(ex, ey), 3),
            "err_yaw_deg": round(math.degrees(wrap(self.yaw_target - odom["yaw"])), 1),
            "traveled_m": round(math.hypot(tx, ty), 3),
            "commanded": self.commanded,
            "iters": self.iters,
            "elapsed_s": round(time.monotonic() - self.t_start, 2),
        }

    def _idle(self, odom: dict, anchor: float) -> bytes:
        # hold the facing constant while settling — a drifting facing target
        # forces a SONIC replan every tick, disturbing the stop clip
        yaw = self._hold_yaw if self._hold_yaw is not None else odom["yaw"]
        fc = rot((math.cos(yaw), math.sin(yaw)), -anchor)
        return _frame(wire.MODE_IDLE, (0.0, 0.0, 0.0), (fc[0], fc[1], 0.0))

    def tick(self, odom: dict, anchor: float) -> bytes | None:
        """Return the next planner frame, or None when the job has ended."""
        now = time.monotonic()
        self.cal = None
        if now - self.t_start > JOB_TIMEOUT_S:
            self._finish("timeout", odom)
            return None

        px, py = odom["position"][0], odom["position"][1]
        ex, ey = self.target[0] - px, self.target[1] - py
        dist = math.hypot(ex, ey)
        yaw_err = wrap(self.yaw_target - odom["yaw"])
        v = math.hypot(odom["velocity"][0], odom["velocity"][1])

        # stall detection only while actively commanding (settle is static by design)
        if self.phase in ("walk", "rotate"):
            err_total = dist + abs(yaw_err) * 0.5
            if err_total < self._best_err - 0.02:
                self._best_err, self._t_progress = err_total, now
            elif (now - self._t_progress > STALL_S
                  and now - self.t_start > STALL_S + STALL_GRACE_S):
                # inside the position tolerance this is an arrival the servo
                # couldn't improve on (e.g. residual yaw it can't close), not a
                # fault — report it as one (seen on the robot: "stall" at 0.095 m)
                self._finish("arrived" if dist <= ARRIVE_TOL_M else "stall", odom)
                return None

        if self.phase == "walk":
            brake_lead = ARRIVE_TOL_M * 0.5 + v * T_BRAKE_S
            if dist < max(ARRIVE_TOL_M * 0.5, brake_lead):
                self.phase, self._settle_t0 = "settle", now
                self._hold_yaw = odom["yaw"]
                return self._idle(odom, anchor)
            move_odom = (ex / dist, ey / dist)
            if dist > FACE_TRAVEL_MIN_M:
                face_odom = move_odom              # face where we walk
            else:
                face_odom = (math.cos(self.yaw_target), math.sin(self.yaw_target))
            # Discrete speed levels: SONIC replans on every speed change (each
            # replan = a fresh NN clip with its own ramp), so a continuously
            # varying speed churns clips and makes distance unpredictable.
            # SPEED_NEAR floor: measured on hardware, target_vel 0.15 barely
            # moves the robot (1-10 cm in 7 s) — precision comes from
            # brake+iterate, not from crawling.
            far = dist > SPEED_FAR_DIST_M
            if GAIT_MODE == wire.MODE_WALK and far:
                mode, speed = wire.MODE_WALK, GAIT_WALK_SPEED
            else:
                mode, speed = wire.MODE_SLOW_WALK, (SPEED_MAX if far else SPEED_NEAR)
            self.cal = ("move", math.atan2(move_odom[1], move_odom[0]))
            mv = rot(move_odom, -anchor)
            fc = rot(face_odom, -anchor)
            return _frame(mode, (mv[0], mv[1], 0.0),
                          (fc[0], fc[1], 0.0), speed=speed)

        if self.phase == "settle":
            moving = v > SETTLE_V or abs(odom["yaw_speed"]) > SETTLE_VYAW
            if moving and now - self._settle_t0 < SETTLE_MAX_S:
                return self._idle(odom, anchor)
            if dist > ARRIVE_TOL_M and self.iters < MAX_CORRECTIONS:
                self.iters += 1
                self.phase = "walk"
                self._best_err, self._t_progress = math.inf, now
                return self._idle(odom, anchor)
            if not self.enforce_yaw:
                # Arrived, and nobody asked which way to face. FollowPathJob
                # works the same way (its yaw_target is None unless a
                # waypoint carries one), so the two agree.
                self._finish("done", odom)
                return None
            self.phase = "rotate"

        if self.phase == "rotate":
            if abs(yaw_err) < math.radians(YAW_TOL_DEG):
                self.phase, self._settle_t0 = "settle_rot", now
                self._hold_yaw = self.yaw_target
                return self._idle(odom, anchor)
            self.cal = ("face", self.yaw_target)
            fc = rot((math.cos(self.yaw_target), math.sin(self.yaw_target)),
                     -anchor)
            return _frame(ROTATE_MODE, (0.0, 0.0, 0.0), (fc[0], fc[1], 0.0))

        if self.phase == "settle_rot":
            moving = v > SETTLE_V or abs(odom["yaw_speed"]) > SETTLE_VYAW
            if moving and now - self._settle_t0 < SETTLE_MAX_S:
                return self._idle(odom, anchor)
            # rotation can drift the base — one more correction pass if needed
            if dist > ARRIVE_TOL_M and self.iters < MAX_CORRECTIONS:
                self.iters += 1
                self.phase = "walk"
                self._best_err, self._t_progress = math.inf, now
                return self._idle(odom, anchor)
            self._finish("arrived", odom)
            return None
        return None


class FollowPathJob:
    """Streaming waypoint chaser — the receding-horizon executor for chunked
    trajectories (N waypoints per chunk).

    Contrast with MoveDeltaJob: no per-waypoint arrival, no settle pauses, no
    correction iterations — the robot chases a pure-pursuit carrot sliding along
    the polyline at PATH_LOOKAHEAD_M and only brakes at the FINAL waypoint. A new
    follow_path command may SPLICE over an active one (handle() special-case):
    the fresh chunk supersedes the remainder mid-stride, which is what keeps
    walking continuous while the next chunk is being computed.

    Waypoints arrive in the body frame of an anchor pose (the odom pose at
    observation capture — staleness correction) and are converted to odom-frame
    points at accept time; entry uses skip-behind (monotonic arc progress), so a
    chunk planned from a pose the robot has already passed splices cleanly.

    Yaw: a waypoint may carry a third element yaw_deg — desired heading AT that
    waypoint, relative to the anchor heading, positive = LEFT (= CCW, the
    standard sign). Facing during the chase stays travel-direction; only the
    LAST commanded yaw is enforced, via a rotate+settle phase at path end: the
    one yaw is the heading at the goal.
    """

    def __init__(self, odom: dict,
                 pts: list[tuple[float, float]], tag: str = "",
                 yaw_target: float | None = None) -> None:
        self.cal = None                    # anchor-drift signal (see MoveDeltaJob)
        self.yaws = None                   # odom-frame yaw per waypoint (viz only)
        self.pts = pts                     # odom frame, len >= 1
        self.cum = [0.0]                   # cumulative arc length per vertex
        for i in range(1, len(pts)):
            self.cum.append(self.cum[-1] + math.dist(pts[i - 1], pts[i]))
        self.length = self.cum[-1]
        self.tag = tag
        self.yaw_target = yaw_target       # odom-frame absolute, or None
        self.t_start = time.monotonic()
        self.start_pos = tuple(odom["position"][:2])
        self.s = 0.0                       # arc progress (monotonic — skip-behind)
        self.phase = "chase"
        #: Travel direction latched once the endpoint is within the lookahead
        #: — see the freeze in step(). None while the robot still follows the path.
        self._approach_dir: tuple[float, float] | None = None
        self._settle_t0 = 0.0
        self._hold_yaw: float | None = None
        self.result: dict | None = None
        self._best_rem = math.inf
        self._t_progress = self.t_start
        self._ct_max = 0.0                 # cross-track error stats
        self._ct_sum = 0.0
        self._ct_n = 0

    def _point_at(self, s: float) -> tuple[float, float]:
        s = min(max(s, 0.0), self.length)
        for i in range(1, len(self.pts)):
            if s <= self.cum[i] or i == len(self.pts) - 1:
                seg = self.cum[i] - self.cum[i - 1]
                t = 0.0 if seg < 1e-9 else (s - self.cum[i - 1]) / seg
                ax, ay = self.pts[i - 1]
                bx, by = self.pts[i]
                return (ax + (bx - ax) * t, ay + (by - ay) * t)
        return self.pts[-1]

    def _project(self, px: float, py: float) -> tuple[float, float]:
        """Nearest point on the polyline at-or-ahead of current progress.
        Returns (arc position, cross-track distance)."""
        best_s, best_d = self.s, math.inf
        for i in range(1, len(self.pts)):
            if self.cum[i] < self.s - PATH_LOOKAHEAD_M:
                continue  # segment fully behind current progress
            ax, ay = self.pts[i - 1]
            bx, by = self.pts[i]
            vx, vy = bx - ax, by - ay
            seg2 = vx * vx + vy * vy
            t = 0.0 if seg2 < 1e-12 else max(0.0, min(
                1.0, ((px - ax) * vx + (py - ay) * vy) / seg2))
            cx, cy = ax + vx * t, ay + vy * t
            d = math.hypot(px - cx, py - cy)
            s_cand = self.cum[i - 1] + math.sqrt(seg2) * t
            if d < best_d - 1e-9 and s_cand >= self.s - PATH_LOOKAHEAD_M:
                best_d, best_s = d, s_cand
        return (max(self.s, best_s), best_d)

    def _finish(self, status: str, odom: dict) -> None:
        px, py = odom["position"][0], odom["position"][1]
        tx = px - self.start_pos[0]
        ty = py - self.start_pos[1]
        self.result = {
            "status": status,
            "final_err_m": round(math.hypot(self.pts[-1][0] - px,
                                            self.pts[-1][1] - py), 3),
            **({"err_yaw_deg": round(math.degrees(
                wrap(self.yaw_target - odom["yaw"])), 1)}
               if self.yaw_target is not None else {}),
            "cross_track_max_m": round(self._ct_max, 3),
            "cross_track_mean_m": round(self._ct_sum / max(self._ct_n, 1), 3),
            "path_len_m": round(self.length, 3),
            "progress_m": round(self.s, 3),
            "traveled_m": round(math.hypot(tx, ty), 3),
            "elapsed_s": round(time.monotonic() - self.t_start, 2),
            "tag": self.tag,
        }

    def _idle(self, odom: dict, anchor: float) -> bytes:
        yaw = self._hold_yaw if self._hold_yaw is not None else odom["yaw"]
        fc = rot((math.cos(yaw), math.sin(yaw)), -anchor)
        return _frame(wire.MODE_IDLE, (0.0, 0.0, 0.0), (fc[0], fc[1], 0.0))

    def tick(self, odom: dict, anchor: float) -> bytes | None:
        now = time.monotonic()
        self.cal = None
        if now - self.t_start > PATH_TIMEOUT_S:
            self._finish("timeout", odom)
            return None

        px, py = odom["position"][0], odom["position"][1]
        v = math.hypot(odom["velocity"][0], odom["velocity"][1])
        self.s, ct = self._project(px, py)
        if self.s > 1e-6:  # on the path — before entry, ct is just entry distance
            self._ct_max = max(self._ct_max, ct)
            self._ct_sum += ct
            self._ct_n += 1
        end_dist = math.hypot(self.pts[-1][0] - px, self.pts[-1][1] - py)
        remaining = (self.length - self.s) + ct
        yaw_err = (wrap(self.yaw_target - odom["yaw"])
                   if self.yaw_target is not None else 0.0)

        if self.phase in ("chase", "rotate"):
            err_total = remaining + abs(yaw_err) * 0.5
            if err_total < self._best_rem - 0.02:
                self._best_rem, self._t_progress = err_total, now
            elif (now - self._t_progress > STALL_S
                  and now - self.t_start > STALL_S + STALL_GRACE_S):
                # at the endpoint within tolerance = done, not a fault
                self._finish("done" if end_dist <= ARRIVE_TOL_M else "stall", odom)
                return None

        if self.phase == "chase":
            brake_lead = ARRIVE_TOL_M * 0.5 + v * T_BRAKE_S
            if (end_dist < max(ARRIVE_TOL_M * 0.5, brake_lead)
                    and self.s > self.length - PATH_LOOKAHEAD_M):
                self.phase, self._settle_t0 = "settle", now
                self._hold_yaw = odom["yaw"]
                return self._idle(odom, anchor)
            carrot = self._point_at(self.s + PATH_LOOKAHEAD_M)
            dxc, dyc = carrot[0] - px, carrot[1] - py
            d = math.hypot(dxc, dyc)
            if d < 0.02:  # carrot degenerate (clamped to end underfoot)
                dxc, dyc = self.pts[-1][0] - px, self.pts[-1][1] - py
                d = math.hypot(dxc, dyc) or 1.0
            move_odom = (dxc / d, dyc / d)
            # FREEZE THE FACING ON APPROACH. Facing is travel direction, and
            # travel direction is the bearing to a carrot that has clamped to
            # the path's end — so as the remaining distance goes to zero, that
            # bearing stops being about the path and becomes dominated by
            # centimetres of cross-track error. The robot walks a visibly
            # straight line and then, in the last 20 cm, swings a few degrees
            # and stops: the "smooth, then a weird little turn at the goal"
            # this freeze prevents. Past the lookahead point there is no path following left
            # to do anyway — the carrot cannot move further along the path.
            if remaining <= PATH_LOOKAHEAD_M:
                if self._approach_dir is None:
                    self._approach_dir = move_odom
                move_odom = self._approach_dir
            else:
                self._approach_dir = None
            far = remaining > SPEED_FAR_DIST_M
            if GAIT_MODE == wire.MODE_WALK and far:
                mode, speed = wire.MODE_WALK, GAIT_WALK_SPEED
            else:
                mode, speed = wire.MODE_SLOW_WALK, (SPEED_MAX if far else SPEED_NEAR)
            self.cal = ("move", math.atan2(move_odom[1], move_odom[0]))
            mv = rot(move_odom, -anchor)
            fc = mv  # face along travel — heading is owned by the next chunk
            return _frame(mode, (mv[0], mv[1], 0.0),
                          (fc[0], fc[1], 0.0), speed=speed)

        if self.phase == "settle":
            moving = v > SETTLE_V or abs(odom["yaw_speed"]) > SETTLE_VYAW
            if moving and now - self._settle_t0 < SETTLE_MAX_S:
                return self._idle(odom, anchor)
            if (self.yaw_target is not None
                    and abs(yaw_err) > math.radians(YAW_TOL_DEG)):
                self.phase = "rotate"
                self._best_rem, self._t_progress = math.inf, now
            else:
                self._finish("done", odom)
                return None

        if self.phase == "rotate":  # commanded final heading (the yaw AT the goal)
            if abs(yaw_err) < math.radians(YAW_TOL_DEG):
                if v < SETTLE_V and abs(odom["yaw_speed"]) < SETTLE_VYAW:
                    self._finish("done", odom)   # converged AND still: end now —
                    return None                  # held frames risk a stance dance
                self.phase, self._settle_t0 = "settle_rot", now
                self._hold_yaw = self.yaw_target
                return self._idle(odom, anchor)
            self.cal = ("face", self.yaw_target)
            fc = rot((math.cos(self.yaw_target), math.sin(self.yaw_target)),
                     -anchor)
            return _frame(ROTATE_MODE, (0.0, 0.0, 0.0),
                          (fc[0], fc[1], 0.0))

        if self.phase == "settle_rot":
            moving = v > SETTLE_V or abs(odom["yaw_speed"]) > SETTLE_VYAW
            if moving and now - self._settle_t0 < SETTLE_MAX_S:
                return self._idle(odom, anchor)
            self._finish("done", odom)
            return None
        return None


#: upper-body trajectory caps enforced HERE too (the device validator is the first check, this is
#: the belt): duration, rows, per-joint rate
UB_MAX_S = 8.0
UB_MAX_ROWS = 64
UB_MAX_RATE = 2.5          # rad/s, interpolation slew
UB_TAIL_S = 0.4            # frames held after the last row so the pose settles
UB_TIMEOUT_S = UB_MAX_S + UB_TAIL_S + 2.0   # no upper-body job outlives this, whatever its rows say
UB_START_TOL = 0.3         # rad: row 0 must start where the arms are commanded to be
#: The KEEP WINDOW: after its tail an arm job may go on streaming the pose it reached
#: (phase 'keeping'), for at most this long, so the jaws can close on what the arm holds and the
#: next stage can splice over it before SONIC relaxes the arms. ONE bounded keep per job, no
#: re-arm at a gripper GO. The cap is a PRIOR: a play already streams
#: IDLE + a held facing + the arms for up to UB_TIMEOUT_S, and the keep only extends that regime,
#: but how long SONIC's heading belief tolerates it on the Thor is unmeasured (the between-jobs
#: silence exists because streamed frames fight it, see the executor). Profile-overridable
#: (apply_profile) and runtime-tunable between holds (TUNE_LIMITS): a tuner can LOWER the window
#: without a restart; a longer one needs the facade's STAGE_KEEP_S request raised too — this
#: is the ceiling that request is clamped to, not the window.
#: 30 s, because at 15 s cards expired under a lagging deck, each time sending the arm home
#: from a pose the operator was about to approve.
UB_KEEP_MAX_S = 30.0


class UpperBodyJob:
    """Play an agent-authored upper-body trajectory while STANDING.

    rows: [[t_s, q0..q16], ...] in SONIC's upper_body_position order, t ascending from 0. Each tick
    interpolates the 17 targets at the elapsed time (rate-limited per joint), and sends an IDLE
    frame with zero movement and the facing held where the robot stood — the WBC balances, the
    legs do not walk. When the last row is reached the pose is held UB_TAIL_S, then the job ends;
    with hold=True the final pose stays in UB_HOLD so later walking frames keep it (arms tucked
    through a door). With keep_s > 0 the job does not end at the tail: it goes on
    streaming the reached pose (phase 'keeping') until the keep expires, the next stage splices
    over it (seed=) or it is released, and only then parks the hold the same way; every stop
    tier ends it like any job."""

    def __init__(self, odom: dict, rows: list, hold: bool = False, tag: str = "upper_body",
                 keep_s: float = 0.0, seed: "UpperBodyJob | None" = None) -> None:
        self.rows = [[float(v) for v in r] for r in rows]
        self.hold = bool(hold)
        self.tag = tag
        self.t_start = time.monotonic()
        self._yaw = float(odom["yaw"])
        # start from the trajectory's own first row: the validator made it match the arms as they
        # are (measured on the rope: seeding from the drive's default pose snaps the elbow
        # 0.15 rad at onset when the real arm is not at the default)
        self._last = list(UB_HOLD["pose"] or [float(v) for v in self.rows[0][1:]])
        self._t_prev = self.t_start
        self.result: dict | None = None
        self.cal = None
        self.cancelled = False      # set by stop/HALT before the job is dropped: no hold write
        self.recover = False        # the drive's own gentle way home (recover_rows), not a request
        self._anchored = False      # a way home re-plans from UB_SENT at its first tick
        # re-grab bookkeeping, per job: since when this job's frames went out without the arms
        # (no fresh measured joints), and whether any frame of it carried them at all
        self._blocked_t: float | None = None
        self._sent_any = False
        # the keep window: how long the reached pose goes on streaming after the tail,
        # clamped to the cap (a request past it is accepted AS the cap, not refused: the facade
        # asks for what its cards need and the drive echoes what it grants)
        keep = float(keep_s)
        self.keep_s = max(0.0, min(keep, UB_KEEP_MAX_S)) if math.isfinite(keep) else 0.0
        self.phase = "playing"              # 'playing' (rows + tail) | 'keeping' | 'ended'
        self.t_keep0: float | None = None   # monotonic: when the keep began
        self.keep_ended: str | None = None  # None | 'expired' | 'superseded' | 'released'
        # the one writer of the job's end: tick() ends the job OUTSIDE
        # the drive lock, supersede()/end_keep() under it — serialized here so the first end
        # stands whole and a second one is a no-op (see _finish_done)
        self._end_lock = threading.Lock()
        if seed is not None:
            # a splice over a keeping job: continue from the pose being streamed, with the SAME
            # facing target — the stream never breaks (UB_SENT stays continuous, so the first
            # frame is slewed from the kept pose) and SONIC sees no new facing to replan on
            self._last = list(seed._last)
            self._yaw = seed._yaw

    def keep_left_s(self, now: float) -> float | None:
        """Seconds of keep left — what the next stage's card counts down; None unless keeping."""
        if self.phase != "keeping" or self.t_keep0 is None:
            return None
        return round(max(0.0, self.t_keep0 + self.keep_s - now), 2)

    def _finish_done(self, el: float, now: float, ended: str | None = None,
                     park: bool = True) -> None:
        """The job's natural end (the tail, a keep's expiry or supersede): the result, and the
        hold parked — never when cancelled (a stop tier dropped the job), and never with park=False
        (a release ends the keep and clears UB_HOLD itself: nothing is armed for later).

        IDEMPOTENT — the first writer wins: a tick can enter the expiry branch while the job
        still reads 'keeping' while a splice's supersede() lands under the drive lock before this
        runs. Without the guard that tick re-writes the result as 'expired' (parking UB_HOLD over
        the splice's word) and returns None to an executor that then silences the stream under
        the NEW job. Ended once, a second end changes nothing."""
        with self._end_lock:
            if self.phase == "ended":
                return
            self._finish_done_locked(el, now, ended, park)

    def _finish_done_locked(self, el: float, now: float, ended: str | None,
                            park: bool) -> None:
        held = self.hold and not self.cancelled and park
        if park and not self.cancelled and not self.recover:
            # hold=True parks the pose; hold=False RELEASES any earlier hold — sending another
            # motion is one of the ways out of a hold
            UB_HOLD["pose"] = list(self._last) if self.hold else None
        # a terminal phase: the executor snapshots `job` under the lock and ticks it OUTSIDE it,
        # so a tick already holding this job when a splice (or a release) lands under the lock
        # still runs. Left in 'keeping', that tick at the keep's last instant would take the
        # expiry branch and return None — the executor would then go silent, clear UB_SENT and
        # set _went_silent while the NEW job is installed: one dropped frame, the lift's first
        # frame re-seeded from the measured joints instead of the kept pose, the next handler's
        # _ensure_planner re-sending command{start} with its 0.5 s sleep (a break in the splice's
        # 'no gap' promise; benign on the robot, SONIC's watchdog is 1 s). Ended, a stray tick
        # falls through to the frame path and emits the kept pose once more, and get_state
        # presents the job as dropped for the sub-ms until the executor does.
        # The result is written BEFORE the phase: get_state reads both off the REP thread without
        # the lock, and phase 'ended' with no result yet would read as job None / last_result
        # None, a shape no consumer expects
        kept = 0.0 if self.t_keep0 is None else round(now - self.t_keep0, 2)
        self.result = {"status": "done", "tag": self.tag, "elapsed_s": round(el, 2),
                       "held": held, "final_pose": [round(v, 4) for v in self._last],
                       "keep_s": self.keep_s, "kept_s": kept, "keep_ended": ended,
                       "note": ("pose armed for later motions; the arms relax to SONIC's idle "
                                "between motions" if held else "")}
        self.keep_ended = ended
        self.phase = "ended"

    def supersede(self, now: float) -> None:
        """The next stage splices over this keep: ended as 'superseded', kept_s says how long it
        streamed. CALL WITH the drive lock HELD — the caller installs the new job in the same
        step, so no tick sees the old job finished and the new one absent."""
        self._finish_done(now - self.t_start, now, ended="superseded")

    def end_keep(self, now: float, ended: str = "released") -> None:
        """A release ends the keep early: the job is dropped and the arms relax on the next silent
        tick. Parks nothing (park=False). Under the drive lock, like supersede."""
        self._finish_done(now - self.t_start, now, ended=ended, park=False)

    def _refused(self, now: float, el: float) -> dict:
        since = self._blocked_t if self._blocked_t is not None else self.t_start
        return {"status": "error", "tag": self.tag, "elapsed_s": round(el, 2), "held": False,
                "reason": (f"upper-body motion refused: no fresh measured joints for "
                           f"{now - since:.1f} s ({UB_REGRAB['why'] or 'unknown'}); the arms were "
                           "left to SONIC")}

    def _target(self, el: float) -> list[float]:
        ts = [r[0] for r in self.rows]
        if el <= ts[0]:
            return self.rows[0][1:]
        if el >= ts[-1]:
            return self.rows[-1][1:]
        for i in range(1, len(ts)):
            if el <= ts[i]:
                a = (el - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-6)
                return [p + a * (q - p) for p, q in zip(self.rows[i - 1][1:], self.rows[i][1:])]
        return self.rows[-1][1:]

    def tick(self, odom: dict, anchor: float) -> bytes | None:
        now = time.monotonic()
        if self.recover and not self._anchored:
            # THE WAY HOME STARTS FROM WHAT SONIC LAST GOT. It is installed
            # by a handler thread from a snapshot of UB_SENT, while this executor may be
            # mid-tick with the old job; here, in the one thread that writes UB_SENT, the rows are
            # re-planned from the vector actually sent. Nothing sent (the old job never reached
            # the arms, or the stream was silent): SONIC holds the arms already — nothing to do
            self._anchored = True
            sent = UB_SENT["pose"]
            rows = recover_rows(sent) if sent is not None else None
            if rows is None:
                self.phase = "ended"
                self.result = {"status": "done", "tag": self.tag, "elapsed_s": 0.0, "held": False,
                               "note": "the arms were home already"}
                return None
            self.rows, self._last = rows, list(sent)
            self.t_start = self._t_prev = now
        el = now - self.t_start
        dt = max(now - self._t_prev, 1e-3)
        self._t_prev = now
        # slew toward the target FIRST, then decide whether the motion is over: the pose we hold
        # is the one the arms actually reached, and the tail gives the slew 0.4 s to converge
        tgt = self._target(el)
        step = UB_MAX_RATE * dt
        self._last = [p + max(-step, min(step, q - p)) for p, q in zip(self._last, tgt)]
        if self.phase == "playing" and (el > self.rows[-1][0] + UB_TAIL_S or el > UB_TIMEOUT_S):
            if self._blocked_t is not None or not self._sent_any:
                # the trajectory never reached the arms (or lost them): not done, no hold — and
                # no keep (nothing was reached to keep)
                self.result = self._refused(now, el)
                return None
            if self.keep_s > 0 and not self.cancelled:
                # the keep window: the pose the arms reached goes on streaming in the
                # same frame as the play — IDLE, zero movement, the facing held, the arms — until
                # it expires, the next stage splices over it, or a release ends it. Nothing here
                # re-arms the clock: one keep per job
                self.phase, self.t_keep0 = "keeping", now
            else:
                self._finish_done(el, now)
                return None
        if self.phase == "keeping" and (now - self.t_keep0 >= self.keep_s
                                        or el >= UB_TIMEOUT_S + UB_KEEP_MAX_S):
            # the ceiling is the belt: whatever keep_s says, no keep outlives the cap after the
            # longest play — the arms relax to SONIC's idle, as at the end of any motion
            self._finish_done(el, now, ended="expired")
            return None
        fc = rot((math.cos(self._yaw), math.sin(self._yaw)), -anchor)
        frame = _frame(wire.MODE_IDLE, (0.0, 0.0, 0.0), (fc[0], fc[1], 0.0), upper_body=self._last)
        if UB_SENT["pose"] is None:     # the re-grab was deferred: this frame carries no arms
            if self._blocked_t is None:
                self._blocked_t = now
            if now - self._blocked_t > UB_REGRAB_GRACE_S:
                self.result = self._refused(now, el)
                return None
        else:
            self._blocked_t = None
            self._sent_any = True
        return frame


class SetVelocityJob:
    """Bounded raw velocity (body frame) — auto-expires; mainly for parity/debug."""

    def __init__(self, vx: float, vy: float, vyaw: float, duration_s: float) -> None:
        self.vx, self.vy, self.vyaw = vx, vy, vyaw
        self.t_end = time.monotonic() + min(duration_s, SETVEL_MAX_S)
        self.result: dict | None = None

    def tick(self, odom: dict, anchor_yaw: float) -> bytes | None:
        if time.monotonic() > self.t_end:
            self.result = {"status": "expired"}
            return None
        speed = math.hypot(self.vx, self.vy)
        yaw = odom["yaw"]
        face_yaw = yaw + self.vyaw * 1.0  # 1 s lookahead steers the heading
        fc = rot((math.cos(face_yaw), math.sin(face_yaw)), -anchor_yaw)
        if speed < SPEED_MIN / 2:
            return _frame(ROTATE_MODE, (0.0, 0.0, 0.0),
                                      (fc[0], fc[1], 0.0))
        mv_odom = rot((self.vx / speed, self.vy / speed), yaw)
        mv = rot(mv_odom, -anchor_yaw)
        return _frame(wire.MODE_SLOW_WALK, (mv[0], mv[1], 0.0),
                                  (fc[0], fc[1], 0.0),
                                  speed=min(max(speed, SPEED_MIN), SPEED_MAX))


class DriveServer:
    #: Class-level so a partially-built instance still behaves (the unit
    #: tests construct via __new__ and inject, the same shape RealObs uses).
    #: "" = the real world; "twin" arms the anti-cross-wiring guard.
    #: The instance value is set from args in __init__.
    profile_world = ""

    def __init__(self, args) -> None:
        self.allow_motion = args.allow_motion
        self._auth_token = None
        if getattr(args, "auth_token_file", ""):
            try:
                from pathlib import Path
                self._auth_token = Path(args.auth_token_file).expanduser() \
                    .read_text().strip() or None
            except OSError:
                self._auth_token = None
            if not self._auth_token:
                # FAIL CLOSED: see nav_facade. An explicit flag means the
                # operator asked for gating; silently running open is worse
                # than not starting.
                raise SystemExit(
                    f"[drive] --auth-token-file {args.auth_token_file} is "
                    "missing or empty: REFUSING TO START. Run `just "
                    "groot-up` (step 0 creates it), or drop the flag for an "
                    "ungated dev run.")
        print(f"[drive] escalation gating: "
              f"{'ON' if self._auth_token else 'off (no token)'}", flush=True)
        self.armed = False
        self.sonic_started = False
        self.anchor_yaw = 0.0
        self.anchor_err = 0.0        # estimated SONIC heading drift (rad, EMA)
        self._face_target: float | None = None  # rotate-evidence gate state
        self._face_t0 = 0.0          # when the current facing target was first set
        self._face_still_t0 = 0.0    # when continuous stillness began
        self._went_silent = False    # planner reset pending -> restart per job
        self._planner_restart_midjob = False  # scan absorbed a reset just after job start
        self.anchor_suspect = False  # SONIC internal reset detected -> anchor invalid
        self._log_scanned = 0        # supervisor log-line cursor (total-lines based)
        # Battery hard floor: at
        # ≤20% SoC the drive itself refuses all motion, poll-independent —
        # an announce that fires only when someone happens to call
        # get_state is no floor at all. Hysteresis: clears at ≥30%
        # (a fresh pack), never in between. Sim twin has no bms → inert.
        self._battery_floor = False
        self._floor_check_t = 0.0
        self.job = None
        self.last_result: dict | None = None
        self._path_len = 0.0            # session odometer (see handle())
        self._pl_last: tuple | None = None
        self.abort_reason = ""
        self.last_request_t = time.monotonic()
        self._lock = threading.Lock()
        # this drive is the grippers' gateway, so every stop tier covers them
        self.grippers = gripper_links(getattr(args, "grippers", ""), self._auth_token)

        self.ctx = zmq.Context()
        self.profile_world = str(getattr(args, "profile_world", "") or "")
        self.sonic_port = int(args.sonic_port)
        self.link = SonicLink(self.ctx, args.sonic_port, args.sonic_state_port,
                              codec=args.wire)

        self.world = "sim" if args.sim else "real"
        self.keep_external = bool(getattr(args, "keep_external_sonic", False))
        if args.sim:
            # Digital-twin seam (the ONLY injected difference): odometry comes
            # from the MuJoCo twin's sim loop, no physical remote exists, and
            # SONIC is the twin's own controller (nothing to load/supervise).
            # Everything below this constructor is world-agnostic.
            from odometry import SimOdometryReader
            from remote import NullRemote
            from sonic_supervisor import NullSupervisor
            self.odom = SimOdometryReader(args.sim)
            self.remote = NullRemote()
            self.supervisor = NullSupervisor()
            UB_SEED_POLICY["unslewed_fallback"] = True
        else:
            from odometry import OdometryReader
            from remote import RemoteMonitor
            from sdk_path import resolve_iface
            from sonic_supervisor import SonicSupervisor
            iface = resolve_iface(args.iface)
            print(f'[drive] DDS iface: {iface}', flush=True)
            self.odom = OdometryReader(iface)  # initializes the DDS factory
            self.remote = RemoteMonitor(self._remote_estop, iface)
            self.supervisor = SonicSupervisor(args.sonic_port)
        UB_MEASURED["read"] = self.remote.snapshot

        self.rep = self.ctx.socket(zmq.REP)
        self.rep.bind(f"tcp://0.0.0.0:{args.port}")
        threading.Thread(target=self._executor, daemon=True).start()
        threading.Thread(target=self._log_scan_loop, daemon=True).start()
        # The body wire. Off unless the CLI asked (tests build the
        # server with a bare namespace and must not fight over a port).
        self.body_pub = None
        body_port = int(getattr(args, "body_port", 0) or 0)
        if body_port:
            self.body_pub = self.ctx.socket(zmq.PUB)
            self.body_pub.bind(f"tcp://0.0.0.0:{body_port}")
            threading.Thread(target=self._body_loop,
                             args=(float(getattr(args, "body_hz", 20.0) or 20.0),),
                             daemon=True).start()
            print(f"[drive] body PUB :{body_port} @ {getattr(args, 'body_hz', 20.0)} Hz",
                  flush=True)
        print(f"[drive] REP :{args.port}  sonic PUB :{args.sonic_port}  "
              f"motion={'ENABLED (disarmed)' if self.allow_motion else 'DISABLED'}",
              flush=True)

    def _body_loop(self, hz: float) -> None:
        """Publish the body at `hz`: the latest lowstate sample the remote
        monitor keeps (joints + IMU), the firmware odometry position, and —
        when a new one has arrived — the decoded SONIC policy state. Silent
        while nothing is known (sim twin, DDS not yet up)."""
        period = 1.0 / max(hz, 1.0)
        last_sonic_seq = -1
        while True:
            t0 = time.monotonic()
            try:
                body = self.remote.snapshot() if hasattr(self.remote, "snapshot") else None
                if body:
                    odom = self.odom.snapshot() if hasattr(self.odom, "snapshot") else None
                    self.body_pub.send_multipart(
                        [b"state", json.dumps(body_frame(body, odom, time.time())).encode(),
                         b""])
                snap = self.link.state_snapshot()
                if snap and snap[0] != last_sonic_seq:
                    last_sonic_seq = snap[0]
                    self.body_pub.send_multipart(
                        [b"sonic", json.dumps({"t_pub": time.time(), "seq": snap[0],
                                               **snap[1]}, default=float).encode(),
                         b""])
            except Exception as exc:  # noqa: BLE001 — telemetry never stops the drive
                print(f"[drive] body wire: {exc!r}", flush=True)
                time.sleep(1.0)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    # ---- SONIC reset detection --------------------------------------------------
    # Planner-error resets inside the deploy silently rewind current_motion to the
    # reference clip AND re-anchor the heading frame (reinitialize_heading_) —
    # invalidating our anchor_yaw and any in-flight command. Watch its log for the
    # signatures and lock motion until a sonic_stop/start cycle re-anchors.
    _RESET_MARKERS = ("reinitialize", "Failed", "error", "Error", "timeout")

    def _log_scan_loop(self) -> None:
        # Own thread ON PURPOSE: inline in the executor, a slow supervisor read
        # starves the 10 Hz frame stream past SONIC's 1 s staleness watchdog
        # ("planner reset mid-job", seen 2-3x per session on the robot).
        while True:
            try:
                self._scan_sonic_log()
            except Exception as e:
                print(f"[drive] log scan: {type(e).__name__}: {e}", flush=True)
            time.sleep(1.0)

    def _scan_sonic_log(self) -> None:
        total = self.supervisor.status().get("log_lines", 0)
        n_new = total - self._log_scanned
        self._log_scanned = total
        if n_new <= 0:
            return
        log = self.supervisor.tail(n_new)
        if self.sonic_started and not self.anchor_suspect:
            for line in log:
                if "Planner timeout" in line:
                    # EXPECTED between jobs: we deliberately stop publishing
                    # so SONIC falls back to its native balance-stand (the one
                    # provably calm idle). The binary resets its planner and
                    # clears the buffer; it will NOT resume from frames alone
                    # (verified on the robot) — the next job re-sends command{start}
                    # and re-anchors (_ensure_planner). Never a fault; if it
                    # fires mid-job the stream starved: abort that job only.
                    # RACE: with back-to-back jobs the between-jobs
                    # marker (staleness fires ~1 s into the silence, plus PTY
                    # read latency) can land in the scan AFTER the next job
                    # started — seen on the robot as flaky "aborted" ~1 s in. A
                    # marker during a job's first 2 s reports starvation that
                    # PRECEDES the job: absorb it, don't abort.
                    self._went_silent = True
                    with self._lock:
                        job = self.job
                        if (job is not None
                                and time.monotonic() - getattr(job, "t_start", 0.0) > 2.0):
                            self.job = None
                            self.last_result = {
                                "status": "aborted",
                                "reason": "SONIC planner reset mid-job "
                                          "(command stream starved)"}
                        elif job is not None:
                            # binary reset just before this job: have the
                            # executor re-send command{start} (owns the socket)
                            self._planner_restart_midjob = True
                    continue
                if any(m in line for m in self._RESET_MARKERS):
                    self.anchor_suspect = True
                    with self._lock:
                        self.job = None
                        self.last_result = {"status": "aborted",
                                            "reason": "SONIC internal reset "
                                                      f"detected: {line[-120:]}"}
                    print(f"[drive] SONIC reset detected ({line[-120:]}) — motion "
                          f"locked; sonic_stop + sonic_start to re-anchor",
                          flush=True)
                    break

    # ---- executor: the only thread that publishes planner frames --------------
    #: the one in-flight listen capture (see the listen action)
    _listen: dict = {}

    def _recover_arms_locked(self, why: str) -> bool:
        """Install the gentle way home (recover_rows) as the job; the caller holds self._lock.
        It starts from the last vector SENT (UB_SENT; re-planned from it again at its first tick,
        in the executor). False — and the old silence stands — when the arms are home, nothing
        was streamed (SONIC holds them at its own idle), SONIC is stopped (KILL: nothing would
        tick it, and it must not wake with the next start) or odometry is stale."""
        if not getattr(self, "sonic_started", False):
            return False
        start = UB_SENT["pose"]
        rows = recover_rows(start) if start is not None else None
        if rows is None:
            return False
        try:
            odom = self.odom.snapshot()
        except Exception:  # noqa: BLE001 — never let the way home break a stop tier
            odom = None
        if not odom or not odom.get("fresh", True):
            return False
        job = UpperBodyJob(odom, rows, hold=False, tag=f"recover:{why}"[:80])
        job.recover = True
        self.job = job
        print(f"[drive] arms home to SONIC's idle, gently ({why}): {rows[-1][0]:.1f} s",
              flush=True)
        return True

    def _heartbeat_lost(self, now: float) -> bool:
        """The deadman DECISION, on its own so the fault gate (fault_injection
        F4) exercises the method the executor actually runs — a predicate
        recomputed inline in the gate would pass even if the branch here were
        deleted. Caller holds the lock."""
        return (bool(self.job) and not getattr(self.job, "recover", False)
                and (now - self.last_request_t > HEARTBEAT_TIMEOUT_S))

    def _executor(self) -> None:
        period = 1.0 / PUB_HZ
        t_prev = time.monotonic()
        while True:
            t0 = time.monotonic()
            gap, t_prev = t0 - t_prev, t0
            with self._lock:
                job, started = self.job, self.sonic_started
                # deadman: client silence during an active job aborts it
                if self._heartbeat_lost(t0):
                    lost = self.job
                    self.job, job = None, None
                    self.abort_reason = "client heartbeat lost"
                    self.last_result = {"status": "aborted", "reason": self.abort_reason}
                    if isinstance(lost, UpperBodyJob):
                        lost.cancelled = True
                        if self._recover_arms_locked("client heartbeat lost"):
                            job = self.job
            if job is not None and gap > period * 4:
                # a gap past SONIC's 1 s staleness watchdog resets its planner
                # mid-job — surface every near-miss so starvation is diagnosable
                print(f"[drive] executor tick gap {gap:.2f}s mid-job "
                      f"(budget {period:.2f}s)", flush=True)
            # Battery floor: checked HERE, in the thread that runs with zero
            # clients, so it fires regardless of agent/watchdog/Wi-Fi state.
            job = self._check_battery_floor(t0, job)
            if started:
                odom = self.odom.snapshot()
                frame = None
                keep_stream = False   # a replacement job installed while this tick ran
                if odom is None or not odom["fresh"]:
                    if job:
                        with self._lock:
                            self.job = None
                            self.abort_reason = "odometry stale"
                            self.last_result = {"status": "aborted",
                                                "reason": self.abort_reason}
                elif job is not None:
                    if self._planner_restart_midjob:
                        # the log scan absorbed a between-jobs staleness reset
                        # that landed just after this job started: the binary is
                        # back in IDLE ignoring our frames — re-engage the
                        # planner (the binary does NOT re-anchor on start, so
                        # the anchor bookkeeping stays valid). Executor-only:
                        # the PUB socket is not thread-safe.
                        self._planner_restart_midjob = False
                        self.link.send(wire.command(start=True, stop=False,
                                                    planner=True))
                    # effective anchor folds in the estimated SONIC heading
                    # drift (see the ANCHOR_CAL_* block for why this exists)
                    eff = self.anchor_yaw - self.anchor_err
                    if job is not getattr(self, "_ub_job", None):
                        self._ub_job = job          # a held-pose block never carries over
                        UB_REGRAB["hold_blocked_since"] = None
                    sent_before = (UB_SENT["pose"], UB_SENT["t"])
                    frame = job.tick(odom, eff)
                    since = UB_REGRAB["hold_blocked_since"]
                    if frame is not None and since is not None and \
                            time.monotonic() - since > UB_REGRAB_GRACE_S:
                        frame = None
                        job.result = {"status": "aborted", "reason": (
                            "the held arm pose could not be re-established (no fresh measured "
                            f"joints: {UB_REGRAB['why'] or 'unknown'}); stopped instead of "
                            "walking with the arms down")}
                    self._anchor_cal(job, odom)
                    if frame is None:
                        with self._lock:
                            if self.job is job:     # a stop/HALT that landed meanwhile wins
                                if not getattr(job, "recover", False):
                                    self.last_result = job.result
                                self.job = None
                                # an arm job that ends without parking a hold leaves the arms
                                # where it ended: stream them home gently before going silent
                                if (isinstance(job, UpperBodyJob) and not job.recover
                                        and not job.cancelled and UB_HOLD["pose"] is None
                                        and job._sent_any
                                        and (job.result or {}).get("status") != "error"):
                                    self._recover_arms_locked(f"after {job.tag}")
                            # a splice that landed while this tick ran: the old job's tick
                            # took its expiry branch, the handler superseded it and installed
                            # the next stage under the lock. Going silent on the frame-less
                            # return below would clear the slew reference and set _went_silent
                            # UNDER THE NEW JOB — one dropped frame, the lift re-seeded from the
                            # measured joints, the next handler's _ensure_planner re-sending
                            # command{start}. The stream is silenced only when nothing is
                            # installed after the drop; the old job's frame is simply not sent
                            keep_stream = self.job is not None
                if frame is None and not keep_stream:
                    # Between jobs: go SILENT immediately. The job's settle
                    # already verified stillness; SONIC's 1 s staleness then
                    # drops it into its NATIVE balance-stand — the one provably
                    # calm idle (0.3° drift over 25 s measured). ANY frame we
                    # stream here can fight SONIC's internal heading belief and
                    # trigger its stance-correction dance (±60° swings
                    # measured, both with tracking and constant facing). The
                    # next job restarts the planner (_ensure_planner).
                    self._went_silent = True
                    self.link.silence()   # thor: clear sticky, else no-op
                    # SONIC relaxes the arms once the stream stops: the next upper-body vector
                    # must slew from the measured joints, not from the last one sent
                    _slew_ub(None)
                if frame is not None:
                    # THE SEND AND THE LAST CHECK ARE ONE ATOM WITH THE STOPS: a stop or a
                    # HALT that dropped this job while its tick ran outside
                    # the lock must not see its frame go out after it — the OLD job's frame, a
                    # vector a way home that followed it would never have been sent. The send is
                    # a local PUB write, microseconds under the lock. A SPLICE (not a cancel)
                    # still sends: its stray frame is the kept pose, the stream unbroken. Any
                    # job type: a walk job has no `cancelled`, a dropped one is simply not the job
                    with self._lock:
                        if self.job is job or not getattr(job, "cancelled", False):
                            self.link.send(frame)
                        else:
                            UB_SENT["pose"], UB_SENT["t"] = sent_before
            else:
                _slew_ub(None)            # nothing streams: SONIC owns the arms
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _anchor_cal(self, job, odom: dict) -> None:
        """Online SONIC anchor-drift estimation (intended vs realized direction).

        `job.cal` carries the intended odom-frame realization of the LAST frame:
        ("move", dir) while walking — compared against the odometry velocity
        direction; ("face", yaw) while rotating — compared against odom yaw at
        rotate equilibrium. The residual is exactly (true drift - current
        estimate), so an EMA converges to the true drift and the effective
        anchor keeps tracking SONIC's internal heading frame between planner
        restarts."""
        cal = getattr(job, "cal", None)
        if not cal or odom is None:
            return
        kind, intended = cal
        if kind == "move":
            v = math.hypot(odom["velocity"][0], odom["velocity"][1])
            if v < 0.15:                      # too slow: direction unreliable
                return
            err = wrap(intended - math.atan2(odom["velocity"][1],
                                             odom["velocity"][0]))
            gain = ANCHOR_CAL_GAIN_MOVE
        else:  # "face" — gated: see the FACE_CAL_* block for the failure mode
            now = time.monotonic()
            if (self._face_target is None
                    or abs(wrap(intended - self._face_target)) > 1e-6):
                self._face_target = intended       # new target: restart both clocks
                self._face_t0 = self._face_still_t0 = now
                return
            if abs(odom["yaw_speed"]) > 0.05:      # still turning: not equilibrium
                self._face_still_t0 = now
                return
            if (now - self._face_t0 < FACE_CAL_WARMUP_S
                    or now - self._face_still_t0 < FACE_CAL_STILL_S):
                return
            err = wrap(intended - odom["yaw"])
            gain = ANCHOR_CAL_GAIN_FACE
        if abs(err) > math.radians(60.0):      # gross outlier (slip/collision)
            return
        self.anchor_err = max(-ANCHOR_ERR_MAX,
                              min(ANCHOR_ERR_MAX, self.anchor_err + gain * err))

    # ---- stop tiers (default safe state = balance-stand) ----------------------
    # stop: cancel job, stay armed, SONIC keeps balancing        (■  / API)
    # halt: cancel job + DISARM, SONIC keeps balancing           (⛔ / remote X)
    # kill: halt + cut control (SONIC stop + 'O') — robot drops  (remote Select / confirmed UI)
    def _grip_stamp_locked(self) -> int:
        """A gripper stamp: the Thor's monotonic clock in ns, strictly increasing. CALL WITH
        self._lock HELD. Every stop tier and release is stamped (`seq`), and so is every motion
        when it is authorized (`epoch`), in the same lock as the state it was judged on — a
        motion authorized before a stop carries the older stamp and the service refuses it,
        whichever socket arrives first; a restarted drive's stamps still come later."""
        stamp = max(time.monotonic_ns(), getattr(self, "_grip_last_stamp", 0) + 1)
        self._grip_last_stamp = stamp
        return stamp

    def _grippers_fire(self, verb: str, seq: int | None = None) -> None:
        """A stop tier to every gripper: 'halt' freezes (a hold keeps holding, a motion stops
        damped), 'kill' goes limp. Background and retried (link.fire): never blocks a stop.
        `seq`: the stamp taken with the state change it goes with; None stamps it now."""
        grippers = getattr(self, "grippers", {})
        if not grippers:
            return
        if seq is None:
            with self._lock:
                seq = self._grip_stamp_locked()
        for link in grippers.values():
            try:
                link.fire(verb, {"seq": seq})
            except Exception as e:  # noqa: BLE001 — a gripper must never break a stop tier
                print(f"[drive] gripper {verb} could not be sent: {e}", flush=True)

    def _halt(self, source: str) -> None:
        with self._lock:
            prev = self.job
            if prev is not None:
                prev.cancelled = True   # its final tick must not re-arm the hold
            self.job = None
            self.last_result = {"status": "halt", "source": source}
            UB_HOLD["pose"] = None      # a held upper-body pose never survives a HALT
            # the arms go home gently, never in SONIC's one-motion relax
            self._recover_arms_locked(f"HALT ({source})")
            # disarmed and stamped together: a gripper motion judged after this sees "not armed";
            # one judged before carries an older stamp than this halt
            self.armed = False
            seq = self._grip_stamp_locked() if getattr(self, "grippers", {}) else None
        self._grippers_fire("halt", seq)
        self.abort_reason = f"halt ({source})"
        print(f"[drive] HALT ({source}) — balance-stand, disarmed", flush=True)

    def _kill(self, source: str) -> None:
        """Cut control — the robot sits/sags. On the thor build the stop=true
        below TERMINATES SONIC outright ("requesting input exit"), which is the
        intended kill semantics here but means the binary must be relaunched."""
        self._halt(source)
        with self._lock:
            # KILL is not softened: the gentle way home the halt installed goes too (with SONIC
            # stopped nothing would tick it, and it must not wake with the next start). SONIC is
            # marked stopped HERE, under the same lock: a STOP landing between this and the wire
            # send would otherwise find it still started and install a way home
            if self.job is not None:
                self.job.cancelled = True
            self.job = None
            self.last_result = {"status": "kill", "source": source}
            was_started, self.sonic_started = self.sonic_started, False
        try:
            if was_started:
                self.link.send(wire.command(start=False, stop=True, planner=True))
            self.supervisor.press_o()  # SONIC's own keyboard e-stop path (if loaded)
        finally:
            self._grippers_fire("kill")  # limp, even when the SONIC stop raised
        print(f"[drive] KILL ({source}) — control cut, robot will sit/sag",
              flush=True)

    def _remote_estop(self, button: str) -> None:  # DDS callback thread
        if button == "X":
            self._halt("remote X")     # rope-free default: stop AND keep standing
        else:
            self._kill(f"remote {button}")  # Select = SONIC's own e-stop convention

    def _ensure_planner(self) -> dict | None:
        """Restart SONIC's planner before the first job after a silent idle.

        Between jobs we stop publishing; SONIC's staleness watchdog resets its
        planner ('Planner timeout ... reset to IDLE and cleared buffer') and it
        will NOT resume from planner frames alone — it needs a fresh
        command{start}, which also re-anchors its heading frame (same as the
        original start; GR00T's per-episode planner re-init pattern). Capture
        our anchor at the same moment and clear the drift estimate. Returns an
        error dict, or None when the planner is ready."""
        if not self._went_silent:
            return None
        od = self.odom.snapshot()
        if od is None or not od["fresh"]:
            return {"status": "error", "message": "odometry stale/absent"}
        self.link.send(wire.command(start=True, stop=False, planner=True))
        # KEEP the anchor bookkeeping (anchor_yaw from sonic_start + learned
        # anchor_err): the binary resumes control after its staleness reset
        # WITHOUT re-anchoring its heading frame (re-capturing ours here
        # introduces the accumulated heading change as a frame error —
        # measured as deep corner-cutting / 'beeline to goal').
        self._went_silent = False
        time.sleep(0.5)        # let the binary process the (re)start
        return None

    # ---- request handling ------------------------------------------------------
    def _check_battery_floor(self, t0: float, job):
        """The ≤20% hard floor: set/clear the flag, cancel the
        active job on entry, announce. Returns the (possibly cleared) job so
        the executor does not tick a job the floor just cancelled. ~1 Hz.
        Sim twin has no bms → soc None → inert by construction."""
        if t0 - self._floor_check_t < 1.0:
            return job
        self._floor_check_t = t0
        try:
            snap = self.odom.snapshot() or {}
            soc = (snap.get("bms") or {}).get("soc")
        except Exception:  # noqa: BLE001 — the floor must never crash the loop
            soc = None
        if soc is None:
            return job
        if not self._battery_floor and soc <= 20:
            with self._lock:  # the floor and its stamp together
                self._battery_floor = True
                seq = self._grip_stamp_locked() if getattr(self, "grippers", {}) else None
            self._grippers_fire("halt", seq)  # a hold keeps holding; nothing new moves
            with self._lock:
                cur = self.job
                if cur is not None and not getattr(cur, "recover", False):
                    cur.cancelled = True
                    self.job = None
                    job = None
                    self.last_result = {"status": "stopped",
                                        "reason": "battery floor"}
                    # an arm job's arms go home gently: refusing new motion, not freezing it out
                    if isinstance(cur, UpperBodyJob) and self._recover_arms_locked(
                            "battery floor"):
                        job = self.job
            self.announce(
                "battfloor",
                f"Battery low, {int(soc)} percent. I've stopped moving "
                "and need a battery swap.", min_gap_s=60.0)
            print(f"[drive] BATTERY FLOOR at {soc}% — motion refused until "
                  "a pack reads >=30%", flush=True)
        elif self._battery_floor and soc >= 30:
            self._battery_floor = False
            print(f"[drive] battery floor cleared at {soc}%", flush=True)
        return job

    def _twin_cross_wiring(self) -> str | None:
        """The twin drive (--profile twin) never moves a REAL-interface SONIC: if one is
        subscribed to OUR planner port, refuse arm and every motion."""
        if self.profile_world != "twin":
            return None
        try:
            from twin_guard import wrong_world_sonic
            bad = wrong_world_sonic(self.sonic_port)
        except Exception:  # noqa: BLE001 — a guard that cannot read /proc refuses, never allows
            return "twin guard could not read /proc — refusing"
        if bad:
            return (f"REFUSED: a SONIC on a non-loopback interface (pid/iface {bad}) is subscribed "
                    f"to the twin's planner port {self.sonic_port} — the real robot wired to the "
                    "twin; relaunch that SONIC in sim mode")
        return None

    def _guard_gripper(self) -> str | None:
        """What refuses a jaw motion: the battery floor, no --allow-motion, disarmed, or
        a base-moving job (an arm job may run: the grasp happens while the arm keeps its pose)."""
        if self._battery_floor:
            return "battery floor (<=20% SoC): gripper motion refused — release stays available"
        if not self.allow_motion:
            return "motion disabled (server started without --allow-motion)"
        if not self.armed:
            return "not armed"
        if self.job is not None and not isinstance(self.job, UpperBodyJob):
            return "the base is moving: the jaws wait until the walk ends"
        return None

    def _guard_motion(self, splice: bool | str = False) -> str | None:
        """What refuses a new motion. `splice` names the one job a caller may take over: True is
        a follow_path over an active FollowPathJob (receding horizon); 'upper_body' is an
        upper_body_traj over an arm job that is KEEPING its pose (a stage chain)."""
        twin = self._twin_cross_wiring()
        if twin:
            return twin
        if self._battery_floor:
            # First check on purpose: token or not, armed or not, NOTHING
            # walks below the floor. Stops/says/reads stay available.
            return ("battery floor (<=20% SoC): motion refused — swap the "
                    "pack; stop/halt/say/get_state remain available")
        if not self.allow_motion:
            return "motion disabled (server started without --allow-motion)"
        if not self.armed:
            return "not armed"
        if not self.sonic_started:
            return "SONIC not started (send sonic_start first)"
        if self.anchor_suspect:
            return ("SONIC internal reset detected — heading anchor invalid; "
                    "sonic_stop then sonic_start to re-anchor")
        odom = self.odom.snapshot()
        if odom is None or not odom["fresh"]:
            return "odometry stale/absent"
        if self.job is not None:
            # receding horizon: a fresh follow_path may supersede an active one
            if splice is True and isinstance(self.job, FollowPathJob):
                return None
            # a stage chain: the next arm stage may take over the stream of an arm job
            # keeping its reached pose — only then. A PLAYING arm job is refused like any other,
            # and the string never admits an arm motion over a walk (or a walk over the arms)
            if splice == "upper_body" and isinstance(self.job, UpperBodyJob) \
                    and self.job.phase == "keeping":
                return None
            # the drive's own gentle way home yields to an arm request: the next motion is slewed
            # from where the way home has the arms. A walk waits for it to end (walk frames carry
            # no arms: SONIC would take them mid-way)
            if splice == "upper_body" and getattr(self.job, "recover", False):
                return None
            return "a motion job is already active (stop it first)"
        return None

    def _over_gone(self, over: str | None) -> str | None:
        """What refuses an upper_body_traj that names the kept job it splices over (`over`, the
        tag of the arm stage whose pose the arms are streamed at): None while a job in phase
        'keeping' carries that tag, else why not. None too without `over` (a stage-less motion
        splices over any keep, or plays fresh). Reads self.job as it is at
        the call: the handler asks once before its checks and once more under the lock."""
        if over is None:
            return None
        job = self.job
        if not (isinstance(job, UpperBodyJob) and job.phase == "keeping"):
            return "the kept pose is gone (its keep ended): not played from relaxed arms"
        if job.tag != over:
            return f"the drive keeps '{job.tag}', not '{over}': not played over another pose"
        return None

    #: Thor-side neural TTS (piper). Missing binary/model = None = firmware
    #: fallback; the binary and the voices live under ASENA_HOME (the robot's
    #: workspace, default /home/unitree/asena), and ASENA_PIPER_BIN /
    #: ASENA_PIPER_MODEL override them for other rigs.
    PIPER_BIN = os.environ.get(
        "ASENA_PIPER_BIN", os.path.join(ASENA_HOME, "piper-venv/bin/piper"))
    #: voice models by gender; ASENA_PIPER_MODEL overrides the default pick
    #: voice name -> model: amy is the female voice, ryan the male one, and
    #: lessac a third choice. All three stay selectable so the operator can
    #: judge.
    PIPER_VOICES = {
        "female": os.path.join(ASENA_HOME, "piper/en_US-amy-medium.onnx"),
        "amy": os.path.join(ASENA_HOME, "piper/en_US-amy-medium.onnx"),
        "male": os.path.join(ASENA_HOME, "piper/en_US-ryan-medium.onnx"),
        "ryan": os.path.join(ASENA_HOME, "piper/en_US-ryan-medium.onnx"),
        "lessac": os.path.join(ASENA_HOME, "piper/en_US-lessac-medium.onnx"),
    }
    PIPER_MODEL = os.environ.get(
        "ASENA_PIPER_MODEL", os.path.join(ASENA_HOME, "piper/en_US-ryan-medium.onnx"))
    #: length-scale: higher = slower. 1.0: with the PCM resampled to the
    #: hub's 16 kHz (_piper_pcm), 0.8 is 25 % rushed. 0.8 only sounds right
    #: when 22.05 kHz PCM plays as 16 kHz — the TEMPO comes out right and the
    #: pitch a third low.
    PIPER_SPEED = float(os.environ.get("ASENA_PIPER_SPEED", "1.0"))

    #: DEFAULT ENGINE: piper (ASENA_TTS_ENGINE overrides; a say may pass
    #: engine="firmware"). The firmware's TtsMaker is the fallback when piper
    #: is missing or its synthesis fails. A piper stream needs a fresh stream
    #: id per utterance (_play_pcm): with a reused id it plays twice and then
    #: goes silent while the service keeps acking.
    tts_engine = os.environ.get("ASENA_TTS_ENGINE", "piper")

    #: voice settings (the voice_cfg action): sticky for the session,
    #: applied to say/announce alike so the robot sounds the same throughout.
    voice_pref: dict = {"voice": "ryan", "speed": 1.0, "volume": None}

    #: deterministic announcements: the voice of STATE — short
    #: fixed phrases fired by code on safety/social events, never the LLM.
    #: Operator-toggleable (set_announce); default ON.
    announce_on = True
    _last_announce: dict = {}

    def announce(self, key: str, text: str, min_gap_s: float = 8.0) -> None:
        """Speak a fixed phrase, rate-limited per key; never raises."""
        if not self.announce_on:
            return
        now = time.monotonic()
        if now - self._last_announce.get(key, 0.0) < min_gap_s:
            return
        self._last_announce[key] = now
        import threading as _th

        def _go() -> None:
            try:
                self.handle("say", {"text": text})
            except Exception:  # noqa: BLE001
                pass
        _th.Thread(target=_go, daemon=True).start()

    def _piper_pcm(self, text: str, speed: float | None = None,
                   voice: str | None = None) -> bytes | None:
        """text -> mono s16 PCM at the audiohub's 16 kHz, or None.

        RESAMPLED FROM PIPER'S NATIVE 22.05 kHz: raw PCM carries no rate
        header, and the hub plays whatever it is given AS 16 kHz, so 22.05 k
        played as-is comes out 38 % slow and ~5.5 semitones LOW. A 0.8
        length-scale (1.25x faster) almost exactly cancels the TEMPO error,
        which makes the two sound "equally well" in an A/B — but nothing
        cancels the pitch: formants shifted a major third down make ryan
        "not quite clear" and make lessac read male on this speaker. 48 k PCM
        is garbled by the same arithmetic, just too far to pass for a voice.
        """
        import subprocess
        model = self.PIPER_VOICES.get(str(voice or "").lower(), self.PIPER_MODEL)
        if not os.path.isfile(model):
            model = self.PIPER_MODEL
        if not (os.path.isfile(self.PIPER_BIN) and os.path.isfile(model)):
            return None
        try:
            out = subprocess.run(
                [self.PIPER_BIN, "--model", model, "--output-raw",
                 "--length-scale", str(speed if speed else self.PIPER_SPEED)],
                input=text.encode(), capture_output=True, timeout=25)
            pcm = out.stdout
            if len(pcm) <= 1600:
                return None
            # 22.05 k -> 16 k, linear interpolation. For speech through this
            # speaker the difference against a polyphase resampler is
            # inaudible; the difference against NOT resampling is a third of
            # an octave.
            import numpy as _np
            x = _np.frombuffer(pcm[: len(pcm) & ~1], _np.int16)
            n_out = int(round(len(x) * 16000 / 22050))
            idx = _np.linspace(0, len(x) - 1, n_out)
            pcm = _np.interp(idx, _np.arange(len(x)),
                             x.astype(_np.float32)).astype(_np.int16).tobytes()
            # NO POST-PROCESSING. piper already outputs near full scale, and
            # peak-normalizing on top of that only adds clipping — with the
            # speaker's own gain it makes both voices muddy. Loudness belongs
            # to ONE knob: the volume setting (voice_cfg / say's volume).
            return pcm
        except Exception:  # noqa: BLE001
            return None

    def _play_pcm(self, pcm: bytes) -> None:
        """Stream 16 kHz mono s16 PCM to the head speaker.

        THE WIRE FORMAT (found empirically — this SDK's client
        lacks PlayStream): the unitree_api Request carries BOTH the JSON
        header ({app_name, stream_id}) in the parameter slot AND raw PCM in
        the binary slot. base64-in-JSON is accepted with code 0 and plays
        NOTHING. Older-SDK privates via their mangled names; chunks paced
        just under real-time, each ack'd before the next."""
        import json as _json

        from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_
        a = self._audio
        set_header = a._ClientBase__SetHeader     # noqa: SLF001
        stub = a._ClientBase__stub                # noqa: SLF001
        timeout = a._ClientBase__timeout          # noqa: SLF001
        # FRESH id per utterance: reusing one ("say") plays the first
        # couple of clips and then goes permanently silent while the
        # service keeps acking every chunk. In a tone A/B, fresh ids
        # play every time.
        meta = _json.dumps({"app_name": "asena",
                            "stream_id": f"say{time.time():.3f}"})
        chunk = 88200                             # 2 s at 22.05 kHz s16
        for i in range(0, len(pcm), chunk):
            part = pcm[i:i + chunk]
            hdr = set_header(1003, 0, 0, False)
            fut = stub.SendRequest(Request_(hdr, meta, list(part)), timeout)
            if fut is not None:
                fut.GetResult(timeout)            # ack before the next chunk
            if i + chunk < len(pcm):
                time.sleep(len(part) / 44100.0 * 0.85)

    def handle(self, action: str, p: dict) -> dict:
        self.last_request_t = time.monotonic()
        ref = check_drive_auth(action, p, getattr(self, "_auth_token", None))
        if ref is not None:
            return ref
        odom = self.odom.snapshot()
        # SESSION ODOMETER. Cumulative metres actually WALKED — only while a
        # job runs, so standing odom jitter does not creep. get_state reports
        # it as path_length, and the facade's walked metres read it: the
        # drive sees every job, the one-shot legs included. Sampled per
        # request; the facade and the deck poll get_state continuously, so
        # the resolution is a few Hz.
        try:
            pos = (odom or {}).get("position")
            if pos is not None:
                if self._pl_last is not None and self.job is not None:
                    step = math.hypot(pos[0] - self._pl_last[0],
                                      pos[1] - self._pl_last[1])
                    if step < 1.0:          # a jump is a glitch, not a walk
                        self._path_len += step
                self._pl_last = (float(pos[0]), float(pos[1]))
        except Exception:  # noqa: BLE001 — an odometer must never break handle
            pass

        if action == "ping":
            return {"status": "ok", "pong": True, "armed": self.armed,
                    "sonic_connected": self.link.connected}

        if action == "get_state":
            bms = (odom or {}).get("bms") or {}
            soc = bms.get("soc")
            if soc is not None and soc <= 20:
                self.announce("batt", f"Battery low, {int(soc)} percent.",
                              min_gap_s=300.0)
            job = self.job
            # an arm job in its terminal phase: its tick returned None, and the
            # executor — which ticks OUTSIDE its lock — drops it under the lock a few
            # microseconds on; until then the finished job is still installed. Presented as the
            # drop leaves it (no job, its result as last_result), so no poller reads a phase no
            # card was written against (otherwise the facade's _raise_next takes the keep's word
            # from the OLDER last_result, and a splice meets the guard's 'already active' text
            # in that window)
            fin = None
            if isinstance(job, UpperBodyJob) and job.phase == "ended":
                fin = None if job.recover else job  # the way home's end is no stage's word
                job = None
            job_info = None
            if isinstance(job, FollowPathJob):
                job_info = {"type": "follow_path", "tag": job.tag,
                            "phase": job.phase,
                            "pts": [[round(x, 3), round(y, 3)]
                                    for x, y in job.pts],
                            "progress_m": round(job.s, 3),
                            "len_m": round(job.length, 3),
                            "ct_max_m": round(job._ct_max, 3),
                            "yaws_deg": job.yaws,
                            "final_yaw_deg": (round(math.degrees(job.yaw_target), 1)
                                              if job.yaw_target is not None else None)}
            elif isinstance(job, MoveDeltaJob):
                job_info = {"type": "move_delta", "phase": job.phase,
                            "target": [round(v, 3) for v in job.target],
                            "commanded": job.commanded, "iters": job.iters}
            elif isinstance(job, UpperBodyJob):
                # an arm job, named (else it falls to the 'set_velocity' label below):
                # the facade's chain watcher keys on the phase, and the next stage's card counts
                # keep_left_s down — job_active stays true through the keep
                now = time.monotonic()
                job_info = {"type": "upper_body", "tag": job.tag, "phase": job.phase,
                            "hold": job.hold, "elapsed_s": round(now - job.t_start, 2),
                            "keep_s": job.keep_s, "keep_left_s": job.keep_left_s(now),
                            "recover": job.recover}
            elif job is not None:
                job_info = {"type": "set_velocity"}
            return {"status": "ok", "world": self.world, "armed": self.armed,
                    "gait": ("walk" if GAIT_MODE == wire.MODE_WALK
                             else "slow_walk"),
                    "walk_speed": GAIT_WALK_SPEED,
                    "job": job_info,
                    "motion_allowed": self.allow_motion,
                    "sonic_connected": self.link.connected,
                    "sonic_started": self.sonic_started,
                    # With --keep-external-sonic the supervisor never spawns, so
                    # supervisor.loaded is False forever and the UI would say
                    # "SONIC NOT LOADED -> next: LOAD" while SONIC is running
                    # fine in a tmux pane. Pressing LOAD there would try to
                    # spawn a SECOND writer on rt/lowcmd.
                    "sonic_loaded": (self.supervisor.loaded
                                     or (self.keep_external and self.link.alive)),
                    "sonic_external": self.keep_external,
                    # The supervisor latches init_done by scraping the spawned
                    # process's stdout. With --keep-external-sonic there is no
                    # spawn and no stdout, so it never latches and the UI shows
                    # "SONIC LOADING / wait for Init Done" forever. We cannot
                    # observe an external load phase at all — the human who
                    # launched it in tmux is the authority — so `alive`
                    # (any:5557 traffic) stands in for it.
                    "sonic_init_done": (self.supervisor.init_done
                                        or (self.keep_external and self.link.alive)),
                    "anchor_suspect": self.anchor_suspect,
                    "remote_seen": self.remote.seen_data,
                    "job_active": job is not None,
                    "upper_body_hold": UB_HOLD["pose"],
                    "upper_body_hold_live": bool(job is not None and UB_HOLD["pose"]),
                    "upper_body_pose": list(UB_HOLD["pose"] or UPPER_BODY_POSE),
                    "grippers": {side: link.state()
                                 for side, link in getattr(self, "grippers", {}).items()},
                    "last_result": fin.result if fin is not None else self.last_result,
                    "battery_floor": self._battery_floor,
                    "path_length": round(self._path_len, 3),
                    "odom": odom, "anchor_yaw": self.anchor_yaw,
                    "anchor_err_deg": round(math.degrees(self.anchor_err), 1)}

        if action == "announce":
            # deterministic state announcements from OTHER stack processes
            # (the facade's proposal lifecycle) — same toggle, same dedup
            self.announce(str(p.get("key", "x")), str(p.get("text", ""))[:120],
                          float(p.get("min_gap_s", 8.0)))
            return {"status": "ok"}

        if action == "voice_cfg":
            for k in ("voice", "speed", "volume"):
                if k in p and p[k] is not None:
                    self.voice_pref[k] = (float(p[k]) if k != "voice"
                                          else str(p[k]))
            if p.get("volume") is not None and hasattr(self, "_audio"):
                try:
                    self._audio.SetVolume(int(p["volume"]))
                except Exception:  # noqa: BLE001
                    pass
            return {"status": "ok", "voice_pref": dict(self.voice_pref),
                    "announce": self.announce_on}

        if action == "listen":
            # The listen tool's capture: bounded capture on the Thor ->
            # gain -> local ASR (the stt unit). Bounded, never a background
            # session: the robot cannot hear itself speak if it only listens
            # when asked.
            # OFF THE REQUEST LOOP. Run inline, a missing mic device wedges
            # the whole single-threaded REP server — say, telemetry and HALT
            # all stop answering. Audio must never be able to do that: the
            # capture runs in a worker thread with a hard deadline, and the
            # reply is whatever is ready by then....and NOT JOINED ON THE
            # REP THREAD either. A join holds this REP for the whole
            # recording, so a listen during a walk blocks the very
            # heartbeats the executor's deadman watches — the walk aborts
            # with "client heartbeat lost" because the robot is busy
            # listening. Same shape as the facade: start, return, poll
            # listen_result.
            import threading as _th
            if self._listen.get("running"):
                return {"status": "error",
                        "message": "already listening — poll listen_result"}
            secs = max(1.0, min(20.0, float(p.get("seconds", 6.0))))
            box = {"running": True, "t0": time.monotonic(), "seconds": secs,
                   "res": None}
            self._listen = box

            def _cap() -> None:
                import json as _json
                import subprocess
                try:
                    # never transcribe our own voice: `say` is fire-and-forget,
                    # so a say→listen pair would record the robot's question.
                    # Wait out _speak_until, bounded.
                    wait = float(getattr(self, "_speak_until", 0.0)) - time.monotonic()
                    if wait > 0:
                        time.sleep(min(wait, 12.0))
                    from pathlib import Path as _Path
                    mic = (_Path(__file__).resolve().parents[3]
                           / "scripts/g1/mic_capture.py")
                    out = subprocess.run(
                        ["/usr/bin/python3", str(mic), "--seconds", str(secs)],
                        capture_output=True, text=True, timeout=secs + 60)
                    line = (out.stdout or "").strip().splitlines()
                    box["res"] = _json.loads(line[-1]) if line else {}
                except Exception as e:  # noqa: BLE001
                    box["res"] = {"error": f"{type(e).__name__}: {e}"}
                finally:
                    box["running"] = False

            _th.Thread(target=_cap, daemon=True).start()
            return {"status": "ok", "listening": True, "seconds": secs}

        if action == "listen_result":
            box = self._listen
            if not box:
                return {"status": "error", "message": "no listen started"}
            if box.get("running"):
                if time.monotonic() - box["t0"] > box["seconds"] + 70:
                    box["running"] = False
                    return {"status": "error",
                            "message": "capture timed out (mic device "
                                       "hung?) — the drive stayed "
                                       "responsive"}
                return {"status": "ok", "listening": True,
                        "elapsed": round(time.monotonic() - box["t0"], 1)}
            res = box.get("res") or {}
            if res.get("error"):
                return {"status": "error", "message": res["error"]}
            return {"status": "ok", "listening": False, **res}

        # (Adding actions: append near the end of handle(), never add a
        # second branch for an existing action — the first match wins, so a
        # second branch is unreachable.)

        if action == "set_announce":
            self.announce_on = bool(p.get("on", True))
            return {"status": "ok", "announce": self.announce_on}

        if action == "say":
            # G1 speaker (audiohub over the DDS this process already holds).
            # Speech is not motion: allowed disarmed. Engine ladder:
            # PIPER on the Thor (neural TTS, clearly better than the
            # firmware voice) synthesized to PCM and streamed to the head
            # speaker via START_PLAY — the path a beep test validates —
            # with the firmware's TtsMaker as fallback (piper missing,
            # synthesis error, or params force engine="firmware").
            text = str(p.get("text", "")).strip()[:300]
            if not text:
                return {"status": "error", "message": "say needs text"}
            try:
                if not hasattr(self, "_audio"):
                    from unitree_sdk2py.g1.audio.g1_audio_client import (
                        AudioClient,
                    )
                    self._audio = AudioClient()
                    self._audio.SetTimeout(10.0)
                    self._audio.Init()
                vol = p.get("volume", self.voice_pref.get("volume"))
                if vol is not None:
                    self._audio.SetVolume(int(vol))
                # STOP_PLAY first, always: a stuck stream holds the audio
                # channel and everything queues behind it silently
                # (code 0 'successes', nothing audible).
                try:
                    self._audio._Call(1004, "{}")  # noqa: SLF001
                except Exception:  # noqa: BLE001
                    pass
                # when the robot will be done talking: listen waits it out, so
                # a say->listen pair never records the robot's own voice
                self._speak_until = time.monotonic() + 8.0 + len(text) / 12.0

                # PLAYBACK ON A WORKER, REPLY NOW: this handler
                # runs on the drive's ONLY REP thread, and _play_pcm paces
                # the stream in real time — a 300-char say holds the thread
                # ~20 s, and a deck HALT would queue silently behind the
                # robot's own sentence. The same rule as listen(): the
                # stop verb's promise is that it is always
                # available. The lock serializes against announce()'s
                # already-threaded says so two utterances cannot
                # interleave on the audio channel.
                if not hasattr(self, "_audio_lock"):
                    self._audio_lock = threading.Lock()

                def _speak(text=text, p=dict(p)):
                    with self._audio_lock:
                        try:
                            if p.get("engine", self.tts_engine) == "piper":
                                pcm = self._piper_pcm(
                                    text,
                                    speed=p.get("speed",
                                                self.voice_pref.get("speed")),
                                    voice=p.get("voice",
                                                self.voice_pref.get("voice")))
                                if pcm is not None:
                                    self._play_pcm(pcm)
                                    self._speak_until = (time.monotonic()
                                                         + 0.4)
                                    return
                            # firmware fallback — speaker_id 1 renders
                            # English (0 is the Chinese engine: English
                            # came out as noise)
                            self._audio.TtsMaker(text,
                                                 int(p.get("speaker_id", 1)))
                        except Exception:  # noqa: BLE001
                            pass
                threading.Thread(target=_speak, daemon=True).start()
                return {"status": "ok", "engine": "queued", "text": text}
            except Exception as e:  # noqa: BLE001
                return {"status": "error", "message": f"tts failed: {e}"}

        if action == "stop":  # always accepted; cancels job, executor idles
            self._grippers_fire("halt")  # the agent's halt lands here: the jaws freeze too
            with self._lock:
                prev = self.job
                had = prev is not None
                if had:
                    prev.cancelled = True
                self.job = None
                if had:
                    self.last_result = {"status": "stopped"}
                UB_HOLD["pose"] = None      # the agent's halt() lands here: no held pose survives
                # the arms go home gently
                self._recover_arms_locked("stop")
            return {"status": "ok", "stopped_job": had}

        if action == "gripper_release":  # tokenless: the operator's one tap per side
            side = str(p.get("side", "right"))
            link = getattr(self, "grippers", {}).get(side)
            if link is None:
                return {"status": "error",
                        "message": f"no {side} gripper on this drive (--grippers)"}
            with self._lock:
                seq = self._grip_stamp_locked()  # a close authorized before this tap is refused
            link.fire("release", {"seq": seq})
            return {"status": "ok", "side": side, "sent": "release", "seq": seq}

        if action == "gripper":  # token-gated (DRIVE_TOKEN_REQUIRED): every jaw motion
            side = str(p.get("side", "right"))
            verb = str(p.get("verb", ""))
            link = getattr(self, "grippers", {}).get(side)
            if link is None:
                return {"status": "error",
                        "message": f"no {side} gripper on this drive (--grippers)"}
            if verb not in GRIPPER_VERBS:
                return {"status": "error",
                        "message": f"gripper verb must be one of {sorted(GRIPPER_VERBS)}"}
            st = link.state()
            with self._lock:  # judged and stamped together: a later stop gets a later stamp
                why = self._guard_gripper()
                epoch = self._grip_stamp_locked()
            if why is None and (st.get("stale") or st.get("instance") is None):
                why = (f"the {side} gripper service is not answering (no fresh telemetry): "
                       "start it (just groot-gripper-service motion)")
            if why:
                return {"status": "error", "message": why}
            params = {k: p[k] for k in GRIPPER_PARAMS if k in p}
            params["epoch"] = epoch
            params["instance"] = st["instance"]  # refused if the service restarted since
            link.submit(verb, params, token=True)  # in order, off this REP thread
            return {"status": "ok", "side": side, "queued": verb, "epoch": epoch,
                    "message": "sent to the gripper service; its outcome is in get_state "
                               f"grippers.{side}.last_command"}

        if action in ("halt", "estop"):  # always accepted: disarm, keep standing
            self.announce("halt", "Halting.", min_gap_s=3.0)
            self._halt(str(p.get("source", "api")))
            return {"status": "ok", "tier": "halt"}

        if action == "kill":  # always accepted: cut control — robot goes down
            self._kill(str(p.get("source", "api")))
            return {"status": "ok", "tier": "kill"}

        if action == "sonic_load":
            # a person starts SONIC in a terminal of their own (its 'O' key in reach); a drive
            # launched with --keep-external-sonic (every unit and recipe) never spawns one
            if self.keep_external:
                return {"status": "error", "message":
                        "SONIC is started by a person in a terminal of their own "
                        "(--keep-external-sonic): the drive never loads it — "
                        "`just groot-sonic-cmd` prints the launch line"}
            if not self.allow_motion or not self.armed:
                return {"status": "error", "message":
                        "loading SONIC requires --allow-motion and armed (it takes "
                        "over rt/lowcmd; never run alongside the teleop stack)"}
            return self.supervisor.load()

        if action == "sonic_unload":  # graceful: stop control first, then terminate
            with self._lock:
                self.job = None
            if self.sonic_started:
                self.link.send(wire.command(start=False, stop=True, planner=True))
                self.sonic_started = False
                time.sleep(0.5)
            return self.supervisor.unload()

        if action == "sonic_status":
            return {"status": "ok", **self.supervisor.status()}

        if action == "arm":
            if not self.allow_motion:
                return {"status": "error",
                        "message": "server started without --allow-motion"}
            twin = self._twin_cross_wiring()
            if twin:
                return {"status": "error", "message": twin}
            self.armed = True
            return {"status": "ok", "armed": True}

        if action == "disarm":
            with self._lock:
                self.job = None
            self.armed = False
            return {"status": "ok", "armed": False}

        if action == "sonic_start":
            if not self.armed:
                return {"status": "error", "message": "not armed"}
            # Pre-start liveness. `connected` counts only per-tick g1_debug,
            # which by definition does not flow until AFTER start — so using it
            # as the pre-start gate is circular, and on an externally launched
            # SONIC (--keep-external-sonic, where supervisor.loaded is always
            # False) it would reject every start. `alive` counts ANY:5557 topic,
            # including the ~0.7 Hz robot_config heartbeat that a loaded-but-
            # idle SONIC publishes, which is the signal we actually want here.
            if not (self.supervisor.loaded or self.link.connected
                    or self.link.alive):
                return {"status": "error", "message":
                        "SONIC not running (load it, or launch the deploy binary)"}
            # ZMQ PUB drops silently with no subscriber: a start sent while the
            # binary is still deserializing TRT engines is LOST (verified on the
            # robot: a START pressed mid-init never raises the robot). Refuse
            # until its log says Init Done; force=true overrides if the marker
            # ever changes upstream.
            if (self.supervisor.loaded and not self.supervisor.init_done
                    and not p.get("force")):
                return {"status": "error", "message":
                        "SONIC still initializing (TRT load) — retry after "
                        "'Init Done' appears in sonic_status log_tail"}
            if odom is None or not odom["fresh"]:
                return {"status": "error", "message": "odometry stale/absent"}
            # WHEN DOES SONIC RE-ANCHOR? It differs by binary generation, and
            # getting it wrong rotates every subsequent command.
            #
            # thor (`main`): anchors ONCE per process at its first command{start};
            # repeated starts are ignored binary-side (measured on the robot).
            # Re-capturing there would inject the accumulated heading change as
            # frame error (~140 deg after a battery run).
            #
            # legacy (`deploy_backup`): a fresh start+planner=True RE-ANCHORS.
            # nav_eval relies on exactly this — _reinit_planner (stop planner ->
            # 1 s -> re-init) exists to reset the heading reference, and
            # _init_planner documents the capture happening on the next control
            # tick after start.
            #
            # Keying only on pid is wrong for BOTH halves of this setup: with
            # --keep-external-sonic the key is the constant string "external", so
            # a human relaunching SONIC would never re-bind the anchor. Measured on
            # hardware after a KILL + relaunch: anchor_yaw +15.1 deg
            # vs odom -127.2 deg, a 142 deg frame error — a commanded +120 deg
            # (LEFT) came out as -22 deg and the robot turned RIGHT.
            pid = self.supervisor.status().get("pid") or "external"
            reanchor = (self.link.codec != "thor"
                        or getattr(self, "_anchor_bound_pid", None) != pid)
            if reanchor:
                self.anchor_yaw = odom["yaw"]  # SONIC anchors its world frame at start
                self.anchor_err = 0.0  # fresh planner start = fresh anchor
                self._face_target = None  # rotate-evidence gate restarts with the anchor
                self.anchor_suspect = False
                self._anchor_bound_pid = pid
            # skip log history: only lines after this (re)start can be faults
            self._log_scanned = self.supervisor.status().get("log_lines", 0)
            self.link.send(wire.command(start=True, stop=False, planner=True))
            self.sonic_started = True
            # Block until the binary has captured its zero-yaw reference. Any
            # facing command that races this capture is applied against the OLD
            # reference and spins the robot (see START_SETTLE_S). Holding the
            # request open is deliberate: it makes the UI's START button
            # unable to return before the robot is safe to command.
            time.sleep(START_SETTLE_S)
            return {"status": "ok", "anchor_yaw": self.anchor_yaw}

        if action == "sonic_stop":  # always allowed
            # STOP must HALT MOTION, never end control. On the thor build
            # stop=true means "requesting input exit" and terminates SONIC —
            # so on a standing robot this button would cut control and drop it,
            # then leave the UI in SONIC IDLE where START does nothing because
            # the binary is gone. Go silent instead and let SONIC's own 1 s
            # planner-staleness watchdog settle into balance-stand.
            #
            # On legacy, stop=true IS a motion stop, so it stays correct there.
            with self._lock:
                self.job = None
            if self.link.codec == "thor":
                self.link.silence()
            else:
                self.link.send(wire.command(start=False, stop=True, planner=True))
                self.sonic_started = False
            return {"status": "ok"}

        if action == "move_delta":
            err = self._guard_motion()
            if err:
                return {"status": "error", "message": err}
            dx, dy = float(p.get("dx", 0)), float(p.get("dy", 0))
            # ASKED FOR, not defaulted to. `p.get("dtheta_deg", 0)` cannot tell
            # "face straight ahead" from "I did not mention facing", and the
            # difference is a pirouette at the end of every leg.
            dtheta = math.radians(float(p.get("dtheta_deg") or 0.0))
            want_yaw = p.get("dtheta_deg") is not None
            if math.hypot(dx, dy) > DELTA_MAX_M:
                return {"status": "error",
                        "message": f"|delta| > {DELTA_MAX_M} m budget"}
            if abs(dtheta) > math.radians(DTHETA_MAX_DEG):
                return {"status": "error",
                        "message": f"|dtheta| > {DTHETA_MAX_DEG} deg budget"}
            err = self._ensure_planner()
            if err:
                return err
            odom = self.odom.snapshot()  # re-read after possible restart
            with self._lock:
                self.job = MoveDeltaJob(odom, dx, dy, dtheta,
                                        enforce_yaw=want_yaw)
                self.last_result = None
            return {"status": "ok", "accepted": {"dx": dx, "dy": dy,
                                                 "dtheta_deg": math.degrees(dtheta)}}

        # These re-enter handle() to reuse move_delta's clamp/guard/submit
        # body. The token is popped at the TOP of handle(), so the inner
        # dict must carry it again or a correctly-authenticated turn_by
        # would refuse itself at the inner move_delta (which is in
        # DRIVE_TOKEN_REQUIRED) — which breaks every turn-in-place on the
        # gated stack. Re-attaching self._auth_token is right: the CALLER
        # already proved authority at the outer boundary; this is the same
        # request continuing, not a new one.
        def _reenter(inner: dict) -> dict:
            tok = getattr(self, "_auth_token", None)
            if tok:
                inner = {**inner, "token": tok}
            return self.handle("move_delta", inner)

        if action == "upper_body_traj":
            # an agent-authored upper-body trajectory, validated by the device
            # server against the MuJoCo model; this is the belt — caps, standing-still, one job.
            # A stage chain: over an arm job that is KEEPING its pose the next stage
            # SPLICES — the guard admits it, row 0 is gated against the kept pose, and the keeping
            # job is superseded under the lock as a follow_path splice is. keep_s asks for a keep
            # of this job's own after its tail (clamped to UB_KEEP_MAX_S, echoed in accepted).
            # `over`: the caller names the kept job it expects to
            # splice over (the previous arm stage's tag), and the motion is refused unless a job
            # in phase 'keeping' carries that tag — HERE, and again under the lock below. The
            # facade checks the keep before it submits, but that is a check-then-act across two
            # processes: a keep expiring in the round trip would leave the guard admitting a FRESH
            # job (no keeping job to splice, UB_HOLD None for a non-last stage, so no row-0 gate),
            # and the lift would play from SONIC's relaxed idle, the arm swinging out
            # through the reach pose with the object in the jaws. The drive's state is the
            # authority; without `over` (a stage-less motion) nothing changes.
            # Asked BEFORE the guard: a keep that ended on the executor's tick is still installed
            # for the microseconds until the executor drops it under the lock, and the guard
            # would answer the splice 'a motion job is already active' where the keep-gone text
            # is the truth
            over = p.get("over")
            over = None if over is None else str(over)
            err = self._over_gone(over)
            if err:
                return {"status": "error", "message": err}
            err = self._guard_motion(splice="upper_body")
            if err:
                return {"status": "error", "message": err}
            rows = p.get("rows") or []
            if not (2 <= len(rows) <= UB_MAX_ROWS) or any(len(r) != 18 for r in rows):
                return {"status": "error",
                        "message": f"rows must be 2..{UB_MAX_ROWS} entries of [t_s, 17 targets]"}
            try:
                ts = [float(r[0]) for r in rows]
            except (TypeError, ValueError):
                return {"status": "error", "message": "non-numeric row"}
            try:
                flat = [float(v) for r in rows for v in r]
            except (TypeError, ValueError):
                return {"status": "error", "message": "non-numeric row"}
            if not all(math.isfinite(v) for v in flat):
                return {"status": "error", "message": "rows contain NaN or inf"}
            if any(abs(v) > math.pi for r in rows for v in r[1:]):
                return {"status": "error", "message": "a joint target lies beyond ±π rad"}
            if ts[0] < 0 or any(b <= a for a, b in zip(ts, ts[1:])) or ts[-1] > UB_MAX_S:
                return {"status": "error",
                        "message": f"t must increase from >= 0 and end <= {UB_MAX_S} s"}
            try:
                if isinstance(p.get("keep_s"), bool):
                    raise TypeError("keep_s")   # float(True) is 1.0: a 1 s keep nobody asked for
                keep_s = float(p.get("keep_s") or 0.0)
            except (TypeError, ValueError):
                return {"status": "error", "message": "non-numeric keep_s"}
            job = self.job
            keeping = isinstance(job, UpperBodyJob) and job.phase == "keeping"
            cur = list(job._last) if keeping else (
                list(UB_HOLD["pose"]) if UB_HOLD["pose"] else None)
            if cur is not None:
                # a kept pose is what the arms are streamed at, a held pose what they are commanded
                # to; row 0 must start there. Without either the arms sit in SONIC's own idle pose,
                # which the device validator compares against the MEASURED joints (measured on
                # the rope: comparing against this process's default snaps both arms and the
                # waist at every onset). A refused splice leaves the keep running: the arm stays
                # where it is and the facade re-issues or denies
                dev = max(abs(float(a) - b) for a, b in zip(rows[0][1:], cur))
                if dev > UB_START_TOL:
                    what = "kept" if keeping else "held"
                    return {"status": "error",
                            "message": (f"row 0 must start at the {what} pose ({dev:.2f} rad off); "
                                        f"{what}: {[round(v, 3) for v in cur]}")}
            odom = self.odom.snapshot()
            if odom is None or math.hypot(odom["velocity"][0], odom["velocity"][1]) > 0.08:
                return {"status": "error", "message": "upper-body motion only while standing still"}
            err = self._ensure_planner()    # a no-op over a keep: nothing went silent
            if err:
                return err
            odom = self.odom.snapshot()
            hold = bool(p.get("hold", False))
            tag = str(p.get("tag") or "upper_body")
            with self._lock:
                old = self.job
                spliced = isinstance(old, UpperBodyJob) and old.phase == "keeping"
                # the check the early one cannot close: the executor drops an expired keep
                # under THIS lock, so only here is "still keeping" the same fact as "spliced"
                err = self._over_gone(over)
                if err:
                    return {"status": "error", "message": err}
                if spliced:
                    # the superseded stage's result (kept_s, 'superseded') is what the facade's
                    # watcher reads; the new job continues its stream from the kept pose
                    old.supersede(time.monotonic())
                    self.last_result = old.result
                elif getattr(old, "recover", False):
                    old.cancelled = True  # the way home gives way; nothing of it is kept
                self.job = UpperBodyJob(odom, rows, hold=hold, tag=tag, keep_s=keep_s,
                                        seed=old if spliced else None)
                if not spliced:
                    self.last_result = None
            print(f"[drive] upper_body_traj {len(rows)} rows {ts[-1]:.1f}s hold={hold} "
                  f"keep_s={self.job.keep_s}"
                  + (f" spliced over '{old.tag}'" if spliced else ""), flush=True)
            return {"status": "ok", "spliced": spliced,
                    "accepted": {"rows": len(rows), "duration_s": ts[-1], "hold": hold,
                                 "keep_s": self.job.keep_s}}

        if action == "upper_body_release":  # always allowed: releasing the arms is de-escalation
            # a keep ends here too — the chain's last gripper stage is done and the arms
            # go home gently through the recovery motion (the jaws are untouched: no gripper
            # verb rides a release). Under the lock like a stop, and the job is marked cancelled
            # so a tick already in flight cannot park the hold this tap clears.
            # `over`: the kept job's tag whose keep this release ends
            # (the same word as upper_body_traj's splice field: the facade's
            # 'stage:<chain_id>:<k>:<name>', the chain named by its card's slot t, compared
            # whole — a bare 'stage:k:name' would be one word for two chains' 'present' stages,
            # and an old chain's release would end the newer keep). With it the
            # keep is ended — and UB_HOLD cleared — ONLY if a KEEPING job carries that tag: on the
            # unconditional path a chain watcher's release landing after the slot moved on would
            # end the keep of a NEWER card's arm job (its card still approved). Without
            # `over` the operator's and the agent's release stays unconditional.
            over = p.get("over")
            over = None if over is None else str(over)
            with self._lock:
                job = self.job
                ended = isinstance(job, UpperBodyJob) and job.phase == "keeping"
                if over is not None and not (ended and job.tag == over):
                    print(f"[drive] upper_body_release over={over!r}: no keep of that tag "
                          f"(keeping {job.tag!r})" if ended else
                          f"[drive] upper_body_release over={over!r}: no keep of that tag",
                          flush=True)
                    return {"status": "ok", "released": False, "keep_ended": False,
                            "reason": "no keep of that tag"}
                if ended:
                    job.cancelled = True
                    job.end_keep(time.monotonic())
                    self.last_result = job.result
                    self.job = None
                UB_HOLD["pose"] = None
                # released arms go home gently, not in SONIC's one-motion relax
                if self.job is None:
                    self._recover_arms_locked("release")
            return {"status": "ok", "released": True, "keep_ended": ended}

        if action == "move_forward":
            return _reenter({"dx": p.get("distance_m", 0.25)})

        if action == "turn_by":
            return _reenter({"dtheta_deg": p.get("degrees", 0)})

        if action == "set_gait":
            # gait regime for motion frames; frozen mid-job (a mode flip mid-
            # stride = fresh SONIC clip at momentum). Motion itself stays
            # gated by the arm chain — this only selects which band jobs use.
            if self.job is not None:
                return {"status": "error",
                        "message": "job active — gait is frozen mid-job"}
            g = globals()
            m = str(p.get("mode", "slow_walk")).lower()
            if m == "walk":
                spd = float(p.get("speed", GAIT_WALK_SPEED))
                g["GAIT_WALK_SPEED"] = min(max(spd, WALK_SPEED_MIN), WALK_SPEED_MAX)
                g["GAIT_MODE"] = wire.MODE_WALK
            elif m == "slow_walk":
                g["GAIT_MODE"] = wire.MODE_SLOW_WALK
            else:
                return {"status": "error",
                        "message": f"unknown gait '{m}' (slow_walk|walk)"}
            print(f"[drive] gait -> {m}"
                  + (f" @ {GAIT_WALK_SPEED} m/s" if m == "walk" else ""), flush=True)
            return {"status": "ok", "gait": m,
                    "walk_speed": GAIT_WALK_SPEED if m == "walk" else None}

        if action == "get_tunables":
            g = globals()
            return {"status": "ok", "tunables":
                    {k: g[k] for k in TUNE_LIMITS},
                    "limits": {k: list(v) for k, v in TUNE_LIMITS.items()}}

        if action == "set_tunables":
            # Calibration API: override whitelisted tunables at
            # runtime (profile restarts cost a SONIC reload). Values are
            # CLAMPED to TUNE_LIMITS — a runaway tuner cannot raise speed
            # ceilings or defeat safety windows. Refused mid-job.
            if self.job is not None:
                return {"status": "error",
                        "message": "job active — tunables are frozen mid-job"}
            values = p.get("values") or {}
            g = globals()
            applied, clamped = {}, []
            for k, v in values.items():
                if k not in TUNE_LIMITS:
                    return {"status": "error", "message":
                            f"'{k}' is not runtime-tunable (see get_tunables)"}
                lo, hi = TUNE_LIMITS[k]
                vv = type(g[k])(v)
                if not lo <= vv <= hi:
                    clamped.append(k)
                    vv = type(g[k])(min(max(vv, lo), hi))
                g[k] = vv
                applied[k] = vv
            if applied:
                print(f"[drive] tunables set: {applied}"
                      + (f" (clamped: {clamped})" if clamped else ""), flush=True)
            return {"status": "ok", "applied": applied, "clamped": clamped}

        if action == "follow_path":
            # Streaming waypoint chaser (receding horizon). params:
            #   waypoints: [[x, y], ...] in the BODY frame of the anchor pose
            #   anchor:    {"x", "y", "yaw"} odom pose at observation capture
            #              (staleness correction); default = current odom pose
            #   tag:       free-form id echoed in the result (chunk bookkeeping)
            # A follow_path while another follow_path is active SPLICES: the new
            # chunk supersedes the remainder mid-stride (no settle pause).
            err = self._guard_motion(splice=True)
            if err:
                return {"status": "error", "message": err}
            wps = p.get("waypoints") or []
            if not (1 <= len(wps) <= PATH_MAX_WAYPOINTS) or any(
                    len(wp) not in (2, 3) for wp in wps):
                return {"status": "error", "message":
                        f"waypoints must be 1..{PATH_MAX_WAYPOINTS} "
                        "[x, y] or [x, y, yaw_deg] entries"}
            anchor = p.get("anchor") or {"x": odom["position"][0],
                                         "y": odom["position"][1],
                                         "yaw": odom["yaw"]}
            ax, ay = float(anchor["x"]), float(anchor["y"])
            ayaw = float(anchor["yaw"])
            pts = []
            yaws = []          # per-waypoint odom yaw (viz), None where absent
            yaw_target = None  # last commanded yaw wins (the yaw AT the goal)
            for wp in wps:
                bx, by = rot((float(wp[0]), float(wp[1])), ayaw)
                pts.append((ax + bx, ay + by))
                if len(wp) == 3:  # anchor-relative deg, positive = LEFT (CCW)
                    yaw_target = wrap(ayaw + math.radians(float(wp[2])))
                    yaws.append(round(math.degrees(yaw_target), 1))
                else:
                    yaws.append(None)
            length = sum(math.dist(pts[i - 1], pts[i]) for i in range(1, len(pts)))
            entry = math.hypot(pts[0][0] - odom["position"][0],
                               pts[0][1] - odom["position"][1])
            if length + entry > PATH_MAX_LEN_M:
                return {"status": "error", "message":
                        f"path length {length:.2f} m + entry {entry:.2f} m "
                        f"> {PATH_MAX_LEN_M} m budget"}
            err = self._ensure_planner()
            if err:
                return err
            odom = self.odom.snapshot()  # re-read after possible restart
            with self._lock:
                spliced = isinstance(self.job, FollowPathJob)
                if spliced:
                    self.job._finish("superseded", odom)
                    self.last_result = self.job.result
                self.job = FollowPathJob(odom, pts,
                                         tag=str(p.get("tag", "")),
                                         yaw_target=yaw_target)
                self.job.yaws = yaws
                if not spliced:
                    self.last_result = None
            return {"status": "ok", "spliced": spliced,
                    "accepted": {"waypoints": len(pts),
                                 "path_len_m": round(length, 3),
                                 "entry_m": round(entry, 3),
                                 "final_yaw_deg": (round(math.degrees(yaw_target), 1)
                                                   if yaw_target is not None else None)}}

        if action == "set_velocity":
            err = self._guard_motion()
            if err:
                return {"status": "error", "message": err}
            err = self._ensure_planner()
            if err:
                return err
            odom = self.odom.snapshot()  # re-read after possible restart
            with self._lock:
                self.job = SetVelocityJob(float(p.get("vx", 0)), float(p.get("vy", 0)),
                                          float(p.get("vyaw", 0)),
                                          float(p.get("duration_s", 1.0)))
                self.last_result = None
            return {"status": "ok"}

        return {"status": "error", "message": f"unknown action '{action}'"}

    def serve(self) -> None:
        def _shutdown(signum, _frame):
            print(f"[drive] signal {signum} — stopping control, unloading SONIC",
                  flush=True)
            try:
                with self._lock:
                    self.job = None
                if self.sonic_started:
                    self.link.send(wire.command(start=False, stop=True, planner=True))
                    self.sonic_started = False
                    time.sleep(0.5)
                self.supervisor.unload(timeout_s=5)
            finally:
                os._exit(0)

        signal.signal(signal.SIGINT, _shutdown)   # Ctrl+C in the launch terminal
        signal.signal(signal.SIGTERM, _shutdown)  # pkill / cleanup_predecessors
        while True:
            try:
                req = self.rep.recv_json()
                resp = self.handle(str(req.get("action", "")), req.get("params") or {})
            except Exception as e:  # never leave the REP socket un-replied
                resp = {"status": "error", "message": f"{type(e).__name__}: {e}"}
            self.rep.send_json(resp)


def policy_fields(decoded) -> dict | None:
    """The two codecs' `decode_state` differ in shape — sonic_wire returns the
    map, thor_wire returns (topic, map). Normalise to the map, or None."""
    if isinstance(decoded, tuple) and len(decoded) == 2:
        decoded = decoded[1]
    return decoded if isinstance(decoded, dict) else None


def body_frame(body: dict, odom: dict | None, t: float) -> dict:
    """One `state` message for the body wire: the lowstate body
    sample plus the firmware odometry position, stamped with the publish
    time. Pure — the loop below only adds the sockets."""
    out = dict(body)
    out["t_pub"] = t
    pos = (odom or {}).get("position")
    if pos is not None:
        out["odom_position"] = [float(v) for v in pos[:3]]
        yaw = (odom or {}).get("yaw")
        if yaw is not None:
            out["odom_yaw"] = float(yaw)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5562)
    ap.add_argument("--body-port", type=int, default=5573,
                    help="body PUB: [b'state', json] with the 29 "
                         "joint positions + IMU at --body-hz, and [b'sonic', "
                         "json] with the decoded policy state. 0 disables.")
    ap.add_argument("--body-hz", type=float, default=20.0)
    ap.add_argument("--sonic-port", type=int, default=5556)
    ap.add_argument("--sonic-state-port", type=int, default=5557)
    ap.add_argument("--wire", choices=("legacy", "thor"), default="legacy",
                    help="SONIC command protocol. 'legacy' = the "
                         "g1_deploy_onnx_ref build ([topic][1280 B header][f32], "
                         "one-shot). 'thor' = the msgpack deploy build "
                         "([topic][msgpack map], f64, streamed at 50 Hz). "
                         "Sending the wrong one is not silent: the binary logs "
                         "'top-level is not MAP' and ignores every command.")
    ap.add_argument("--iface", default="",
                    help="robot DDS NIC. Empty = auto-detect the one on "
                         "192.168.123.x. "
                         "A wrong iface does not error — DDS just never "
                         "receives, which looks like a dead robot.")
    ap.add_argument("--auth-token-file", default="",
                    help="capability token gating the escalation verbs "
                         "(DRIVE_TOKEN_REQUIRED). Absent/missing = gating "
                         "disabled (sim/dev). Real stack: ~/.asena/gate_token")
    ap.add_argument("--grippers", default="",
                    help="YAM gripper services this drive gateways, e.g. 'right' or 'right,left'"
                         ": the stop tiers reach them and get_state reports them")
    ap.add_argument("--allow-motion", action="store_true",
                    help="permit arming; without this flag all motion is refused")
    ap.add_argument("--keep-external-sonic", action="store_true",
                    help="do not kill a pre-existing g1_deploy process at startup "
                         "(human-terminal SONIC mode)")
    ap.add_argument("--sim", default=None, metavar="MUJOCO_SOCKET",
                    help="digital-twin mode: read odometry from the MuJoCo "
                         "twin's sim loop at this ZMQ socket (e.g. "
                         "ipc:///tmp/asena-simloop.sock) instead of DDS; no "
                         "remote. The twin's SONIC subscribes to --sonic-port.")
    ap.add_argument("--profile", default=None,
                    help="tunables profile: a name under profiles/ or a path "
                         "(default: 'sim' when --sim is set, else 'real')")
    args = ap.parse_args()

    # Rebind the wire module for the whole process. Both codecs expose the same
    # names (MODE_*, command, planner_frame, STATE_TOPIC), so every call site
    # is unchanged — only the bytes on the socket differ.
    if args.wire == "thor":
        global wire
        import thor_wire
        wire = thor_wire
        print("[drive] wire protocol: thor_msgpack", flush=True)
    info = apply_profile(args.profile or ("sim" if args.sim else "real"))
    args.profile_world = info["world"]   # "twin" arms the anti-cross-wiring guard
    print(f"[drive] profile: {info['path']} (world={info['world']}, "
          f"{len(info['applied'])} keys)", flush=True)
    if args.sim and info["world"] == "real":
        print("[drive] WARNING: --sim with the 'real' profile — intended?", flush=True)
    cleanup_predecessors(args.keep_external_sonic, port=args.port)
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    DriveServer(args).serve()


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
