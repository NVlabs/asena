"""Upper-body trajectories: the agent authors them, the platform validates them.

SONIC's `upper_body_position` takes 17 joint targets — waist yaw/roll/pitch, then shoulder pitch,
shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw, each left then right — and
tracks them while it keeps balance. The agent may propose ANY motion as a time-stamped trajectory;
this module is the deterministic check that runs before a human ever sees the proposal:

    shape       17 columns (or named joints), monotonic time, duration <= MAX_DURATION_S
    start       row 0 within START_TOL_RAD of the pose the arms are commanded to hold now
    limits      every target inside the model's joint range (with a margin)
    speed       per-joint velocity cap on each segment; at every row (including from rest at
                the first and to rest at the last) the speed may change by at most
                MAX_VEL_JUMP_RAD_S — the honest form of an acceleration cap for a
                piecewise-linear path (a sampled second difference depended on the grid)
    lean        waist roll/pitch bounded — the WBC balances, but we do not ask it to lean far
    collision   MuJoCo self-collision on every 20 Hz sample, legs in the standing pose
    scene       (optional) boxes the agent places around itself in the same body frame —
                a door panel, a jamb, a lever — collide with the same model on the same samples:
                penetrating one refuses; an object marked touch=true reports WHEN the body meets
                it instead (a press is a contact by design). The nearest approach to every object
                comes back in the report.

The refusal names the first violated check, the time and the joint or geom pair — verbatim to the
agent, so a rejected motion is a lesson, not a mystery. The model is the same one the agent
designs in (`refs/robot/`): what passes here is what it checked there.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from capra.device import robot_model

#: SONIC upper_body_position order (backends/g1_real/sonic/drive_server.py UPPER_BODY_POSE), mapped
#: onto the MuJoCo Menagerie joint names
UPPER_BODY_JOINTS: tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)
#: SONIC's own default arms-down pose in that order (nav_eval's UPPER_BODY_DEFAULT)
NEUTRAL: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    0.2,
    0.2,
    0.2,
    -0.2,
    0.0,
    0.0,
    0.9,
    0.9,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)

MAX_DURATION_S = 8.0
#: SONIC's own resting arm pose (SONIC order), MEASURED: the median of 30k still-standing lowstate
#: samples recorded on the robot (per-joint std <= 0.05 rad except the right wrist roll 0.11).
#: Shoulders vertical and rolled out 0.27,
#: yawed inward 0.55, elbows 1.04–1.06, wrists turned; the hands hang 6–9 cm AHEAD of the hip
#: centres, 19 cm out.
#: For design, tests and renders only — the tool starts from the live measured joints.
SONIC_IDLE: tuple[float, ...] = (
    -0.018,
    0.026,
    0.135,  # waist yaw, roll, pitch
    -0.026,
    0.004,  # shoulder pitch L, R
    0.272,
    -0.26,  # shoulder roll L, R
    -0.554,
    0.539,  # shoulder yaw L, R
    1.04,
    1.063,  # elbow L, R
    -0.112,
    -0.336,  # wrist roll L, R
    -0.141,
    0.313,  # wrist pitch L, R
    0.088,
    -0.131,  # wrist yaw L, R
)
#: a body pair already touching in the model at row 0 (the measured pose) may not sink deeper
#: than this along the trajectory
COLLISION_SLACK_M = 0.005
#: sliding onto a neighbour of a link the body already rests against is tolerated no deeper than
#: this (plus the slack), whatever the depth at the start pose
NEIGHBOUR_CAP_M = 0.02
MAX_ROWS = 64
SAMPLE_HZ = 20.0
MAX_VEL_RAD_S = 2.5
MAX_VEL_JUMP_RAD_S = 1.5  # speed change allowed at a row, first and last rows included
MAX_WAIST_LEAN_RAD = 0.35  # roll and pitch
LIMIT_MARGIN_RAD = 0.03
START_TOL_RAD = 0.3  # row 0 vs the currently commanded pose

#: the robot carries a YAM gripper on each wrist: collisions are checked WITH them. The model is
#: built from Menagerie's hand-less g1.xml and
#: refs/robot/gripper_yam.json by capra/device/robot_model.py — the same 29 body joints, the same
#: keyframe, the same wrists — and rebuilt whenever that spec changes.
DEFAULT_MODEL = robot_model.MODEL

#: gripper ORIENTATION, axes in the wrist_yaw_link frame: "fingers" runs from the
#: wrist toward the finger ends (+x); "jaw" is the axis the jaws close along (+y). The jaw is an
#: AXIS, not a direction: the gripper looks the same turned half a turn about its fingers, so
#: [0, 0, 1] and [0, 0, -1] ask for the same thing.
_GRIPPER = robot_model.load_spec()
#: the spec this process runs on: the model file must have been built from exactly this one
_SPEC_HASH = robot_model.spec_hash(_GRIPPER)
FINGERS_AXIS: tuple[float, float, float] = tuple(_GRIPPER["fingers_axis"])
JAW_AXIS: tuple[float, float, float] = tuple(_GRIPPER["jaw_axis"])
ORIENT_KEYS: tuple[str, ...] = ("fingers", "jaw")
UNSIGNED_AXES: tuple[str, ...] = ("jaw",)
#: points on the gripper along `fingers` from the wrist: GRIP between the jaws, where a held object
#: sits (a prior from the spec, not a measured value), TIP the finger ends
GRIP_M = float(_GRIPPER["grip_m"])
TIP_M = float(_GRIPPER["tip_m"])
ANCHORS: dict[str, float] = {"wrist": 0.0, "grip": GRIP_M, "tip": TIP_M}
#: words that fit a hand, not the YAM gripper, answered with the gripper's own
RETIRED_WORDS: dict[str, str] = {
    "palm": "the YAM gripper has no palm: orient with 'fingers' "
    "(wrist toward the finger ends) and 'jaw' (the axis the jaws close along)",
    "fingertip": "the YAM gripper has no fingertips: anchor 'grip' "
    "puts the point between the jaws on the target, 'tip' the finger ends",
}
TOL_DEG = 15.0  # default orientation tolerance per asked axis
W_ROT_M = 0.10  # in the solver a unit of axis error weighs like 10 cm of position error
#: SCENE objects: boxes in the levelled body frame the motion must clear, or may touch
SCENE_MAX_OBJECTS = 16
SCENE_TOL_M = 0.005  # a scene penetration this deep still passes (the model is approximate)
SCENE_MARGIN_M = 0.05  # approaches closer than this are reported as the nearest distance
SCENE_MAX_SIZE_M = 4.0
SCENE_MIN_SIZE_M = 0.005


class TrajectoryError(ValueError):
    """A trajectory the platform will not run; str(err) is the reason the agent receives."""


def normalize(traj: dict, q_now: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """{"t": [...], "q": [[17]...]}  or  {"joints": [names], "t": [...], "q": [[len(joints)]...]}
    -> (t (N,), Q (N,17)) in SONIC order. Joints not named keep `q_now` — the pose the arms are
    commanded to hold right now (NEUTRAL when nothing is held)."""
    if not isinstance(traj, dict):
        raise TrajectoryError("trajectory must be an object with t and q")
    t = np.asarray(traj.get("t", []), dtype=float).ravel()
    q = np.asarray(traj.get("q", []), dtype=float)
    if t.size < 2 or q.ndim != 2 or q.shape[0] != t.size:
        raise TrajectoryError("trajectory needs >= 2 rows: t (N) and q (N x joints), same N")
    if t.size > MAX_ROWS:
        raise TrajectoryError(f"trajectory has {t.size} rows; the cap is {MAX_ROWS}")
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise TrajectoryError("t must start at >= 0 and increase strictly")
    if t[-1] > MAX_DURATION_S:
        raise TrajectoryError(f"trajectory lasts {t[-1]:.1f} s; the cap is {MAX_DURATION_S:.0f} s")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(t)):
        raise TrajectoryError("trajectory contains NaN or inf")
    names = traj.get("joints")
    base = np.asarray(q_now if q_now is not None else NEUTRAL, dtype=float)
    if names is None:
        if q.shape[1] != 17:
            raise TrajectoryError(
                f"q has {q.shape[1]} columns; SONIC upper body has 17 "
                f"({', '.join(UPPER_BODY_JOINTS)})"
            )
        return t, q.copy()
    idx = []
    for n in names:
        if n not in UPPER_BODY_JOINTS:
            raise TrajectoryError(
                f"unknown joint {n!r}; upper-body joints are {', '.join(UPPER_BODY_JOINTS)}"
            )
        idx.append(UPPER_BODY_JOINTS.index(n))
    if q.shape[1] != len(idx):
        raise TrajectoryError("q must have one column per named joint")
    Q = np.tile(base, (t.size, 1))
    Q[:, idx] = q
    return t, Q


def resample(t: np.ndarray, Q: np.ndarray, hz: float = SAMPLE_HZ) -> tuple[np.ndarray, np.ndarray]:
    ts = np.arange(0.0, t[-1] + 1e-9, 1.0 / hz)
    if ts[-1] < t[-1]:
        ts = np.append(ts, t[-1])
    Qs = np.stack([np.interp(ts, t, Q[:, j]) for j in range(Q.shape[1])], 1)
    return ts, Qs


def _joint_limits(model) -> dict[str, tuple[float, float]]:
    import mujoco

    out = {}
    for name in UPPER_BODY_JOINTS:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise TrajectoryError(f"model has no joint {name!r}")
        lo, hi = model.jnt_range[j]
        out[name] = (float(lo), float(hi)) if model.jnt_limited[j] else (-math.pi, math.pi)
    return out


def _contacts(model, data) -> dict[tuple[int, int], float]:
    """Penetration depth (m, positive) per touching body pair.

    Bodies that touch by construction (a joint's own neighbours) are skipped.."""
    out: dict[tuple[int, int], float] = {}
    for c in range(data.ncon):
        con = data.contact[c]
        if con.dist >= 0:
            continue
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if b1 == 0 or b2 == 0:
            continue  # the world = the scene objects: _scene_contacts reports those
        if b1 == b2 or model.body_parentid[b1] == b2 or model.body_parentid[b2] == b1:
            continue  # a joint's own neighbours touch by construction
        key = (min(b1, b2), max(b1, b2))
        out[key] = max(out.get(key, 0.0), float(-con.dist))
    return out


def _tolerated(model, pair: tuple[int, int], depth: float, baseline: dict) -> bool:
    """Is this contact the measured pose's own? A pair the approximate model already shows touching
    at the measured start pose, and the same body sliding onto a kinematic neighbour of the link it
    already rests against, is tolerated up to the depth it already had there plus COLLISION_SLACK_M.
    Anything else — a pair the measured pose does not show, at ANY depth — is a collision (a
    brand-new pair gets no slack at all). (SONIC's measured idle shows no contact at all — the
    rule is a safety net for poses that do, e.g. after a held tuck.)"""
    if pair in baseline:
        return depth <= baseline[pair] + COLLISION_SLACK_M
    a, b = pair
    for (x, y), d0 in baseline.items():
        for mover, rest in ((a, b), (b, a)):
            if mover not in (x, y):
                continue
            touched = y if mover == x else x
            adjacent = (
                model.body_parentid[rest] == touched
                or model.body_parentid[touched] == rest
                or rest == touched
            )
            if adjacent and depth <= min(d0, NEIGHBOUR_CAP_M) + COLLISION_SLACK_M:
                return True
    return False


def _new_contacts(model, data, baseline: dict) -> dict:
    """Contacts at the current data that the measured pose does not explain (see _tolerated)."""
    return {
        pair: d
        for pair, d in _contacts(model, data).items()
        if not _tolerated(model, pair, d, baseline)
    }


def validate(
    traj: dict,
    model_xml: str | Path = DEFAULT_MODEL,
    q_now: list[float] | None = None,
    scene: list | None = None,
) -> dict:
    """Return a report {ok, duration_s, rows, samples, max_vel, max_acc, ...} or raise
    TrajectoryError with the first violation. Requires mujoco + the model; a missing model is a
    TrajectoryError too (the platform will not run what it could not check).

    `scene`: boxes in the levelled body frame — see scene_model() for the format. The
    motion is checked against them on the same 20 Hz samples: a penetration deeper than
    SCENE_TOL_M into an object refuses (the link, the object, the time); an object with
    touch=true instead reports when the body first meets it. The report's "scene" lists every
    object's nearest approach (within SCENE_MARGIN_M) and "scene_text" says it in a line."""
    t, Q = normalize(traj, q_now)
    if q_now is not None:
        dev = np.abs(Q[0] - np.asarray(q_now, dtype=float))
        if dev.max() > START_TOL_RAD:
            j = int(dev.argmax())
            raise TrajectoryError(
                f"start where the arms are: {UPPER_BODY_JOINTS[j]} is commanded to "
                f"{q_now[j]:.2f} rad but row 0 asks {Q[0, j]:.2f} (tolerance {START_TOL_RAD} rad); "
                f"begin your trajectory "
                f"at the current pose {[round(float(v), 3) for v in q_now]}"
            )
    ts, Qs = resample(t, Q)
    # speed on each segment, and the speed CHANGE at each row (rest before the first, rest after
    # the last) — exact from the rows, independent of any sampling grid
    seg_v = np.diff(Q, axis=0) / np.diff(t)[:, None]
    vmax = float(np.abs(seg_v).max()) if seg_v.size else 0.0
    if vmax > MAX_VEL_RAD_S:
        i, j = np.unravel_index(np.abs(seg_v).argmax(), seg_v.shape)
        raise TrajectoryError(
            f"too fast: {UPPER_BODY_JOINTS[j]} moves at {vmax:.2f} rad/s between "
            f"t={t[i]:.2f} and {t[i + 1]:.2f} s (cap {MAX_VEL_RAD_S} rad/s)"
        )
    v_pad = np.vstack([np.zeros((1, 17)), seg_v, np.zeros((1, 17))])
    jumps = np.abs(np.diff(v_pad, axis=0))
    jmax = float(jumps.max()) if jumps.size else 0.0
    if jmax > MAX_VEL_JUMP_RAD_S:
        i, j = np.unravel_index(jumps.argmax(), jumps.shape)
        raise TrajectoryError(
            f"too abrupt: {UPPER_BODY_JOINTS[j]} changes speed by {jmax:.2f} rad/s "
            f"at t={t[i]:.2f} s (cap {MAX_VEL_JUMP_RAD_S} rad/s per row, the first "
            f"and last rows included — start and end at rest, or ramp)"
        )
    # lean
    lean = np.abs(Qs[:, 1:3]).max()
    if lean > MAX_WAIST_LEAN_RAD:
        raise TrajectoryError(
            f"waist leans {math.degrees(lean):.0f}°; the cap is "
            f"{math.degrees(MAX_WAIST_LEAN_RAD):.0f}° (roll and pitch)"
        )
    # limits + self-collision in the model
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover — the Thor installs mujoco for this lane
        raise TrajectoryError(
            "the platform cannot check this motion: mujoco is not installed"
        ) from exc
    xml = _model_path(model_xml, "check this motion")
    # compiled once per process (a cold compile costs 277 ms); with a scene, once per
    # distinct scene (MjSpec, ~40 ms)
    mc = scene_model(xml, scene) if scene else _load(xml)
    model = mc["m"]
    data = mujoco.MjData(model)  # private: validate runs in a worker thread beside the solver
    scene_geoms = mc.get("scene") or {}
    nearest: dict[str, dict] = {}
    limits = _joint_limits(model)
    for k, name in enumerate(UPPER_BODY_JOINTS):
        lo, hi = limits[name]
        bad = np.nonzero((Qs[:, k] < lo + LIMIT_MARGIN_RAD) | (Qs[:, k] > hi - LIMIT_MARGIN_RAD))[0]
        if bad.size:
            raise TrajectoryError(
                f"joint limit: {name} = {Qs[bad[0], k]:.2f} rad at t={ts[bad[0]]:.2f} s "
                f"(allowed {lo + LIMIT_MARGIN_RAD:.2f}..{hi - LIMIT_MARGIN_RAD:.2f})"
            )
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_BODY_JOINTS]
    qadr = [int(model.jnt_qposadr[j]) for j in jids]

    def _pose(row) -> None:
        mujoco.mj_resetData(model, data)
        if model.nkey:
            data.qpos[:] = model.key_qpos[0]  # the standing keyframe: legs as they are on the robot
        for a, v in zip(qadr, row):
            data.qpos[a] = float(v)
        mujoco.mj_forward(model, data)

    # The tolerated contacts are the MEASURED pose's own (q_now): what the approximate model
    # already shows touching where the arms are is the robot's real idle, not a design error (see
    # _tolerated). Not row 0's: START_TOL_RAD lets row 0 sit 0.3 rad from the measurement — far
    # enough to put a wrist 67 mm inside the hip and have that read as "the robot's own idle"
    # (measured in MuJoCo). Without a measurement row 0 is all there is.
    if q_now is not None:
        _pose(np.asarray(q_now, dtype=float))
        baseline = _contacts(model, data)
        first = 0
    else:
        _pose(Qs[0])
        baseline = _contacts(model, data)
        first = 1
    for i in range(first, len(Qs)):
        _pose(Qs[i])
        for pair, depth in _new_contacts(model, data, baseline).items():
            n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pair[0])
            n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pair[1])
            raise TrajectoryError(
                f"self-collision at t={ts[i]:.2f} s: {n1} touches {n2} "
                f"(penetration {depth * 1000:.0f} mm)"
            )
        for hit in _scene_contacts(model, data, scene_geoms):
            rec = nearest.setdefault(
                hit["name"],
                {"min_dist_m": None, "at_s": None, "link": None, "first_touch_s": None},
            )
            if rec["min_dist_m"] is None or hit["dist"] < rec["min_dist_m"]:
                rec.update(min_dist_m=hit["dist"], at_s=float(ts[i]), link=hit["link"])
            if hit["dist"] <= 0.0 and rec["first_touch_s"] is None:
                rec["first_touch_s"] = float(ts[i])
            if not hit["touch"] and hit["dist"] < -SCENE_TOL_M:
                raise TrajectoryError(
                    f"collision at t={ts[i]:.2f} s: {hit['link']} hits {hit['name']} "
                    f"(penetration {-hit['dist'] * 1000:.0f} mm) — keep the motion clear of it, "
                    "or mark the object touch=true if meeting it is the point"
                )
    out = {
        "ok": True,
        "duration_s": round(float(ts[-1]), 2),
        "rows": int(t.size),
        "samples": int(len(ts)),
        "max_vel_rad_s": round(vmax, 2),
        "max_speed_jump_rad_s": round(jmax, 2),
        "max_lean_deg": round(math.degrees(float(lean)), 1),
        "joints": list(UPPER_BODY_JOINTS),
        "final_pose": [round(float(v), 4) for v in Qs[-1]],
    }
    if scene_geoms:
        out["scene"] = _scene_report(scene_geoms, nearest)
        out["scene_text"] = scene_text(out["scene"])
    return out


def _scene_report(scene_geoms: dict, nearest: dict) -> list[dict]:
    """One entry per scene object, in the order given: the nearest approach over the samples
    (None = never within SCENE_MARGIN_M), the link that made it, and for touch objects the
    first moment of contact."""
    out = []
    for g in sorted(scene_geoms, key=lambda k: scene_geoms[k]["order"]):
        ob = scene_geoms[g]
        rec = nearest.get(ob["name"]) or {}
        d = rec.get("min_dist_m")
        out.append(
            {
                "name": ob["name"],
                "touch": bool(ob["touch"]),
                "min_dist_m": None if d is None else round(float(d), 4),
                "at_s": rec.get("at_s"),
                "link": rec.get("link"),
                "first_touch_s": rec.get("first_touch_s"),
            }
        )
    return out


def scene_text(report: list[dict]) -> str:
    """The scene report in one line for a card or a tool result."""
    parts = []
    for ob in report:
        d = ob.get("min_dist_m")
        if d is None:
            parts.append(f"{ob['name']}: clear (> {SCENE_MARGIN_M * 100:.0f} cm)")
        elif ob.get("first_touch_s") is not None:
            parts.append(
                f"{ob['name']}: met at {ob['first_touch_s']:.2f} s ({ob['link']}, "
                f"{max(0.0, -d) * 1000:.0f} mm deep)"
            )
        else:
            parts.append(
                f"{ob['name']}: nearest {d * 100:.1f} cm ({ob['link']}, {ob['at_s']:.2f} s)"
            )
    return "; ".join(parts)


#: the body wire's 29 joints are the MuJoCo model's joints minus the floating base, in model order
BODY_JOINTS_29: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
UB_FROM_BODY = tuple(BODY_JOINTS_29.index(n) for n in UPPER_BODY_JOINTS)


def measured_frame(
    tap, max_age_s: float = 2.0, after_t: float | None = None
) -> tuple[list[float], float] | None:
    """The newest body sample as (17 upper-body joints in SONIC order, its time), or None when
    there is no sample younger than `max_age_s`, or when it is not newer than `after_t`.

    The time is the SAMPLE's: the lowstate capture time the frame carries as "t" (remote.py
    body_from_lowstate; the drive only adds "t_pub"), and only for a wire that carries none the
    tap's receipt time. The drive republishes the latest sample at 20 Hz whether or not a new one
    arrived, so a receipt time is no evidence of a new measurement: judged by it, one frozen
    encoder sample would read as "settled, 0.4 mm". Judged by the capture time, a republished
    sample is not newer than `after_t` and a sample captured long ago is too old, however
    recently it was received. A sampler passes its last stamp as `after_t`, so a repeated
    sample is skipped rather than kept as an arm standing perfectly still."""
    if tap is None:
        return None
    try:
        got = tap.latest("state")
    except Exception:  # noqa: BLE001
        return None
    if not got:
        return None
    meta, _payload, t_rx = got
    import time as _time

    stamp = meta.get("t") if isinstance(meta, dict) else None
    try:
        stamp = float(stamp) if stamp is not None else float(t_rx)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(stamp):
        return None
    if _time.time() - stamp > max_age_s:
        return None
    if after_t is not None and stamp <= after_t:
        return None
    q = meta.get("q")
    if not isinstance(q, list) or len(q) != 29:
        return None
    try:
        return [float(q[i]) for i in UB_FROM_BODY], stamp
    except (TypeError, ValueError):
        return None


def measured_upper_body(tap, max_age_s: float = 2.0) -> list[float] | None:
    """The 17 upper-body joints as the body wire measures them now (SONIC order), or None when no
    fresh body frame is available. This is what a trajectory must start from."""
    got = measured_frame(tap, max_age_s)
    return got[0] if got else None


def as_rows(t: np.ndarray, Q: np.ndarray) -> list[list[float]]:
    """The wire form the drive server takes: [[t_s, q0..q16], ...]."""
    return [[round(float(tt), 3)] + [round(float(v), 4) for v in row] for tt, row in zip(t, Q)]


# ---------------------------------------------------------------------------------------------
# Fast design: hand targets -> a validated pose, and a trajectory between poses.
# The agent says WHERE the hands should be; the geometry is solved here in milliseconds instead of
# a joint-space grid search (which can run for 20 minutes). Everything is checked by
# the same validate() that gates a proposal, so what this returns is what the drive will accept.
# ---------------------------------------------------------------------------------------------

HAND_BODIES = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
#: the frames hand geometry is asked and reported in. "body" is the levelled body frame
#: the arms are designed in: x forward, y left, z up from the floor under the standing keyframe
#: (straight legs, the pelvis level) — it carries the keyframe's stance and the waist the robot
#: holds. "torso" is torso_link: origin at the waist roll/pitch centre (0.836 m above the soles at
#: waist 0 in the model), x forward, y left, z up of the chest. Both arms hang off it and the
#: head-camera calibration reports in it, so a point fixed to it depends on the 7 arm
#: joints alone — no floor, no stance, no waist. It turns with the waist: 7.9° at SONIC_IDLE.
FRAMES: tuple[str, ...] = ("body", "torso")
TORSO_BODY = "torso_link"
#: the floor must be touched by a foot: a body whose name holds one of these
FOOT_WORDS = ("ankle", "foot")
_MODEL_CACHE: dict = {}


def geom_points(m, d, g) -> np.ndarray:
    """World-frame points of geom g at the current pose whose min and max along each axis are the
    geom's exact extent: a mesh's vertices, a box's corners, and for a sphere, capsule, cylinder or
    ellipsoid its extreme point in each of the six axis directions (a plane, height field or SDF
    has no finite extent and gives none)."""
    import mujoco

    G = mujoco.mjtGeom
    t = G(int(m.geom_type[g]))  # a numpy int is never `in` a tuple of these enums
    R = d.geom_xmat[g].reshape(3, 3)
    p = d.geom_xpos[g]
    s = m.geom_size[g]
    if t == G.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        return (R @ m.mesh_vert[v0 : v0 + nv].T).T + p
    if t == G.mjGEOM_BOX:
        C = np.array(
            [[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])]
        )
        return (R @ C.T).T + p
    E = np.vstack([np.eye(3), -np.eye(3)])
    if t == G.mjGEOM_SPHERE:
        return p + float(s[0]) * E
    if t == G.mjGEOM_ELLIPSOID:
        M = R @ np.diag(np.square(s[:3])) @ R.T
        return p + np.array([M @ n / math.sqrt(float(n @ M @ n)) for n in E])
    if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        r, a = float(s[0]), R[:, 2]
        ends = (p + float(s[1]) * a, p - float(s[1]) * a)
        if t == G.mjGEOM_CAPSULE:
            return np.vstack([c + r * E for c in ends])
        pts = []
        for n in E:
            u = n - float(n @ a) * a  # the rim reaches furthest along n's part across the axis
            k = float(np.linalg.norm(u))
            pts += [c + (r * u / k if k > 1e-12 else 0.0) for c in ends]
        return np.array(pts)
    return np.zeros((0, 3))


def model_floor_z(m, d) -> float:
    """The floor under the model at its current pose (the standing keyframe, in _load): the lowest
    point of the robot's COLLISION geometry — a sphere's bottom, a capsule's or cylinder's lower
    end, a box's lowest corner, a mesh's lowest vertex. Not a bounding sphere: geom_rbound encloses
    a long foot mesh from its centre and puts the Menagerie G1's floor 0.108 m under its soles.
    Raises TrajectoryError when the lowest point is not on a foot (FOOT_WORDS): a part
    hanging below the soles means the model or its keyframe is wrong, and so would every height."""
    import mujoco

    best: tuple[float, int] | None = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        pts = geom_points(m, d, g)
        if pts.size and (best is None or float(pts[:, 2].min()) < best[0]):
            best = (float(pts[:, 2].min()), g)
    if best is None:
        raise TrajectoryError("the model has no collision geometry to stand on")
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[best[1]])) or ""
    if not any(w in body for w in FOOT_WORDS):
        raise TrajectoryError(
            f"the model's lowest collision point ({best[0]:.3f} m) is on "
            f"{body or 'an unnamed body'}, not a foot: fix the model or its standing keyframe "
            "before designing in it"
        )
    return best[0]


def _model_path(model_xml, doing: str = "design this motion") -> Path:
    """The model file to compile: relative paths against the repository, the YAM model (re)built
    from refs/robot/gripper_yam.json when it is missing or stale (robot_model.ensure). Fails closed
    when the YAM model on disk was built from another gripper spec than this process loaded — a
    stale file that could not be rebuilt here, or a spec edited after the process started — so the
    geometry and GRIP_M/TIP_M never disagree."""
    p = robot_model.ensure(model_xml)
    if not p.exists():
        raise TrajectoryError(
            f"the platform cannot {doing}: model {p} is missing "
            "(python -m capra.device.robot_model builds it from Menagerie's g1.xml)"
        )
    if p.name == robot_model.MODEL_NAME:
        built = robot_model.model_spec_hash(p)
        if built != _SPEC_HASH:
            raise TrajectoryError(
                f"the platform cannot {doing}: {p.name} was built from gripper spec "
                f"{built or 'unknown'}, this process loaded {_SPEC_HASH} from "
                "refs/robot/gripper_yam.json — rebuild it as the owner of the tree (just "
                "groot-sync-model, or python -m capra.device.robot_model) and restart this process"
            )
    return p


def _load(model_xml):
    """The compiled model, cached per file identity (path, mtime, size): a rebuilt file compiles
    anew, never runs on the old geometry."""
    import mujoco

    p = _model_path(model_xml)
    st = p.stat()
    xml = str(p)
    stamp = (xml, st.st_mtime_ns, st.st_size)
    if stamp not in _MODEL_CACHE:
        for old in [k for k in _MODEL_CACHE if k[0] == xml]:
            del _MODEL_CACHE[old]
        m = mujoco.MjModel.from_xml_path(xml)
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        if m.nkey:
            d.qpos[:] = m.key_qpos[0]
        mujoco.mj_forward(m, d)
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_BODY_JOINTS]
        _MODEL_CACHE[stamp] = {
            "m": m,
            "d": d,
            "z0": model_floor_z(m, d),
            "jids": jids,
            "qadr": [int(m.jnt_qposadr[j]) for j in jids],
            "dadr": [int(m.jnt_dofadr[j]) for j in jids],
            "key": d.qpos.copy(),
            "path": xml,
            "stamp": stamp,
        }
    return _MODEL_CACHE[stamp]


# ---------------------------------------------------------------------------------------------
# Scene objects: the agent's boxes — a door panel, a jamb, a lever — added to the robot
# model's world through MjSpec, so validate() and solve_hands() check the motion against what the
# agent says is there, not only against the robot itself. The frame is the hand-target frame.
# ---------------------------------------------------------------------------------------------

_SCENE_CACHE: dict = {}
_SCENE_CACHE_MAX = 8


def check_scene(scene) -> list[dict]:
    """Normalize a scene: a list of 1..SCENE_MAX_OBJECTS boxes, each
    {"name": str, "center": [x, y, z], "size": [lx, ly, lz], "yaw_deg": 0, "touch": false} in the
    levelled body frame (x forward, y left, z up from the floor; metres; full extents; yaw about
    z). touch=true means meeting this object is intended (a lever to press): contact is reported,
    not refused. Raises TrajectoryError with the reason."""
    if not isinstance(scene, (list, tuple)) or not scene:
        raise TrajectoryError(
            "scene must be a list of boxes: {name, center [x, y, z], size [lx, ly, lz], "
            "yaw_deg?, touch?} in the body frame (x forward, y left, z up from the floor)"
        )
    if len(scene) > SCENE_MAX_OBJECTS:
        raise TrajectoryError(f"scene has {len(scene)} objects; the cap is {SCENE_MAX_OBJECTS}")
    names: set[str] = set()
    out = []
    for i, ob in enumerate(scene):
        if not isinstance(ob, dict):
            raise TrajectoryError(f"scene object {i + 1} is not an object")
        name = str(ob.get("name") or f"object{i + 1}").strip()[:32]
        if name in names:
            raise TrajectoryError(f"scene object names must be unique: {name!r} appears twice")
        names.add(name)
        try:
            c = [float(v) for v in ob["center"]]
            sz = [float(v) for v in ob["size"]]
            yaw = float(ob.get("yaw_deg", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise TrajectoryError(
                f"scene object {name!r} needs center [x, y, z] and size [lx, ly, lz] in metres"
            ) from exc
        if len(c) != 3 or len(sz) != 3 or not all(math.isfinite(v) for v in c + sz + [yaw]):
            raise TrajectoryError(
                f"scene object {name!r}: center and size are three finite numbers"
            )
        if any(v < SCENE_MIN_SIZE_M or v > SCENE_MAX_SIZE_M for v in sz):
            raise TrajectoryError(
                f"scene object {name!r}: each size must be {SCENE_MIN_SIZE_M}..{SCENE_MAX_SIZE_M} m"
            )
        if max(abs(v) for v in c) > 5.0:
            raise TrajectoryError(f"scene object {name!r}: its center must be within 5 m of you")
        out.append(
            {
                "name": name,
                "center": [round(v, 4) for v in c],
                "size": [round(v, 4) for v in sz],
                "yaw_deg": round(yaw, 2),
                "touch": bool(ob.get("touch", False)),
            }
        )
    return out


def add_scene_geoms(spec, scene, z0: float, collide: bool = True) -> list[dict]:
    """Add the scene's boxes to an MjSpec's world (named "scene:<name>"), z0 = the model's floor.
    collide=False makes them visual only (renders). Returns the normalized objects."""
    import mujoco

    objs = check_scene(scene)
    for ob in objs:
        g = spec.worldbody.add_geom()
        g.name = f"scene:{ob['name']}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = [max(SCENE_MIN_SIZE_M / 2, v / 2) for v in ob["size"]]
        g.pos[:] = [ob["center"][0], ob["center"][1], ob["center"][2] + z0]
        h = math.radians(ob["yaw_deg"]) / 2
        g.quat[:] = [math.cos(h), 0.0, 0.0, math.sin(h)]
        g.rgba[:] = [0.95, 0.65, 0.25, 0.7] if ob["touch"] else [0.55, 0.75, 0.95, 0.45]
        if collide:
            g.contype = g.conaffinity = 1
            g.margin = SCENE_MARGIN_M  # contacts appear this far out, so the nearest approach...
            g.gap = SCENE_MARGIN_M  # ...is reported without a force ever being computed
        else:
            g.contype = g.conaffinity = 0
    return objs


def scene_model(model_xml: str | Path, scene) -> dict:
    """The robot model with `scene` (see check_scene) in its world — compiled through MjSpec
    (~40 ms) and cached per distinct scene. The dict has the _load() fields plus
    "scene": {geom_id: {name, touch, order}} and "objects"."""
    import mujoco

    objs = check_scene(scene)
    base = _load(model_xml)
    key = (base["stamp"], json.dumps(objs, sort_keys=True))  # a rebuilt robot misses the cache
    if key in _SCENE_CACHE:
        return _SCENE_CACHE[key]
    spec = mujoco.MjSpec.from_file(base["path"])
    add_scene_geoms(spec, objs, base["z0"], collide=True)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]
    mujoco.mj_forward(m, d)
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_BODY_JOINTS]
    geoms = {}
    for i, ob in enumerate(objs):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"scene:{ob['name']}")
        geoms[int(gid)] = {"name": ob["name"], "touch": ob["touch"], "order": i}
    mc = {
        "m": m,
        "d": d,
        "path": base["path"],
        "stamp": base["stamp"],
        "z0": base["z0"],
        "jids": jids,
        "qadr": [int(m.jnt_qposadr[j]) for j in jids],
        "dadr": [int(m.jnt_dofadr[j]) for j in jids],
        "key": d.qpos.copy(),
        "scene": geoms,
        "objects": objs,
    }
    if len(_SCENE_CACHE) >= _SCENE_CACHE_MAX:
        _SCENE_CACHE.pop(next(iter(_SCENE_CACHE)))
    _SCENE_CACHE[key] = mc
    return mc


def _scene_contacts(model, data, scene_geoms: dict) -> list[dict]:
    """Every robot-vs-scene contact at the current data: {name, touch, link, dist} — dist < 0 is
    a penetration, 0..SCENE_MARGIN_M a near approach."""
    if not scene_geoms:
        return []
    import mujoco

    out = []
    for c in range(data.ncon):
        con = data.contact[c]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 in scene_geoms and g2 not in scene_geoms:
            sg, rg = g1, g2
        elif g2 in scene_geoms and g1 not in scene_geoms:
            sg, rg = g2, g1
        else:
            continue
        ob = scene_geoms[sg]
        link = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[rg]))
        out.append(
            {"name": ob["name"], "touch": ob["touch"], "link": link, "dist": float(con.dist)}
        )
    return out


def _scene_block(model, data, scene_geoms: dict) -> dict | None:
    """The deepest penetration into an object that is NOT meant to be touched, or None."""
    worst = None
    for hit in _scene_contacts(model, data, scene_geoms):
        if hit["touch"] or hit["dist"] >= -SCENE_TOL_M:
            continue
        if worst is None or hit["dist"] < worst["dist"]:
            worst = hit
    return worst


def _scratch(mc) -> dict:
    """The cached model with a PRIVATE MjData (0.2 ms): the solver, the landing report and the
    validator run in worker threads beside each other (asyncio.to_thread), and one shared MjData
    would hand one thread the contacts of another's pose."""
    import mujoco

    return {**mc, "d": mujoco.MjData(mc["m"])}


def _set_upper(mc, q17) -> None:
    import mujoco

    m, d = mc["m"], mc["d"]
    d.qpos[:] = mc["key"]
    for a, v in zip(mc["qadr"], q17):
        d.qpos[a] = float(v)
    mujoco.mj_forward(m, d)


#: hand result keys -> the YAM gripper's keys that answer them
_RENAMED_KEYS: dict[str, str] = {
    "left_fingers": "left_grip",
    "right_fingers": "right_grip",
    "palm": "jaw",
    "fingertip": "tip",
}


class _Answer(dict):
    """A result dict that answers a hand key with the gripper's key instead of a bare
    KeyError: a skill reading `right_fingers` or `palm` learns the new word where it breaks."""

    def __missing__(self, key):
        new = _RENAMED_KEYS.get(key)
        if new is None:
            raise KeyError(key)
        why = RETIRED_WORDS.get(key) or (
            f"the YAM gripper has no fingers of a hand: {new!r} is the point between its jaws, "
            f"{GRIP_M} m beyond the wrist (hand_frames gives the finger ends as 'tip')"
        )
        raise KeyError(f"{key!r} is not a key of the YAM gripper: use {new!r} — {why}")


def _check_frame(frame) -> None:
    if frame not in FRAMES:
        raise TrajectoryError(f"frame must be 'body' or 'torso', not {frame!r}")


def _express(mc, frame: str) -> tuple[np.ndarray, np.ndarray]:
    """(origin, R) of `frame` in MuJoCo's world at mc's CURRENT pose (after _set_upper): a world
    point p is R.T @ (p - origin) in it, a world direction v is R.T @ v. "body" is (0, 0, z0) and
    the identity, exactly the z - z0 shift the body-frame readers always made (the keyframe pelvis
    is level at the world origin), so their numbers stay bit for bit. "torso" is torso_link's pose
    at the same pose — its own waist columns, so a measured sample is read with the measured
    waist, and an arm point in it does not depend on the waist at all."""
    import mujoco

    if frame == "body":
        return np.array([0.0, 0.0, mc["z0"]]), np.eye(3)
    b = mujoco.mj_name2id(mc["m"], mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY)
    if b < 0:
        raise TrajectoryError(f"the model has no {TORSO_BODY} to express the torso frame in")
    return mc["d"].xpos[b].copy(), mc["d"].xmat[b].reshape(3, 3).copy()


def torso_frame(q17, model_xml: str | Path = DEFAULT_MODEL) -> dict:
    """Where torso_link is for a 17-joint pose, in the levelled body frame: {"pos": its
    origin [x, y, z] (z above the soles, 4 dp), "R": 3x3 rows, whose COLUMNS are the torso's x, y
    and z axes in the body frame (6 dp)}. A torso point becomes a body point as pos + R @ p_torso,
    and a torso direction as R @ v — how a detection made in the torso frame (the head camera's
    calibration) becomes a scene box, which stays in the body frame. The waist of `q17` turns it:
    at SONIC_IDLE the torso leans 7.9° from the body's z."""
    mc = _scratch(_load(model_xml))
    _set_upper(mc, q17)
    tp, tR = _express(mc, "torso")
    return {
        "pos": [round(float(v), 4) for v in tp - np.array([0.0, 0.0, mc["z0"]])],
        "R": [[round(float(v), 6) for v in row] for row in tR],
    }


def hand_positions(
    q17, model_xml: str | Path = DEFAULT_MODEL, frame: str = "body"
) -> dict[str, list[float]]:
    """Where the wrists are for a 17-joint pose — keys "left"/"right" — and the grip points between
    the jaws, GRIP_M beyond each wrist along the fingers — keys "left_grip"/"right_grip". In the
    levelled body frame (x forward, y left, z up from the floor), or with frame="torso" in
    torso_link (see FRAMES)."""
    import mujoco

    _check_frame(frame)
    mc = _scratch(_load(model_xml))
    _set_upper(mc, q17)
    o, Rf = _express(mc, frame)
    out = _Answer()
    for side, body in HAND_BODIES.items():
        b = mujoco.mj_name2id(mc["m"], mujoco.mjtObj.mjOBJ_BODY, body)
        if b < 0:
            continue
        R = mc["d"].xmat[b].reshape(3, 3)
        p = mc["d"].xpos[b]
        g = p + R @ (GRIP_M * np.asarray(FINGERS_AXIS))
        for key, v in ((side, p), (f"{side}_grip", g)):
            out[key] = [round(float(x), 4) for x in Rf.T @ (v - o)]
    return out


def _hand_frames(mc, q17, frame: str = "body", raw: bool = False) -> dict[str, dict]:
    """hand_frames() on a prepared _scratch(mc), so a caller reading many poses (settled_landing)
    reuses one MjData. Everything is computed in MuJoCo's world, as the body-frame readers always
    did, and then expressed in `frame`. raw=True keeps full precision and adds "R", the wrist's
    rotation in `frame` (columns = the wrist_yaw_link axes)."""
    import mujoco

    _set_upper(mc, q17)
    m, d = mc["m"], mc["d"]
    o, Rf = _express(mc, frame)
    out: dict[str, dict] = {}

    def point(v) -> list[float]:
        return [round(float(x), 4) for x in Rf.T @ (v - o)]

    def unit(v) -> list[float]:
        return [round(float(x), 3) for x in Rf.T @ v]

    for side, body in HAND_BODIES.items():
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        if b < 0:
            continue
        R = d.xmat[b].reshape(3, 3)
        p = d.xpos[b]
        f = R @ np.asarray(FINGERS_AXIS)
        if raw:
            out[side] = {
                "pos": Rf.T @ (p - o),
                "fingers": Rf.T @ f,
                "jaw": Rf.T @ (R @ np.asarray(JAW_AXIS)),
                "grip": Rf.T @ (p + GRIP_M * f - o),
                "tip": Rf.T @ (p + TIP_M * f - o),
                "R": Rf.T @ R,
            }
            continue
        out[side] = _Answer(
            pos=point(p),
            fingers=unit(f),
            jaw=unit(R @ np.asarray(JAW_AXIS)),
            grip=point(p + GRIP_M * f),
            tip=point(p + TIP_M * f),
        )
    return out


def hand_frames(q17, model_xml: str | Path = DEFAULT_MODEL, frame: str = "body") -> dict[str, dict]:
    """Where the grippers are AND which way they point, for a 17-joint pose: per side
    {"pos": the wrist [x, y, z], "fingers": unit direction from the wrist toward the finger ends,
    "jaw": the axis the jaws close along (a unit vector; its sign carries no meaning), "grip": the
    point between the jaws, GRIP_M along `fingers`, "tip": the finger ends, TIP_M along
    `fingers`}. The same axes solve_hands(orient=...) steers, and the points anchor="grip" /
    anchor="tip" place. Points and directions are in the levelled body frame, or with
    frame="torso" in torso_link (see FRAMES) — where a grasp is planned."""
    _check_frame(frame)
    return _hand_frames(_scratch(_load(model_xml)), q17, frame)


def forward_extent(q17, model_xml: str | Path = DEFAULT_MODEL) -> dict[str, float]:
    """How far AHEAD of your centre each gripper reaches at a 17-joint pose — per side the largest
    body-frame x (metres, 4 dp) over the wrist, the grip point and the finger ends, the points
    hand_frames gives — keys "left"/"right". A pose you HOLD through later walking (upper_body's
    hold=True) rides every walk with this much in front of you, and the walk plans with a
    clearance around your centre that covers the arms at rest and at the walking pose, not a
    reach: the device refuses a hold whose pose ends further ahead than the planner clears, and
    this is the number it reads (0.19 m at SONIC's idle, 0.14 m at the walking pose, 0.55 m at
    present_right's apex; the GRIP point tucked to the chest reads ~0.26 m, the WRIST at the
    chest puts the finger ends past 0.38 m)."""
    h = hand_frames(q17, model_xml, frame="body")
    return {side: round(max(float(h[side][k][0]) for k in ("pos", "grip", "tip")), 4) for side in h}


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _orient_targets(orient, sides, frame: str = "body") -> dict[str, dict[str, np.ndarray]]:
    """{side: {"fingers": unit, "jaw": unit}} from the agent's orient argument, still in `frame`;
    the jaw is made perpendicular to the fingers when both are given (they must be within 45° of
    that)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    if not orient:
        return out
    if not isinstance(orient, dict):
        raise TrajectoryError(
            "orient must be {side: {'fingers': [x, y, z], 'jaw': [x, y, z]}} — directions in "
            f"the {frame} frame; either axis alone is fine"
        )
    for side, spec in orient.items():
        if side not in sides:
            raise TrajectoryError(f"orient for {side!r} needs a position target for that hand too")
        if not isinstance(spec, dict) or not spec:
            raise TrajectoryError(f"orient[{side!r}] must be {{'fingers': [...], 'jaw': [...]}}")
        axes: dict[str, np.ndarray] = {}
        for k, v in spec.items():
            if k in RETIRED_WORDS:
                raise TrajectoryError(RETIRED_WORDS[k])
            if k not in ORIENT_KEYS:
                raise TrajectoryError(
                    f"unknown orientation key {k!r}; the gripper's axes are 'fingers' (wrist "
                    "toward the finger ends) and 'jaw' (the axis the jaws close along)"
                )
            a = np.asarray(v, dtype=float).reshape(3)
            n = float(np.linalg.norm(a))
            if not np.all(np.isfinite(a)) or n < 1e-6:
                raise TrajectoryError(f"orient[{side!r}][{k!r}] must be a non-zero direction")
            axes[k] = a / n
        if "fingers" in axes and "jaw" in axes:
            c = float(axes["fingers"] @ axes["jaw"])
            if abs(c) > math.cos(math.radians(45.0)):
                raise TrajectoryError(
                    f"orient[{side!r}]: fingers and jaw must be roughly perpendicular "
                    f"(they are {math.degrees(math.acos(max(-1.0, min(1.0, c)))):.0f}° apart)"
                )
            ja = axes["jaw"] - c * axes["fingers"]
            axes["jaw"] = ja / np.linalg.norm(ja)
        out[side] = axes
    return out


#: solve_hands' defaults per anchor. A wrist target is arm design: a 2.5 cm tolerance
#: and a pull toward q_now that keeps the arm near where it was. A grip or tip target is a grasp,
#: and the pull toward q_now fights the target: at pull_back 0.02 the example reach (the right grip
#: to body (0.40, -0.20, 0.95) from SONIC_IDLE) cannot get under 1.4 cm, and at the wrist defaults
#: it stops 22.8 mm off; with 5 mm and no pull it lands 4.1 mm off. An explicit tol_m / pull_back
#: wins. (The principled fix — pulling back only in the Jacobian's null space — is not built.)
SOLVE_TOL_M: dict[str, float] = {"wrist": 0.025, "grip": 0.005, "tip": 0.005}
SOLVE_PULL_BACK: dict[str, float] = {"wrist": 0.02, "grip": 0.0, "tip": 0.0}


def solve_hands(
    targets: dict,
    q_now,
    model_xml: str | Path = DEFAULT_MODEL,
    lock_waist: bool = True,
    iters: int = 400,
    tol_m: float | None = None,
    damping: float = 0.05,
    pull_back: float | None = None,
    lift_off_rad: float = 0.12,
    orient: dict | None = None,
    tol_deg: float = TOL_DEG,
    scene: list | None = None,
    anchor: str = "wrist",
    frame: str = "body",
) -> dict:
    """Joint pose whose wrists (or `anchor` points) sit at `targets` = {"left": [x, y, z], "right":
    [x, y, z]} (metres, in `frame` — by default the levelled body frame: x forward, y left, z up
    from the floor; either side may be omitted), starting from `q_now` (17 measured joints, SONIC
    order). Damped least squares on the model's Jacobians inside the joint limits
    (LIMIT_MARGIN_RAD), the waist locked at q_now's values unless `lock_waist` is False, a small
    pull toward q_now for the free directions, and a step back whenever an iterate makes a new
    self-contact (pairs already touching at q_now are the robot's real idle pose and are
    tolerated, COLLISION_SLACK_M). The moving arms first swing out sideways by `lift_off_rad`
    (shoulder roll) so a wrist resting against the hip leaves it before travelling. Returns
    {"q": [17], "err_m": {side: residual of the anchor point}, "hands": the wrists
    {"left"/"right": [x, y, z]} and the grip points {"left_grip"/"right_grip": [x, y, z]},
    "iters": n, "via": [poses], "orient": {...}, "frame": frame} — `via` is the lift-off pose and
    two poses along the solver's collision-free path, for trajectory_between(). Raises
    TrajectoryError when a target is out of reach (residual above tol_m) or every collision-free
    path is blocked.

    `orient` = {"right": {"fingers": [1, 0, 0], "jaw": [0, 0, 1]}}: unit directions
    in `frame` for the gripper's axes — the jaw is an axis, either sign (either alone is
    fine; the wrist has three joints, so
    position plus two axes uses the whole arm). Solved together with the position, within
    `tol_deg` per axis; the result's "orient" reports the axes reached and their errors, and a
    refusal names the axis that could not be met. `scene`: boxes (check_scene) around you — the
    FINAL pose must not penetrate one (objects marked touch=true may be met), and the result's
    "scene" lists each object's distance at that pose. The path between poses is validate()'s
    business: it checks every sample of the trajectory against the same boxes, and a mid-path hit
    it names is fixed by staging (orient the hand near the body first, then extend).
    `anchor="grip"` places the point between the jaws (GRIP_M along the fingers) at the target
    instead of the wrist — where a held object sits; `anchor="tip"` the finger ends (TIP_M).
    `tol_m` and `pull_back` default per anchor (SOLVE_TOL_M, SOLVE_PULL_BACK): 2.5 cm and 0.02 for
    the wrist, grasp-grade 5 mm and no pull for grip and tip; a value you pass wins.

    `frame="torso"`: the targets and the orient directions are in torso_link — x
    forward, y left, z up of the chest, origin at the waist roll/pitch centre — the frame the head
    camera's calibration reports in. A grasp planned there does not carry the floor, the stance or
    the waist the robot holds: the arm joints that put the grip on a torso point are the same
    whatever the waist. The target is converted once with the torso pose at q_now, which is
    exact because the waist stays at q_now; so frame="torso" needs lock_waist=True. "hands",
    "orient" and the refusals report in `frame` too; err_m is the same in both. `scene` boxes stay
    in the BODY frame either way (torso_frame(q_now) converts a torso point into one)."""
    import mujoco

    if anchor in RETIRED_WORDS:
        raise TrajectoryError(RETIRED_WORDS[anchor])
    if anchor not in ANCHORS:
        raise TrajectoryError(f"anchor must be one of {', '.join(repr(a) for a in ANCHORS)}")
    _check_frame(frame)
    if frame == "torso" and not lock_waist:
        raise TrajectoryError(
            "frame='torso' needs lock_waist=True: a target fixed to the torso moves with it, so "
            "the waist cannot bring a hand nearer — and the target is converted at q_now's waist"
        )
    tol_m = SOLVE_TOL_M[anchor] if tol_m is None else float(tol_m)
    pull_back = SOLVE_PULL_BACK[anchor] if pull_back is None else float(pull_back)
    mc = _scratch(scene_model(model_xml, scene) if scene else _load(model_xml))
    m, d = mc["m"], mc["d"]
    q_ref = np.asarray(q_now if q_now is not None else NEUTRAL, dtype=float)
    if q_ref.shape != (17,):
        raise TrajectoryError("q_now must have 17 values (SONIC order)")
    q = q_ref.copy()
    sides = [s for s in ("left", "right") if s in targets]
    if not sides:
        raise TrajectoryError("give a target for at least one hand: {'left': [x, y, z]}")
    _set_upper(mc, q_ref)
    ori = _orient_targets(orient, sides, frame)
    if frame == "torso":
        # the torso pose at q_now; the waist is locked there, so it holds through the solve
        tp, tR = _express(mc, "torso")
        tgt = {s: tp + tR @ np.asarray(targets[s], dtype=float).reshape(3) for s in sides}
        ori = {s: {k: tR @ a for k, a in ax.items()} for s, ax in ori.items()}
    else:
        tgt = {
            s: np.asarray(targets[s], dtype=float).reshape(3) + np.array([0, 0, mc["z0"]])
            for s in sides
        }
    bids = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, HAND_BODIES[s]) for s in sides}
    tip_local = ANCHORS[anchor] * np.asarray(FINGERS_AXIS)
    local = {s: {"fingers": np.asarray(FINGERS_AXIS), "jaw": np.asarray(JAW_AXIS)} for s in sides}
    scene_geoms = mc.get("scene") or {}
    lo = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -math.pi for j in mc["jids"]])
    hi = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else math.pi for j in mc["jids"]])
    lo, hi = lo + LIMIT_MARGIN_RAD, hi - LIMIT_MARGIN_RAD
    if frame == "torso":
        # the torso-frame target was converted at q_now's waist; every joint is clipped into
        # [limit + margin] below, so a waist starting outside that band would be moved, and the
        # torso with it (and validate() refuses any motion that starts there anyway)
        for n in WAIST_JOINTS:
            k = UPPER_BODY_JOINTS.index(n)
            if not lo[k] <= q_ref[k] <= hi[k]:
                raise TrajectoryError(
                    f"frame='torso': {n} is at {q_ref[k]:.3f} rad, within {LIMIT_MARGIN_RAD} rad "
                    f"of its limit (allowed {lo[k]:.2f}..{hi[k]:.2f}); no motion can start from "
                    "there — bring the waist back first"
                )
    free = np.ones(17, bool)
    if lock_waist:
        for n in WAIST_JOINTS:
            free[UPPER_BODY_JOINTS.index(n)] = False
    # a hand target only moves its own arm (and the waist when free)
    own = {
        s: np.array([(s in n) or (n in WAIST_JOINTS and not lock_waist) for n in UPPER_BODY_JOINTS])
        for s in sides
    }
    before = _contacts(m, d)  # at q_ref (_set_upper above)
    path = [q.copy()]
    # every joint is clipped into its limits less the margin; a torso-frame solve refused above
    # any waist outside that band, so there the clip leaves the locked waist exactly at q_now
    # (a locked joint kept outside the band would break trajectory_between and validate
    # downstream)
    if lift_off_rad > 0:
        for side in sides:
            k = UPPER_BODY_JOINTS.index(f"{side}_shoulder_roll_joint")
            q[k] += lift_off_rad if side == "left" else -lift_off_rad
        q = np.clip(q, lo, hi)
        path.append(q.copy())
    lift = q.copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    err: dict[str, float] = {}
    ang: dict[tuple[str, str], float] = {}
    blocked: dict = {}
    step_cap = 0.2
    it = 0
    for it in range(iters):
        _set_upper(mc, q)
        rows, J = [], []
        for s in sides:
            R = d.xmat[bids[s]].reshape(3, 3)
            point = d.xpos[bids[s]] + R @ tip_local  # the wrist, the grip point or the tips
            e = tgt[s] - point
            err[s] = float(np.linalg.norm(e))
            mujoco.mj_jac(m, d, jacp, jacr, point, bids[s])
            mask = (free & own[s])[None, :]
            rows.append(e)
            J.append(jacp[:, mc["dadr"]] * mask)
            if s in ori:
                # an axis of the hand toward a direction: d(a)/dt = w x a = -[a]x w, so the
                # task rows are -[a]x J_rot, weighted so a unit of axis error counts W_ROT_M
                for k, a_des in ori[s].items():
                    a_cur = R @ local[s][k]
                    if k in UNSIGNED_AXES and float(a_cur @ a_des) < 0:
                        a_des = -a_des  # an axis: steer to whichever end is nearer
                    cosang = float(np.clip(a_cur @ a_des, -1.0, 1.0))
                    ang[(s, k)] = math.degrees(math.acos(cosang))
                    rows.append(W_ROT_M * (a_des - a_cur))
                    J.append(W_ROT_M * (-_skew(a_cur) @ jacr[:, mc["dadr"]]) * mask)
        within = max(err.values()) < tol_m and (not ang or max(ang.values()) < tol_deg)
        if within and (not ang or max(ang.values()) < 0.5 * tol_deg):
            break  # (acceptance below is tol_deg; iterating on buys the margin when it exists)
        E, Jm = np.concatenate(rows), np.vstack(J)
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + damping * np.eye(Jm.shape[0]), E)
        dq -= pull_back * (q - q_ref) * free
        q_try = np.clip(q + np.clip(dq, -step_cap, step_cap) * free, lo, hi)
        _set_upper(mc, q_try)
        blocked = _new_contacts(m, d, before)
        if blocked:
            if within:
                # the pose we HAVE is acceptable; the extra orientation margin is not worth a
                # contact — keep q (never blocked) and stop
                blocked = {}
                break
            # back off: shrink the step; if even a tiny step touches, lift the hands a little
            step_cap *= 0.5
            if step_cap < 0.01:
                break
            continue
        step_cap = min(0.2, step_cap * 1.5)
        q = q_try
        path.append(q.copy())
    _set_upper(mc, q)
    worst = max(err.values())
    hands = hand_positions(q, model_xml, frame)
    at = "" if frame == "body" else f" ({frame} frame)"  # the refusals report in `frame` too
    if blocked:
        pair = next(iter(blocked))
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, pair[0])
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, pair[1])
        raise TrajectoryError(
            f"the path to that target self-collides: {n1} would touch {n2} — "
            f"got within {worst * 100:.1f} cm at hands {hands}{at}; move the target "
            f"out from the trunk or raise it"
        )
    hit = _scene_block(m, d, scene_geoms)
    if hit:
        raise TrajectoryError(
            f"that pose puts {hit['link']} {-hit['dist'] * 1000:.0f} mm inside {hit['name']} "
            f"(wrist {worst * 100:.1f} cm from its target, hands {hands}{at}); pull the target "
            "clear of it, or mark the object touch=true if meeting it is the point"
        )
    if worst > tol_m:
        raise TrajectoryError(
            f"target out of reach: best residual {worst * 100:.1f} cm "
            f"(tolerance {tol_m * 100:.1f} cm); reached {hands}{at}"
        )
    frames = hand_frames(q, model_xml, frame)
    if ang and max(ang.values()) > tol_deg:
        (s_bad, k_bad) = max(ang, key=ang.get)
        fr = frames[s_bad]
        raise TrajectoryError(
            f"orientation out of reach: {s_bad} {k_bad} is {ang[(s_bad, k_bad)]:.0f}° off the "
            f"asked direction (tolerance {tol_deg:.0f}°) with the wrist {worst * 100:.1f} cm from "
            f"its target; reached fingers {fr['fingers']}, jaw {fr['jaw']}{at}. Ask for one axis, "
            "loosen tol_deg, or move the target nearer the shoulder line"
        )
    # two via poses along the collision-free iterate path, at a third and two thirds of the
    # joint-space distance: a straight joint-space line from q_now can drag a hanging wrist
    # through the hip; the solver's own path did not
    dist = np.cumsum([0.0] + [float(np.abs(b - a).max()) for a, b in zip(path[:-1], path[1:])])
    via = [[round(float(v), 4) for v in lift]] if lift_off_rad > 0 else []
    if dist[-1] > 0:
        for frac in (1 / 3, 2 / 3):
            k = int(np.searchsorted(dist, frac * dist[-1]))
            row = [round(float(v), 4) for v in path[min(k, len(path) - 1)]]
            if row != via[-1:][0] if via else True:
                via.append(row)
    out = {
        "q": [round(float(v), 4) for v in q],
        "err_m": {s: round(err[s], 4) for s in sides},
        "hands": hands,
        "iters": it + 1,
        "via": via,
        "orient": {
            s: {
                "fingers": frames[s]["fingers"],
                "jaw": frames[s]["jaw"],
                "err_deg": {k: round(ang[(s, k)], 1) for k in ori.get(s, {})},
            }
            for s in sides
        },
        "frame": frame,
    }
    if scene_geoms:
        nearest: dict[str, dict] = {}
        for h in _scene_contacts(m, d, scene_geoms):
            rec = nearest.setdefault(
                h["name"], {"min_dist_m": None, "at_s": None, "link": None, "first_touch_s": None}
            )
            if rec["min_dist_m"] is None or h["dist"] < rec["min_dist_m"]:
                rec.update(min_dist_m=h["dist"], link=h["link"])
                if h["dist"] <= 0.0:
                    rec["first_touch_s"] = 0.0
        out["scene"] = _scene_report(scene_geoms, nearest)
    return out


def trajectory_between(
    q_now,
    q_goal,
    duration_s: float = 3.0,
    hold_s: float = 0.0,
    back: bool = False,
    gain: float = 1.0,
    via=None,
    model_xml: str | Path = DEFAULT_MODEL,
) -> dict:
    """A trajectory from where the arms ARE to a pose: {"t": [...], "q": [[17]...]} ready for
    validate() / the upper_body tool. `via` = intermediate poses (solve_hands()["via"]) spread over
    the approach by joint-space distance, so the hands take the solver's collision-free path rather
    than a straight joint-space line (which can drag a hanging wrist through the hip). `gain`
    scales every excursion from q_now; keep it at 1.0 — measured plays reach 86–111 % of the
    commanded arm excursion, and gain 1.3 overshoots a specified target by about 4 cm: command
    the pose you want and check the landing. `hold_s` keeps the pose; `back`
    returns to q_now over `duration_s` again. Limits are respected after scaling; the result is NOT
    validated here."""
    import mujoco  # noqa: F401  (model load below)

    mc = _scratch(_load(model_xml))
    m = mc["m"]
    lo = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -math.pi for j in mc["jids"]])
    hi = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else math.pi for j in mc["jids"]])
    q0 = np.asarray(q_now, dtype=float)

    def scaled(qg):
        return np.clip(
            q0 + gain * (np.asarray(qg, dtype=float) - q0),
            lo + LIMIT_MARGIN_RAD,
            hi - LIMIT_MARGIN_RAD,
        )

    vias = [scaled(v) for v in (via or [])]
    approach = vias + [scaled(q_goal)]
    if float(np.abs(approach[-1] - q0).max()) < 1e-6:
        raise TrajectoryError("the goal is the pose the arms are already in — nothing to move")

    def leg(start, poses, t_start, length_s):
        """Spread `poses` over length_s by joint-space distance from `start`.

        Rows that would land on the same time as their predecessor are dropped."""
        dist = np.cumsum(
            [0.0] + [float(np.abs(b - a).max()) for a, b in zip([start] + poses[:-1], poses)]
        )
        total = float(dist[-1]) if dist[-1] > 0 else 1.0
        times = [round(t_start + float(length_s) * float(dk) / total, 3) for dk in dist[1:]]
        out_t, out_q = [], []
        last = t_start
        for tk, qk in zip(times, poses):
            if tk > last + 1e-3:
                out_t.append(tk)
                out_q.append(qk.tolist())
                last = tk
        return out_t, out_q

    t, qs = [0.0], [q0.tolist()]
    t_leg, q_leg = leg(q0, approach, 0.0, duration_s)
    t += t_leg
    qs += q_leg
    if hold_s > 0:
        t.append(round(t[-1] + float(hold_s), 3))
        qs.append(qs[-1])
    if back:
        # home the same way: through the vias in reverse, so the wrists take the cleared path
        t_leg, q_leg = leg(approach[-1], vias[::-1] + [q0], t[-1], duration_s)
        t += t_leg
        qs += q_leg
    if t[-1] > MAX_DURATION_S:
        raise TrajectoryError(f"trajectory lasts {t[-1]:.1f} s; the cap is {MAX_DURATION_S:.0f} s")
    return {"t": t, "q": [[round(float(v), 4) for v in row] for row in qs]}


# ---------------------------------------------------------------------------------------------
# Motion library: a motion that was validated and played once is a FILE with a name;
# a repeat is "re-anchor to the live joints, re-validate, propose" — no design loop, no render.
# Shipped motions live in refs/robot/motions/, the agent's own in <workspace>/motions/.
# ---------------------------------------------------------------------------------------------

MOTION_DIRS_DEFAULT: tuple[str, ...] = ("refs/robot/motions",)
#: a saved motion whose start and end differ by less than this returns to where it began, so on
#: replay its last row becomes the live pose too
RETURNS_TOL_RAD = 0.05
#: on replay, the offset between the live pose and a saved motion's designed start fades out over
#: this long (and back in over the last BLEND_S when the motion returns to its start)
BLEND_S = 1.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve(d: str | Path) -> Path:
    p = Path(d).expanduser()
    return p if p.is_absolute() else _repo_root() / p


def list_motions(dirs=MOTION_DIRS_DEFAULT) -> dict[str, Path]:
    """name -> file for every saved motion in `dirs` (first directory wins on a name clash)."""
    out: dict[str, Path] = {}
    for d in dirs:
        root = _resolve(d)
        if not root.is_dir():
            continue
        for f in sorted(root.glob("*.json")):
            if f.stem not in out and f.stem != "index":
                out[f.stem] = f
    return out


def load_motion(name: str, dirs=MOTION_DIRS_DEFAULT) -> dict:
    """The saved motion `name` ({"name", "text", "t", "q", ...}); a TrajectoryError names what
    exists when it is unknown."""
    known = list_motions(dirs)
    f = known.get(str(name).strip())
    if f is None:
        raise TrajectoryError(
            f"unknown motion {name!r}; saved motions: {', '.join(sorted(known)) or '(none)'}"
        )
    d = json.loads(f.read_text())
    if not isinstance(d.get("t"), list) or not isinstance(d.get("q"), list):
        raise TrajectoryError(f"motion file {f} has no t/q rows")
    d.setdefault("name", f.stem)
    d["file"] = str(f)
    return d


def save_motion(path: str | Path, name: str, text: str, traj: dict, **extra) -> Path:
    """Write a motion file the library can replay: the trajectory as validated (t, q — 17 SONIC-
    order joints per row), a one-line description, and anything worth keeping (targets, source,
    what the body did). Returns the path written."""
    import datetime as _dt

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t, Q = normalize(traj, None)
    doc = {
        "name": name,
        "text": text,
        "saved": _dt.datetime.now().isoformat(timespec="seconds"),
        "t": [round(float(v), 4) for v in t],
        "q": [[round(float(v), 4) for v in row] for row in Q],
        **extra,
    }
    p.write_text(json.dumps(doc, indent=1))
    return p


def anchor_motion(
    motion: dict, q_now, model_xml: str | Path = DEFAULT_MODEL, blend_s: float = BLEND_S
) -> dict:
    """The saved motion re-anchored to where the arms ARE, on its own timeline: the offset between
    the live pose and the motion's designed start is added in full at t = 0 and fades out smoothly
    over `blend_s`; when the motion returned to its start, the offset to the live pose fades back
    in over the last `blend_s`. Row 0 is exactly `q_now`, the duration is the motion's own. The
    result is a trajectory for validate() / the upper_body tool — validated by the caller, not here
    (a large offset shows up there as a speed violation in the first segment)."""
    t = np.asarray(motion["t"], dtype=float)
    Q = np.asarray(motion["q"], dtype=float)
    if Q.ndim != 2 or Q.shape[1] != 17 or t.shape[0] != Q.shape[0] or t.shape[0] < 2:
        raise TrajectoryError(f"motion {motion.get('name', '?')!r}: need t and 17-column q rows")
    q0 = np.asarray(q_now, dtype=float)
    if q0.shape != (17,):
        raise TrajectoryError("q_now must have 17 values (SONIC order)")
    t = t - t[0]
    T = float(t[-1])
    if T > MAX_DURATION_S:
        raise TrajectoryError(
            f"motion {motion.get('name', '?')!r} lasts {T:.1f} s (cap {MAX_DURATION_S:.0f} s)"
        )
    b = min(float(blend_s), T / 2)
    returns = bool(np.abs(Q[-1] - Q[0]).max() < RETURNS_TOL_RAD)

    def smooth(x):  # 1 -> 0 over [0, 1], zero slope at both ends
        x = np.clip(x, 0.0, 1.0)
        return 1.0 - (3 * x * x - 2 * x * x * x)

    w_in = smooth(t / b) if b > 0 else (t == 0).astype(float)
    d_in = q0 - Q[0]
    out = Q + w_in[:, None] * d_in[None, :]
    if returns:
        w_out = smooth((T - t) / b) if b > 0 else (t == T).astype(float)
        d_out = q0 - Q[-1]
        out = out + w_out[:, None] * d_out[None, :]
    out[0] = q0
    if returns:
        out[-1] = q0
    return {
        "t": [round(float(v), 4) for v in t],
        "q": [[round(float(v), 4) for v in row] for row in out],
    }


def apex_row(traj: dict) -> int:
    """The row farthest (max-abs joint distance) from row 0 — the pose a motion is 'about'."""
    Q = np.asarray(traj["q"], dtype=float)
    return int(np.argmax(np.abs(Q - Q[0]).max(axis=1)))


#: the play against the command: the arms have left the rest pose when a commanded
#: joint moved this far; a STALL is a window in which the command keeps moving and the joints do not
ONSET_RAD = 0.06
STALL_WINDOW_S = 0.5
STALL_CMD_RAD = 0.08  # the command moved at least this much over the window...
STALL_MEAS_RAD = 0.02  # ...while the measured joint moved less than this (and < 1/4 of it)...
STALL_GAP_RAD = 0.10  # ...and trails the command by at least this much at the window's end
STALL_REVERSAL = 1.3  # a window in which the command's path exceeds its displacement by more than
#: this factor holds a reversal (a swing) — the measured joint may legitimately stand still there
#: the arm's pose at the GO: the median of the samples in the REST_WINDOW_S before it —
#: REST_MIN_SAMPLES or more, each joint the command moves within REST_STILL_RAD (half of ONSET_RAD:
#: a rest that wanders less cannot fake an onset). Taken from samples AFTER the GO it may already
#: be moving: on a fast arm that shifts the command's clock, and a hold cut 0.25 s short reads
#: "settled".
REST_WINDOW_S = 0.3
REST_MIN_SAMPLES = 3
REST_STILL_RAD = ONSET_RAD / 2
#: the SETTLED landing: where the arm came to rest in a held pose, read over the last
#: SETTLE_WINDOW_S of the hold. PRIORS, not tuned on robot data (a real held reach with a
#: record_dir gives the data to tune them). The arm is still when every arm joint's range
#: over the window stays under SETTLE_RANGE_RAD (head_calib's still gate, capture.py) and the
#: anchor point's span under SETTLE_SPAN_M, over at least SETTLE_MIN_SAMPLES samples (both lanes
#: sample at 20 Hz: 5-6 in the window).
SETTLE_WINDOW_S = 0.3
SETTLE_RANGE_RAD = 0.01
SETTLE_SPAN_M = 0.003
SETTLE_MIN_SAMPLES = 4
#: the samples must reach to within this of the hold's end: a wire that stopped earlier leaves the
#: end of the hold unobserved, and an earlier stretch is no reading of it (a wire cut 2.4 s before
#: the end would read "settled" off the stretch before the cut)
SETTLE_COVER_S = 0.15
HOLD_EQ_RAD = 1e-3  # consecutive rows this close are one held pose
#: after the last row the drive keeps streaming it this long (drive_server.py UB_TAIL_S), then goes
#: silent and SONIC relaxes the arms a second later — the only hold a motion without hold_s gets
DRIVE_TAIL_S = 0.4


def _cmd_at(t: np.ndarray, Q: np.ndarray, at: np.ndarray) -> np.ndarray:
    at = np.clip(np.asarray(at, dtype=float), t[0], t[-1])
    return np.stack([np.interp(at, t, Q[:, j]) for j in range(Q.shape[1])], 1)


def _stall(t_rel: np.ndarray, Qm: np.ndarray, Qc: np.ndarray) -> dict | None:
    """The first window in which the command kept moving while the measured joints did not."""
    n = len(t_rel)
    for i in range(n):
        if t_rel[i] < 0:
            continue
        j = int(np.searchsorted(t_rel, t_rel[i] + STALL_WINDOW_S))
        if j >= n:
            break
        cmd_move = np.abs(Qc[j] - Qc[i])
        k = int(cmd_move.argmax())
        cmd_path = float(np.abs(np.diff(Qc[i : j + 1, k])).sum())
        if cmd_path > STALL_REVERSAL * cmd_move[k]:
            continue  # the command swings back within the window: a peak, not a stall
        meas_move = abs(float(Qm[j, k] - Qm[i, k]))
        gap = abs(float(Qm[j, k] - Qc[j, k]))
        if (
            cmd_move[k] > STALL_CMD_RAD
            and meas_move < min(STALL_MEAS_RAD, 0.25 * cmd_move[k])
            and gap > STALL_GAP_RAD
        ):
            return {
                "at_s": round(float(t_rel[i]), 2),
                "joint": UPPER_BODY_JOINTS[k],
                "cmd_moved_rad": round(float(cmd_move[k]), 3),
                "meas_moved_rad": round(meas_move, 3),
                "gap_rad": round(gap, 3),
            }
    return None


def _onset_cols(Q: np.ndarray) -> np.ndarray:
    """The joints an onset is read on: those the command moves by more than 0.1 rad, else all."""
    moving = np.abs(Q - Q[0]).max(axis=0) > 0.1
    return moving if moving.any() else np.ones(Q.shape[1], bool)


def rest_at_go(traj: dict, S, T, t_from: float) -> tuple[np.ndarray | None, str | None]:
    """The measured pose at the GO `t_from` — (pose, None) — or (None, why) when the samples
    before it do not give one (see REST_WINDOW_S)."""
    Q = np.asarray(traj["q"], dtype=float)
    S = np.asarray(S, dtype=float).reshape(-1, 17)
    T = np.asarray(T, dtype=float)
    pre = np.nonzero((T >= t_from - REST_WINDOW_S) & (T < t_from))[0]
    if pre.size < REST_MIN_SAMPLES:
        return None, (
            f"{pre.size} body samples in the {REST_WINDOW_S:g} s before the GO (under "
            f"{REST_MIN_SAMPLES}): no measured start pose"
        )
    wander = float(np.ptp(S[pre][:, _onset_cols(Q)], axis=0).max())
    if wander > REST_STILL_RAD:
        return None, (
            f"the arm was moving when the motion was approved ({wander:.3f} rad over the "
            f"{REST_WINDOW_S:g} s before the GO): no measured start pose"
        )
    return np.median(S[pre], axis=0), None


def timeline(traj: dict, S: np.ndarray, T: np.ndarray, t_from: float | None = None) -> dict | None:
    """The play against the command on ONE clock. `S` (N, 17) are measured poses at
    times `T` (N,), any clock, sampled from before the GO through the motion's end. The command's
    clock is found from the arms' first move: the first sample that leaves the rest pose by
    ONSET_RAD (on the joints the command moves) is matched to the moment the command itself
    leaves its start by the same amount. With `t_from` (the GO, on T's clock) the rest pose is
    rest_at_go()'s, only a sample at or after the GO can be the onset, and only the samples from
    REST_WINDOW_S before the GO on are kept; None when there is no measured start pose. Without
    it the rest is the median of the first samples. Returns {"t": seconds on the
    command's clock (negative = before it started), "q_meas", "q_cmd" (the trajectory interpolated
    at those times), "onset_s" (seconds after the first kept sample), "stall" (see _stall) or None,
    "tracking_err_max_rad", "tracking_err_joint", "tracking_err_at_s"} — or None when the arms
    never left the rest pose."""
    t_cmd = np.asarray(traj["t"], dtype=float)
    Q = np.asarray(traj["q"], dtype=float)
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    if S.ndim != 2 or S.shape[1] != 17 or S.shape[0] < 2 or T.shape[0] != S.shape[0]:
        return None
    sel = _onset_cols(Q)
    if t_from is not None:
        rest, _why = rest_at_go(traj, S, T, float(t_from))
        if rest is None:
            return None
        keep = T >= float(t_from) - REST_WINDOW_S
        S, T = S[keep], T[keep]
        after = T >= float(t_from)
    else:
        rest = np.median(S[: max(2, min(10, S.shape[0] // 4))], axis=0)
        after = np.ones(T.shape[0], bool)
    dev = np.abs(S[:, sel] - rest[sel]).max(axis=1)
    idx = np.nonzero((dev > ONSET_RAD) & after)[0]
    if not idx.size:
        return None
    i_on = int(idx[0])
    ts, Qs = resample(t_cmd, Q, hz=100.0)
    dc = np.abs(Qs[:, sel] - Qs[0, sel]).max(axis=1)
    jc = np.nonzero(dc > ONSET_RAD)[0]
    t_thr = float(ts[jc[0]]) if jc.size else 0.0
    t0 = float(T[i_on]) - t_thr  # the command's t = 0 on T's clock
    t_rel = T - t0
    Qc = _cmd_at(t_cmd, Q, t_rel)
    err = np.abs(S - Qc)
    err[t_rel < 0] = 0.0  # before the command started nothing is owed
    ei, ej = np.unravel_index(int(err.argmax()), err.shape)
    return {
        "t": [round(float(v), 3) for v in t_rel],
        "q_meas": [[round(float(v), 4) for v in row] for row in S],
        "q_cmd": [[round(float(v), 4) for v in row] for row in Qc],
        "onset_s": round(t0 - float(T[0]), 2),
        "stall": _stall(t_rel, S, Qc),
        "tracking_err_max_rad": round(float(err[ei, ej]), 3),
        "tracking_err_joint": UPPER_BODY_JOINTS[int(ej)],
        "tracking_err_at_s": round(float(t_rel[ei]), 2),
    }


def _samples_and_times(samples, t_samples) -> tuple[np.ndarray, np.ndarray | None]:
    """The usable 17-joint samples (N, 17) and their times (N,) — None when `t_samples` is not one
    time per sample. Every sample is kept, repeats included: identical rest samples are legitimate
    and timeline()'s onset needs them; a stale wire frame is dropped at the sampler instead
    (measured_frame's after_t)."""
    keep = [i for i, s in enumerate(samples) if s is not None and len(s) == 17]
    S = np.asarray([samples[i] for i in keep], dtype=float).reshape(-1, 17)
    T = (
        np.asarray([float(t_samples[i]) for i in keep], dtype=float)
        if t_samples is not None and len(t_samples) == len(samples)
        else None
    )
    return S, T


def _held_segments(traj: dict, tail_s: float = DRIVE_TAIL_S) -> list[tuple[int, int, float, float]]:
    """The command's held poses: maximal runs of consecutive rows equal (within HOLD_EQ_RAD) to the
    run's first row, as (i0, i1, t_lo, t_hi) — the rows and the time the pose is commanded. A lone
    row is a run of no duration. The final run lasts `tail_s` longer: the drive keeps streaming the
    last row that long after it (drive_server.py UB_TAIL_S)."""
    t = np.asarray(traj["t"], dtype=float)
    Q = np.asarray(traj["q"], dtype=float)
    out = []
    i = 0
    while i < len(Q):
        j = i
        while j + 1 < len(Q) and float(np.abs(Q[j + 1] - Q[i]).max()) < HOLD_EQ_RAD:
            j += 1
        out.append((i, j, float(t[i]), float(t[j]) + (tail_s if j == len(Q) - 1 else 0.0)))
        i = j + 1
    return out


def _arm_cols(side: str) -> list[int]:
    """The 7 arm joints of one side in q17 (SONIC order interleaves the sides)."""
    return [k for k, n in enumerate(UPPER_BODY_JOINTS) if n.startswith(f"{side}_")]


def _settled(traj: dict, tl: dict, model_xml, anchor: str = "grip", frame: str = "torso"):
    """settled_landing() on a timeline() dict (the samples already on the command's clock)."""
    Q = np.asarray(traj["q"], dtype=float)
    held_runs = [
        s
        for s in _held_segments(traj)
        if s[3] - s[2] >= SETTLE_WINDOW_S - 1e-9 and float(np.abs(Q[s[0]] - Q[0]).max()) > ONSET_RAD
    ]
    if not held_runs:
        return None  # nothing held long enough to read (a wave's 0.2 s holds, a shake)
    # the LAST one: a reach's goal hold (with back=True too), a gesture's apex, the last adjust of a
    # staged grasp — the pose the motion was for
    i0, i1, lo, hi = held_runs[-1]
    held = Q[i0]
    sides = [
        s
        for s in ("left", "right")
        if float(np.abs(held[_arm_cols(s)] - Q[0][_arm_cols(s)]).max()) > ONSET_RAD
    ]
    if not sides:
        return None  # only the waist holds a pose: no gripper to read
    key = "pos" if anchor == "wrist" else anchor
    t_rel = np.asarray(tl["t"], dtype=float)
    Qm = np.asarray(tl["q_meas"], dtype=float)
    mc = _scratch(_load(model_xml))
    cmd = _hand_frames(mc, held, frame, raw=True)
    # the LAST SETTLE_WINDOW_S of the hold that was sampled: the most settled pose before the
    # command moves on. The onset alignment absorbs the arm's lag, and SONIC keeps the last target
    # for 1 s after the drive falls silent, so the window is still under command.
    end = min(hi, float(t_rel[-1]))
    gap = hi - float(t_rel[-1])  # > 0: the samples stop before the hold does
    covered = gap <= SETTLE_COVER_S
    a = max(lo, end - SETTLE_WINDOW_S)
    seg = np.nonzero((t_rel >= lo - 1e-9) & (t_rel <= end + 1e-9))[0]  # the sampled hold
    win = seg[t_rel[seg] >= a - 1e-9]  # its last SETTLE_WINDOW_S
    n = int(win.size)
    hands = {int(k): _hand_frames(mc, Qm[k], frame, raw=True) for k in seg}
    out_sides: dict[str, dict] = {}
    for side in sides:
        rec: dict = {
            "settled": False,
            "point": None,
            "commanded": [round(float(v), 4) for v in cmd[side][key]],
            "err_m": None,
            "err_mm": None,
            "rot_err_deg": None,
            "settle_s": None,
            "window_s": [round(a, 3), round(end, 3)],
            "n": n,
            "joint_range_rad": None,
            "span_mm": None,
        }
        out_sides[side] = rec
        if n == 0:
            rec["why"] = "no samples in the held interval"
            continue
        pts = np.array([hands[int(k)][side][key] for k in win])
        jr = float(np.ptp(Qm[win][:, _arm_cols(side)], axis=0).max())
        span = float(np.linalg.norm(np.ptp(pts, axis=0)))
        # the settled pose: the per-joint median of the window; in torso_link only its arm joints
        # matter, so neither the measured waist nor the keyframe pelvis enters
        meas = _hand_frames(mc, np.median(Qm[win], axis=0), frame, raw=True)[side]
        e = meas[key] - cmd[side][key]
        dR = cmd[side]["R"].T @ meas["R"]
        rot = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) / 2.0))))
        # when it came to rest: the first time in the hold after which every sample's anchor point
        # stays within SETTLE_SPAN_M of the settled point
        far = [
            i
            for i, k in enumerate(seg)
            if np.linalg.norm(hands[int(k)][side][key] - meas[key]) > SETTLE_SPAN_M
        ]
        if not far:
            settle = 0.0
        elif far[-1] == len(seg) - 1:
            settle = None  # still away at the last sample
        else:
            settle = float(t_rel[seg[far[-1] + 1]]) - lo
        still = (
            covered and n >= SETTLE_MIN_SAMPLES and jr < SETTLE_RANGE_RAD and span < SETTLE_SPAN_M
        )
        rec.update(
            {
                "settled": bool(still),
                "point": [round(float(v), 4) for v in meas[key]],
                "err_m": [round(float(v), 5) for v in e],
                "err_mm": round(1000.0 * float(np.linalg.norm(e)), 2),
                "rot_err_deg": round(rot, 2),
                "settle_s": None if settle is None else round(settle, 2),
                "joint_range_rad": round(jr, 4),
                "span_mm": round(1000.0 * span, 2),
            }
        )
        if not still:
            if not covered:
                # the numbers above are of an earlier stretch: kept, but never called settled
                rec["why"] = (
                    f"telemetry ended {gap:.2f} s before the hold did: the end of the "
                    "hold was not observed"
                )
            elif n < SETTLE_MIN_SAMPLES:
                rec["why"] = f"too few samples ({n})"
            else:
                rec["why"] = (
                    f"still moving at the end of the hold ({1000.0 * span:.1f} mm, {jr:.3f} rad "
                    f"over the last {SETTLE_WINDOW_S:g} s)"
                )
    ok = all(r["settled"] for r in out_sides.values())
    return {
        "ok": ok,
        "frame": frame,
        "anchor": anchor,
        "held_rows": [int(i0), int(i1)],
        "hold_s": [round(lo, 3), round(hi, 3)],
        "sides": out_sides,
        "text": _settled_text(ok, frame, anchor, out_sides),
    }


def _settled_text(ok: bool, frame: str, anchor: str, sides: dict) -> str:
    parts = []
    hint = ""
    for side, r in sides.items():
        if r["settled"]:
            # rounded, then + 0.0: a sub-0.05 mm component prints 0.0, never -0.0
            ex, ey, ez = (round(1000.0 * v, 1) + 0.0 for v in r["err_m"])
            when = (
                f"still {r['settle_s']:.2f} s after it stopped"
                if r["settle_s"] is not None
                else "still at the end of the hold"
            )
            parts.append(
                f"{side} {r['err_mm']:.1f} mm off the command ({ex:+.1f}, {ey:+.1f}, "
                f"{ez:+.1f} mm), wrist {r['rot_err_deg']:.1f}° — {when}"
            )
        else:
            why = r["why"]
            parts.append(f"{side} {why}" if why.startswith("still") else f"{side}: {why}")
            if why.startswith("still"):
                hint = (
                    " — hold the goal pose longer in the rows (trajectory_between(..., hold_s=1.0))"
                )
            elif why.startswith("telemetry ended"):
                hint = " — the body wire stopped before the pose was released: no reading"
            elif r["n"] and not hint:
                hint = (
                    f" — too few fresh body-wire frames in the last {SETTLE_WINDOW_S:g} s: "
                    "the wire was slow or stalled"
                )
    head = "settled" if ok else "not settled"
    return f"{head} ({frame} frame, {anchor}): " + " and ".join(parts) + ("" if ok else hint)


def settled_landing(
    traj: dict,
    samples,
    t_samples,
    model_xml: str | Path = DEFAULT_MODEL,
    anchor: str = "grip",
    frame: str = "torso",
) -> dict | None:
    """Where the arm came to REST in the pose the command held, against that commanded pose
    — the accuracy a grasp gets, not the peak of a swing. landing_report's measured apex
    is the sample farthest from the start: an overshoot or a mid-swing sample, never a settled one
    (5.5 mm off at the grip on a synthetic underdamped reach whose settled pose is 0.03 mm off).

    The samples go on the command's clock (timeline()). The held pose is the LAST run of equal
    rows lasting SETTLE_WINDOW_S or more away from the start (the final run extended by the drive's
    DRIVE_TAIL_S) — so a reach wants hold_s (1.0 s): the tail alone rarely lets the arm still.
    For each side whose arm the hold moves, the last SETTLE_WINDOW_S of the hold is read: still
    when SETTLE_MIN_SAMPLES samples or more, every arm joint's range under SETTLE_RANGE_RAD and the
    `anchor` point ("wrist", "grip", "tip") spanning under SETTLE_SPAN_M. The settled pose is the
    per-joint median of that window; its anchor point and wrist rotation are compared in `frame`
    ("torso" by default, where only the arm joints count; "body" adds the measured waist and the
    keyframe's stance) with the held row's.

    Returns None when there is no onset or no held pose (a wave, a shake); else {"ok": every side
    still, "frame", "anchor", "held_rows": [i0, i1], "hold_s": [t_lo, t_hi], "sides": {side:
    {"settled", "point", "commanded", "err_m" (measured - commanded, [3]), "err_mm", "rot_err_deg",
    "settle_s" (when it stayed within SETTLE_SPAN_M, after t_lo), "window_s", "n",
    "joint_range_rad", "span_mm", "why" (when not settled)}}, "text"}. err_mm is given even when a
    side did not settle. This is tracking against the COMMAND: the solve's own residual (its
    err_m) is a separate term of a grasp's error."""
    _check_frame(frame)
    if anchor not in ANCHORS:
        raise TrajectoryError(f"anchor must be one of {', '.join(repr(a) for a in ANCHORS)}")
    S, T = _samples_and_times(samples, t_samples)
    if T is None or S.shape[0] < 2:
        return None
    tl = timeline(traj, S, T)
    if tl is None:
        return None
    return _settled(traj, tl, model_xml, anchor, frame)


def play_record(
    traj: dict,
    samples,
    t_samples,
    model_xml: str | Path = DEFAULT_MODEL,
    t_from: float | None = None,
) -> dict:
    """Everything a play left behind, ready for a JSON file in the agent's scratch: the
    timeline() fields plus the wrists (measured and commanded) at every sample. Without an onset
    it says so and carries the sample count. `t_from`: as landing_report's (the GO), so the record
    and the report find the same onset."""
    S, T = _samples_and_times(samples, t_samples)
    tl = timeline(traj, S, T, t_from) if T is not None and S.shape[0] >= 2 else None
    if tl is None:
        why, n = None, int(S.shape[0])
        if t_from is not None and T is not None:
            why = rest_at_go(traj, S, T, float(t_from))[1]
            n = int((T >= float(t_from)).sum())  # the play's, as landing_report counts them
        return {
            "note": (
                f"no onset: {why}"
                if why
                else "no onset: the arms never left the rest pose by ONSET_RAD, or too few samples"
            ),
            "n_samples": n,
        }
    rec = {"joints": list(UPPER_BODY_JOINTS), **tl}
    wm: dict[str, list] = {"left": [], "right": []}
    wc: dict[str, list] = {"left": [], "right": []}
    for row_m, row_c in zip(tl["q_meas"], tl["q_cmd"]):
        hm, hc = hand_positions(row_m, model_xml), hand_positions(row_c, model_xml)
        for side in ("left", "right"):
            wm[side].append(hm[side])
            wc[side].append(hc[side])
    rec["wrist_meas"] = wm
    rec["wrist_cmd"] = wc
    return rec


def landing_report(
    traj: dict,
    samples,
    model_xml: str | Path = DEFAULT_MODEL,
    t_samples=None,
    t_from: float | None = None,
    completed: bool = True,
) -> dict:
    """What the body did with a commanded trajectory: the measured pose farthest from the start
    (the measured apex) against the commanded apex — per-joint miss, excursion ratio, wrist
    positions. `samples` are 17-joint measurements taken while the motion ran (any rate). With
    `t_samples` (one time per sample, any clock) the report also carries the timeline: the onset,
    the largest tracking error, and a STALL — the moment the joints stopped following a command
    that kept moving (a contact, a limit, or the body's compliance) — and "settled": the
    grip where the arm came to rest in the pose the command held, in the torso frame
    (settled_landing; None when the motion holds no pose long enough to read).

    `t_from` (on the samples' clock): the GO. Samples before it are not this motion's — the device
    passes the moment the card was approved, because it samples while the card waits, and an arm
    moving before GO would otherwise be taken for the motion's onset (a pre-GO reach would read
    "settled, 0.0 mm" with the grip 510 mm from the command). The apex is read after
    it; the start pose is the rest just before it (rest_at_go), and without one there is no
    timeline and the text says why. `completed=False` (the play was stopped or halted): no
    settled reading at all — the pose was never held to its end."""
    Q = np.asarray(traj["q"], dtype=float)
    k = apex_row(traj)
    cmd = Q[k]
    cmd_exc = float(np.abs(cmd - Q[0]).max())
    out: dict = {
        "commanded_apex": [round(float(v), 3) for v in cmd],
        "commanded_wrists": hand_positions(cmd.tolist(), model_xml),
    }
    S_all, T_all = _samples_and_times(samples, t_samples)
    S, rest, no_rest = S_all, None, None
    if t_from is not None and T_all is not None:
        rest, no_rest = rest_at_go(traj, S_all, T_all, float(t_from))
        S = S_all[T_all >= float(t_from)]
    if S.shape[0] < 2:
        out["text"] = "landing unknown: no body samples during the motion"
        return out
    start = rest if rest is not None else S[0]
    j = int(np.argmax(np.abs(S - start).max(axis=1)))
    meas = S[j]
    miss = np.abs(meas - cmd)
    worst = int(np.argmax(miss))
    meas_exc = float(np.abs(meas - start).max())
    ratio = (meas_exc / cmd_exc) if cmd_exc > 1e-6 else 1.0
    mw = hand_positions(meas.tolist(), model_xml)
    cw = out["commanded_wrists"]
    wrist_err = {
        s: round(float(np.linalg.norm(np.array(mw[s]) - np.array(cw[s]))), 3)
        for s in ("left", "right")
        if s in mw and s in cw
    }
    out.update(
        {
            "measured_apex": [round(float(v), 3) for v in meas],
            "measured_wrists": mw,
            "wrist_err_m": wrist_err,
            "max_joint_err_rad": round(float(miss[worst]), 3),
            "worst_joint": UPPER_BODY_JOINTS[worst],
            "excursion_ratio": round(ratio, 2),
            "samples": int(S.shape[0]),
        }
    )
    moving = "right" if wrist_err.get("right", 0) >= wrist_err.get("left", 0) else "left"
    m_xyz = ", ".join(f"{v:+.2f}" for v in mw[moving])
    c_xyz = ", ".join(f"{v:+.2f}" for v in cw[moving])
    out["text"] = (
        f"landed: {moving} wrist at ({m_xyz}) m vs commanded ({c_xyz}) — "
        f"{wrist_err[moving] * 100:.0f} cm off; joints reached {ratio * 100:.0f} % of the "
        f"commanded excursion (largest miss {UPPER_BODY_JOINTS[worst]} {miss[worst]:.2f} rad); "
        f"{S.shape[0]} samples"
    )
    tl = timeline(traj, S_all, T_all, t_from) if T_all is not None else None
    if tl is None and no_rest:
        out["settled"] = None
        out["text"] += f"; no timeline and no settled reading: {no_rest}"
    if tl is not None:
        out.update(
            {
                "onset_s": tl["onset_s"],
                "stall": tl["stall"],
                "tracking_err_max_rad": tl["tracking_err_max_rad"],
                "tracking_err_joint": tl["tracking_err_joint"],
                "tracking_err_at_s": tl["tracking_err_at_s"],
            }
        )
        st = tl["stall"]
        if st:
            out["text"] += (
                f"; STALLED at {st['at_s']:.1f} s: {st['joint']} held still while the command "
                f"moved another {st['cmd_moved_rad']:.2f} rad — a contact, a limit, or the "
                "body's compliance (read the record)"
            )
        else:
            out["text"] += (
                f"; followed the command throughout (largest lag {tl['tracking_err_max_rad']:.2f} "
                f"rad on {tl['tracking_err_joint']} at {tl['tracking_err_at_s']:.1f} s)"
            )
        # the apex above is a peak; the settled grip is what a grasp gets
        if completed:
            settled = _settled(traj, tl, model_xml, "grip", "torso")
            out["settled"] = settled
            if settled is not None:
                out["text"] += "; " + settled["text"]
        else:
            out["settled"] = None
            out["text"] += "; no settled reading: the motion was stopped before it ended"
    return out
