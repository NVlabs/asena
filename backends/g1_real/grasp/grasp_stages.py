#!/usr/bin/env python3
"""From a grasp candidate to a stage chain the platform accepts: PRE-GRASP, SLIDE IN, close, LIFT,
CARRY.

The arm half of grasp_plan.py. It needs mujoco and capra.device.upper_body (the platform's model,
its trajectory builder, its validator and its contact rules); the candidates, the desk and the
corrections come from grasp_candidates.py. Ported from the first grasp session's planner so that it plans ANY candidate — GraspGenX's or the geometric fallback's — the
same way:

    Arm            multi-start damped-least-squares IK for one arm on the platform's model: the
                   grip point on a torso-frame target with the gripper's two axes, the waist and
                   the other arm as they are. Poses are JUDGED as the platform judges them (no
                   self-contact the start pose lacks, no scene penetration past its tolerance), and
                   a stage is a trajectory_between() that validate() passed.
    Rooms          how near the arm comes to the torso, the legs and the desk along a stage, on
                   the real gripper's geometry when that model exists, else on the platform's,
                   and where the hand is expected to BE, not where it is commanded.
    ChainPlanner   plan(candidate): the grasp pose (the nearest clean one to the pose the robot
                   adopted), the PRE-GRASP backed off along the grasp's approach — or, when
                   backing off fails or crowds the robot's own body, sideways out of the open jaws
                   —, SLIDE IN, LIFT, and the way out from the resting arm; carry(plan, held):
                   back to the arm's side with the object in the jaws.

THE NUMBERS A CHAIN CARRIES are fixed, so its poster (grasp_post.py) rebuilds the same stages on
the live joints: PRE-GRASP 4.0 s + 1.0 s hold through the lift-off pose (the resting arm
swung 0.25 rad out at the shoulder) and at most one more waypoint; SLIDE IN 2.5 + 1.0; LIFT
2.5 + 1.0; CARRY 6.5 + 0.5 to the resting pose swung 0.25 rad out. `desired` is where the grip
point should READ in the torso frame at each stage's end (the torso shift included), `commanded`
what the arm is asked for (the hand offset taken off): grasp_candidates.apply_corrections.

Nothing here talks to the robot. A chain that validates here was validated on the platform's
MODEL: where SONIC really puts the hand is what the two corrections stand in for.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import grasp_candidates as gc  # noqa: E402

__all__ = [
    "DURATIONS",
    "Arm",
    "ChainPlanner",
    "Rooms",
    "arm_fault",
    "build_model",
    "desk_scene",
    "held_fault",
    "rebuild",
    "verify",
]

#: (seconds of motion, seconds held) per stage: what the poster passes to trajectory_between
DURATIONS = {
    "PRE-GRASP": (4.0, 1.0),
    # held 2 s: at 1 s the device read the hand still moving at the end
    "SLIDE IN": (2.5, 2.0),
    "LIFT": (2.5, 1.0),
    "CARRY": (6.5, 0.5),
    # a CARRY that ends HELD UP in front (carry_end "hold"): a short move, then held as long as
    # the platform's 8 s cap on a trajectory leaves, for a person to take the object
    "HOLD": (3.0, 4.5),
}
LIFT_OFF_RAD = 0.25  # the resting arm swung this far out at the shoulder: the way out's first pose
IK_TOL_M, IK_TOL_DEG = 0.004, 6.0  # a stage pose: the grip point and each axis
#: the way out's second waypoint, tried one by one: (back from the desk, down, toward the arm's
#: own side) from the pre-grasp, metres — seven measured ones, then three that go up
WAY_OUT = (
    (0.10, 0.10, 0.0),
    (0.08, 0.0, 0.0),
    (0.12, 0.05, 0.0),
    (0.15, 0.12, 0.0),
    (0.08, 0.05, 0.08),
    (0.12, 0.10, 0.10),
    (0.05, 0.0, 0.10),
    (0.06, -0.06, 0.0),
    (0.0, -0.08, 0.0),
    (0.10, -0.05, 0.05),
)
#: the carry's first waypoint from the lift pose: (back from the desk, up, toward the own side)
CARRY_OUT = (
    (0.07, 0.0, 0.02),
    (0.07, 0.03, 0.0),
    (0.10, 0.0, 0.04),
    (0.05, 0.02, 0.04),
    (0.09, 0.04, 0.02),
)
#: tried only when no CARRY_OUT waypoint will do: an object picked from well inside the desk is
#: held along the fingers and still reaches over the desk after a 10 cm retreat, so the way down
#: to the rest drags it across the desk (on one recorded look, a bar's middle 13.6 cm in: the one
#: reachable grasp refused on every CARRY_OUT waypoint for the held bar's room to the desk)
CARRY_FAR = (
    (0.18, 0.08, 0.04),
    (0.24, 0.10, 0.04),
    (0.30, 0.12, 0.06),
    (0.24, 0.16, 0.08),
)
#: at a CARRY_FAR waypoint the fingers may also pitch up about the jaw axis by these (degrees):
#: pulled back with the grasp's own downward tilt the wrist folds into the chest (on that look:
#: self-contact on every far waypoint); pitched up, the held object rises off the desk instead
CARRY_PITCH_DEG = (0.0, 30.0, 60.0)
#: when no way down to the rest keeps the arm and the held object off the desk (the robot stands
#: too near it, for example with the edge 41 cm ahead), the CARRY ends HELD UP instead, at
#: one of these from the lift pose: (back from the desk, up, toward the own side, fingers pitched
#: up by degrees). The rest is then reached after a step back, or after a person takes the object
CARRY_HOLD = (
    (0.0, 0.06, 0.0, 45.0),
    (0.04, 0.06, 0.02, 45.0),
    (0.04, 0.10, 0.0, 30.0),
    (0.06, 0.08, 0.04, 30.0),
    (0.05, 0.06, 0.0, 0.0),
    (0.0, 0.08, 0.0, 0.0),
    (0.07, 0.03, 0.0, 0.0),
)
#: no stage pose may bring a wrist joint of the reaching arm within this of its limit. A chain that
#: commanded the wrist yaw to 0.03 rad of its limit at the pre-grasp and the roll to 0.03 at the
#: grasp: SONIC fell 0.6-0.7 rad short on the wrist and the grip landed 45-85 mm and 31-40 deg off.
#: Chains that kept 0.57 rad or more landed within 1-3 cm; one that kept 0.75 landed 10 mm and
#: 5 deg off at the pre-grasp
WRIST_MARGIN_RAD = 0.5
#: the way home when no Cartesian carry waypoint will do: fold the elbow at the lift to
#: this (the hand comes back toward the shoulder and up, off the desk), lower the folded arm to the
#: rest's shoulder (the hand passes close in front of the body, behind the desk's edge), extend to
#: the rest. Joint-space vias: rebuild() replays them exactly
FOLD_ELBOW_RAD = (1.6, 1.8, 2.0)
#: a CARRY that ends held up leaves the arm to the drive's own return to the rest when
#: the chain ends, which is not planned and hit the desk. Off: every chain ends at the
#: rest along a planned way
ALLOW_HOLD_END = False
#: when no way home keeps the HELD OBJECT clear but one keeps the arm and the gripper clear, the
#: CARRY takes that one: the arm goes home the way it came. The plan says so (carry_held_clear False,
#: carry_warning): the object is likely to meet the desk on the way and may be knocked out of the
#: jaws. Example: a counter 11 cm above the torso origin and 40 cm ahead; the
#: best way home brought the held bar 28 mm into the counter's edge with the arm 3-8 mm clear
RETRACE_WHEN_HELD_BLOCKED = True
#: the waist joints the solver may move with the arm when a plan asks for it (grasp_plan.py
#: --waist), as (low, high) rad from the look's own. The drive streams all 17 upper-body targets,
#: the waist's among them, to SONIC while the legs balance in place (drive_server UpperBodyJob).
#: Modest ranges: the WBC balances with the waist. Example: a counter at chest
#: height 33 cm ahead left the arm alone no way up from the rest; leaning or turning the torso
#: moves the shoulder where stepping back would have
WAIST_RANGE_RAD = {
    # yaw LOCKED: a 0.3 rad turn commanded during SLIDE IN put the
    # grip 75 mm off its command — SONIC turns the waist with the whole body, not as a joint
    "waist_yaw_joint": (0.0, 0.0),
    "waist_roll_joint": (-0.15, 0.15),
    "waist_pitch_joint": (-0.25, 0.10),
}
HELD_GEOM = "held_object"
#: a pre-grasp backed off along the fingers is taken without looking sideways when the arm keeps
#: this much room to the robot's own body on the way; below it the sideways pre-grasps are tried
#: too, and one of them is taken when it keeps SIDEWAYS_GAIN_MM more. (A bar at a desk's edge:
#: backing off 6 cm validates with 27 mm to the torso, its sideways pre-grasp keeps 33 mm.)
SELF_ROOM_OK_MM = 40
SIDEWAYS_GAIN_MM = 5
#: a stage that brings the gripper nearer than this to the desk, a neighbour or the robot's own
#: body ON THE CLEARANCE MODEL is refused, validated or not: the platform's jaws are 17 mm shorter
#: than the real fingers, and a chain it passed read -1 mm on the real geometry
MIN_ROOM_MM = 3
#: from this long into the LIFT the held object must be clear of the desk it rested on
LIFT_FREE_S = 1.2
#: what the plan records when the rooms were read on the platform's model (with the fingers'
#: travel box added in memory, as every clearance model gets): no real-gripper model file there
PLATFORM = "the platform's model with the real fingers' travel box added"
#: while the held object still rests on the desk (the lift's first LIFT_FREE_S) it may not go
#: deeper into the desk's box than this below where it started: it leaves its support, it is
#: not pressed through it (the lifts that the robot played rise from the first sample: 0 mm)
SUPPORT_DIP_MM = 2.0
#: fewer points of the object than this is no cloud to test the gripper's way against
MIN_CLOUD_POINTS = 50
#: the box build_model adds to the gripper: the fingers over their whole travel, to their real end
FINGERS_GEOM = "real_{side}_fingers"


def _ub():
    from capra.device import upper_body as ub

    return ub


def _skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def desk_scene(desk: gc.Desk, q17, thickness: float = gc.SCENE_DESK_THICKNESS_M) -> list[dict]:
    """The desk as the platform's scene box (the levelled body frame, yaw only), as
    stand_plan4.py built it: 1.0 m deep from the edge point E, 1.6 m wide, its top at E's height,
    turned to the edge. The torso pose is the look's (q17's waist)."""
    ub = _ub()
    tf = ub.torso_frame(list(q17))
    P, R = np.array(tf["pos"]), np.array(tf["R"])
    a_b = R @ desk.a
    yaw = math.degrees(math.atan2(a_b[1], a_b[0]))
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    centre = P + R @ desk.E + 0.5 * u - np.array([0.0, 0.0, thickness / 2])
    return [
        {
            "name": "desk",
            "center": [round(float(v), 4) for v in centre],
            "size": [1.0, 1.6, round(float(thickness), 4)],
            "yaw_deg": round(yaw, 2),
        }
    ]


def _pitched_up(f, j, n, deg: float) -> np.ndarray:
    """The fingers direction f turned about the jaw axis j by deg degrees, the way that raises it
    (toward the desk's normal n); j is unchanged. 0 returns f."""
    f = np.asarray(f, dtype=np.float64)
    if not deg:
        return f
    up = np.cross(np.asarray(j, dtype=np.float64), f)
    if float(up @ np.asarray(n, dtype=np.float64)) < 0.0:
        up = -up
    t = math.radians(float(deg))
    g = f * math.cos(t) + up * math.sin(t)
    return g / np.linalg.norm(g)


class Arm:
    """One arm on one model: IK, the platform's judgement of a pose, a validated stage."""

    def __init__(
        self,
        q_now,
        scene=None,
        model=None,
        side="right",
        seed=0,
        n_seeds=120,
        first_seeds=(),
        mc=None,
        waist: dict | None = None,
    ):
        import mujoco

        ub = _ub()
        self.ub, self.mj = ub, mujoco
        self.model = ub.DEFAULT_MODEL if model is None else model
        self.scene, self.side = scene, side
        self.q0 = np.array(q_now, float)
        if mc is None:
            mc = ub.scene_model(self.model, scene) if scene else ub._load(self.model)
        self.mc = ub._scratch(mc)
        m, d = self.mc["m"], self.mc["d"]
        self.m, self.d = m, d
        self.X, self.Y, self.W = np.array(ub.FINGERS_AXIS), np.array(ub.JAW_AXIS), ub.W_ROT_M
        self.J = [i for i, n in enumerate(ub.UPPER_BODY_JOINTS) if n.startswith(f"{side}_")]
        self.lo = np.array([m.jnt_range[j][0] for j in self.mc["jids"]]) + ub.LIMIT_MARGIN_RAD
        self.hi = np.array([m.jnt_range[j][1] for j in self.mc["jids"]]) - ub.LIMIT_MARGIN_RAD
        self.wrists = [
            i for i, n in enumerate(ub.UPPER_BODY_JOINTS) if n.startswith(f"{side}_wrist_")
        ]
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ub.HAND_BODIES[side])
        if waist:  # the waist moves with the arm, inside its range about the start pose
            wj = [i for i, n in enumerate(ub.UPPER_BODY_JOINTS) if n in waist]
            for i in wj:
                lo_r, hi_r = waist[ub.UPPER_BODY_JOINTS[i]]
                self.lo[i] = max(self.lo[i], self.q0[i] + lo_r)
                self.hi[i] = min(self.hi[i], self.q0[i] + hi_r)
            self.J = wj + self.J
        self.dadr = np.array(self.mc["dadr"])[self.J]
        ub._set_upper(self.mc, self.q0)
        self.base = ub._contacts(m, d)
        self.tp, self.tR = ub._express(self.mc, "torso")
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.nearest_miss = None
        rng = np.random.default_rng(seed)
        self.seeds = [np.array(s, float) for s in first_seeds] + [self.q0.copy()]
        for _ in range(max(0, n_seeds - 1)):
            s = self.q0.copy()
            s[self.J] = rng.uniform(self.lo[self.J], self.hi[self.J])
            self.seeds.append(s)

    def _kin(self, q):
        d = self.d
        d.qpos[:] = self.mc["key"]
        for a, v in zip(self.mc["qadr"], q):
            d.qpos[a] = float(v)
        self.mj.mj_kinematics(self.m, d)
        self.mj.mj_comPos(self.m, d)

    def wrist(self, q):
        """(origin, R) of the wrist in the torso frame at q; R's columns are the fingers, the jaw
        and the third axis."""
        self._kin(q)
        R = self.d.xmat[self.bid].reshape(3, 3)
        return self.tR.T @ (self.d.xpos[self.bid] - self.tp), self.tR.T @ R

    def grip(self, q) -> np.ndarray:
        p, R = self.wrist(q)
        return p + R @ (self.ub.GRIP_M * self.X)

    def ik(self, seed, grip_t, fingers_t, jaw_t, iters=250):
        """-> (q, position error m, fingers error deg, jaw error deg). ikx.py's solver; it stops
        early once the residual is under 0.02 mm and 0.01 degree, or when the clipped step no
        longer moves any joint (pinned at its limits: the remaining iterations would repeat)."""
        X, Y, W = self.X, self.Y, self.W
        tgt = self.tp + self.tR @ np.asarray(grip_t, float)
        f_des, j_des = self.tR @ np.asarray(fingers_t, float), self.tR @ np.asarray(jaw_t, float)
        q, d = np.array(seed, float), self.d
        eye = 0.01 * np.eye(9)
        for _ in range(iters):
            self._kin(q)
            R = d.xmat[self.bid].reshape(3, 3)
            p = d.xpos[self.bid] + R @ (self.ub.GRIP_M * X)
            fc, jc = R @ X, R @ Y
            jd = j_des if jc @ j_des >= 0 else -j_des
            E = np.concatenate([tgt - p, W * (f_des - fc), W * (jd - jc)])
            if np.abs(E).max() < 2e-5:
                break
            self.mj.mj_jac(self.m, d, self.jp, self.jr, p, self.bid)
            jr = self.jr[:, self.dadr]
            Jm = np.vstack([self.jp[:, self.dadr], W * (-_skew(fc) @ jr), W * (-_skew(jc) @ jr)])
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + eye, E)
            new = np.clip(q[self.J] + np.clip(dq, -0.2, 0.2), self.lo[self.J], self.hi[self.J])
            if np.abs(new - q[self.J]).max() < 1e-9:
                break
            q[self.J] = new
        self._kin(q)
        R = d.xmat[self.bid].reshape(3, 3)
        e = float(np.linalg.norm(tgt - (d.xpos[self.bid] + R @ (self.ub.GRIP_M * X))))
        return (
            q,
            e,
            math.degrees(math.acos(max(-1.0, min(1.0, float((R @ X) @ f_des))))),
            math.degrees(math.acos(min(1.0, abs(float((R @ Y) @ j_des))))),
        )

    def judge(self, q) -> str:
        """'ok' or what the platform would refuse the pose for (judged from the start pose)."""
        ub, mj = self.ub, self.mj
        ub._set_upper(self.mc, q)
        new = ub._new_contacts(self.m, self.d, self.base)
        if new:
            a, b = next(iter(new))
            nm = lambda i: mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_BODY, i)  # noqa: E731
            return f"self-contact {nm(a)}/{nm(b)}"
        hit = ub._scene_block(self.m, self.d, self.mc.get("scene") or {})
        return f"{hit['link']} {-hit['dist'] * 1000:.0f} mm into {hit['name']}" if hit else "ok"

    def poses(self, grip_t, fingers_t, jaw_t, tol_m=IK_TOL_M, tol_deg=IK_TOL_DEG):
        """Every distinct clean pose (nearest the start first) and the tally of what failed.
        self.nearest_miss then holds the start that came nearest without reaching: {"mm", "deg",
        "q"} (None when every start reached)."""
        ok, why = [], {}
        self.nearest_miss = None
        for s in self.seeds:
            q, e, fa, ja = self.ik(s, grip_t, fingers_t, jaw_t)
            if e > tol_m or fa > tol_deg or ja > tol_deg:
                why["not reached"] = why.get("not reached", 0) + 1
                cost = e + 0.001 * max(fa, ja)  # a degree counts like a millimetre
                if self.nearest_miss is None or cost < self.nearest_miss["cost"]:
                    self.nearest_miss = {"cost": cost, "mm": e * 1000, "deg": max(fa, ja), "q": q}
                continue
            v = self.judge(q)
            if v == "ok":
                ok.append(q)
            else:
                k = _reason(v)
                why[k] = why.get(k, 0) + 1
        near = [q for q in ok if self.wrist_margin(q) < WRIST_MARGIN_RAD]
        if near:
            k = f"a wrist joint within {WRIST_MARGIN_RAD} rad of its limit"
            why[k] = why.get(k, 0) + len(near)
            ok = [q for q in ok if self.wrist_margin(q) >= WRIST_MARGIN_RAD]
        ok.sort(key=lambda q: float(np.abs(q - self.q0).max()))
        uniq = []
        for q in ok:
            if all(np.abs(q - u).max() > 0.15 for u in uniq):
                uniq.append(q)
        return uniq, why

    def wrist_margin(self, q) -> float:
        """How near the reaching arm's wrist joints come to their limits at q (rad, the least)."""
        q = np.asarray(q, dtype=np.float64)
        lo = self.lo - self.ub.LIMIT_MARGIN_RAD  # the model's own limits (lo/hi carry a margin)
        hi = self.hi + self.ub.LIMIT_MARGIN_RAD
        return float(min(min(q[k] - lo[k], hi[k] - q[k]) for k in self.wrists))

    def leg(self, qa, qb, dur, hold=0.3, via=None):
        """One stage through the platform's own trajectory + validate: (traj or None, text,
        nearest scene mm)."""
        ub = self.ub
        try:
            tr = ub.trajectory_between(
                list(map(float, qa)),
                list(map(float, qb)),
                duration_s=dur,
                hold_s=hold,
                via=[list(map(float, v)) for v in via] if via else None,
                model_xml=self.model,
            )
            rep = ub.validate(tr, self.model, list(map(float, qa)), self.scene)
        except ub.TrajectoryError as ex:
            return None, str(ex)[:160], None
        near = [
            o.get("min_dist_m")
            for o in (rep.get("scene") or [])
            if not o.get("touch") and o.get("min_dist_m") is not None
        ]
        return tr, "ok", (round(min(near) * 1000) if near else None)


def _reason(v: str) -> str:
    """A judge() or validate() refusal without its numbers, for a tally: "right_gripper 12 mm
    into desk" -> "right_gripper into the desk"; "collision at t=2.50 s: right_gripper hits desk
    (penetration 7 mm) — ..." -> "collision: right_gripper hits desk"."""
    if " mm into " in v:
        link, name = v.split(" mm into ")
        return f"{link.rsplit(' ', 1)[0]} into the {name}"
    head, sep, rest = v.partition(":")
    if not sep:
        return v[:80]
    head = head.split(" at t=")[0]
    for cut in (" (", " = ", " moves ", " changes ", " is commanded "):
        rest = rest.split(cut)[0]
    return f"{head}: {rest.strip()}"[:80]


def _move_end(traj) -> float:
    """When the arm stops moving in a stage: the last row's time, less a final hold."""
    t, Q = np.asarray(traj["t"], float), np.asarray(traj["q"], float)
    return float(t[-2] if len(t) > 2 and np.abs(Q[-1] - Q[-2]).max() < 1e-9 else t[-1])


def ramp(traj, o0, o1):
    """An offset that goes from o0 at a stage's start to o1 when its motion ends, then stays:
    a function of time, for Rooms and the sweep."""
    o0, o1 = np.asarray(o0, float), np.asarray(o1, float)
    end = max(_move_end(traj), 1e-6)
    return lambda t: o0 + (o1 - o0) * min(1.0, max(0.0, t / end))


def build_model(model_xml, scene, side: str = "right", *, held=None):
    """`model_xml` with the scene's boxes in its world and, on the `side` gripper, what the
    platform's model lacks — compiled in memory (no file is written); the dict
    upper_body.scene_model returns.

    ALWAYS added: the two fin-ray fingers over their whole travel, open to closed, as ONE box
    (x 0.133 .. 0.222 m, as wide as the open fingers' outer faces, 20 mm thick: our own numbers,
    yam_graspgenx.wrist_primitives). The platform's one jaws box ends at 0.205 m: a pose with
    5 mm to spare at its end would put 12 mm of real finger into the desk. One box and not two
    open fingers, because the same model reads the LIFT and the CARRY, after the jaws have closed
    on the object: the space between the open fingers is then finger.
    held: the held object (grasp_candidates.held_primitive: a box or a cylinder in the wrist
    frame) as one geom, HELD_GEOM."""
    import mujoco
    import yam_graspgenx as yg

    ub = _ub()
    base = ub._load(model_xml)
    spec = mujoco.MjSpec.from_file(base["path"])
    objs = ub.add_scene_geoms(spec, scene, base["z0"], collide=True) if scene else []
    name = f"{side}_gripper"
    body = spec.body(name) if hasattr(spec, "body") else spec.find_body(name)
    if body is None:
        raise ValueError(f"the model {base['path']} has no body {name!r}")

    def add(geom_name, kind, size, pos, R=None, rgba=(0.2, 0.6, 0.2, 0.4)):
        g = body.add_geom()
        g.name = geom_name
        g.type = kind
        g.size[:] = size
        g.pos[:] = [float(v) for v in pos]
        if R is not None:
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(R, dtype=np.float64).reshape(9))
            g.quat[:] = quat
        g.contype = g.conaffinity = 1
        g.group = 3
        g.rgba[:] = rgba

    fingers = [f for f in yg.wrist_primitives(1.0) if f["link"].startswith("finger_")]
    lo = np.min([f["center"] - f["half"] for f in fingers], axis=0)
    hi = np.max([f["center"] + f["half"] for f in fingers], axis=0)
    add(
        FINGERS_GEOM.format(side=side),
        mujoco.mjtGeom.mjGEOM_BOX,
        list((hi - lo) / 2),
        (lo + hi) / 2,
    )
    if held is not None:
        if held["type"] == "cylinder":
            size = [float(held["radius"]), float(held["half_height"]), 0.0]
            kind = mujoco.mjtGeom.mjGEOM_CYLINDER
        else:
            size, kind = [float(v) for v in held["half"]], mujoco.mjtGeom.mjGEOM_BOX
        add(HELD_GEOM, kind, size, held["pos"], held["R"], rgba=(0.2, 0.7, 0.3, 1.0))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]
    mujoco.mj_forward(m, d)
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ub.UPPER_BODY_JOINTS]
    geoms = {}
    for i, ob in enumerate(objs):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"scene:{ob['name']}")
        geoms[int(gid)] = {"name": ob["name"], "touch": ob["touch"], "order": i}
    return {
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


class Rooms:
    """The nearest the reaching arm comes to the torso, to the legs (and the other arm) and to
    the scene along a trajectory, in millimetres: stand_plan4.py's room(), read where the hand
    is EXPECTED TO BE rather than where it is commanded.

    `off`: what to add to the robot's place against the scene, in the torso frame of the model's
    start pose — a vector, or a function of the trajectory's time (ramp()). The arm is commanded
    'desired - hand offset + torso shift', so in a still model its gripper sits that far from
    where it will really be against the desk: a top-down pinch commanded 16 mm high would read
    16 mm of room it does not have, a pinch at the edge 4 mm less than it has. The whole robot
    is moved by `off` (its own distances do not change, its distances to the scene do), which
    needs the model's pelvis on a free joint: a model without one is refused."""

    def __init__(self, arm: Arm, side: str = "right"):
        mj, m = arm.mj, arm.m
        self.arm = arm
        self.nm = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        nm = self.nm
        if not (m.njnt and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and m.jnt_qposadr[0] == 0):
            raise ValueError(
                f"the clearance model {arm.mc.get('path')} has no free joint under its pelvis: "
                "the rooms cannot be read where the hand is expected to be"
            )
        coll = [
            g
            for g in range(m.ngeom)
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] != 0
        ]
        held = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, HELD_GEOM)
        coll = [g for g in coll if g != held]
        other = "left" if side == "right" else "right"
        far = (f"{side}_elbow", f"{side}_wrist", f"{side}_gripper")
        self.own = (f"{side}_shoulder", *far)
        self.far = [g for g in coll if nm(g).startswith(far)]
        self.armg = self.far + [g for g in coll if nm(g).startswith(f"{side}_shoulder")]
        self.torso = [g for g in coll if nm(g) == "torso_link"]
        self.legs = [
            g
            for g in coll
            if nm(g) == "pelvis"
            or "hip" in nm(g)
            or "knee" in nm(g)
            or "waist" in nm(g)
            or nm(g).startswith(f"{other}_")
        ]
        self.body = [g for g in coll if not nm(g).startswith(self.own)]
        scene = arm.mc.get("scene") or {}
        self.scene = list(scene)
        self.desk = [g for g, ob in scene.items() if ob["name"] == "desk"]
        self.things = [g for g in scene if g not in self.desk]
        self.held = held if held >= 0 else None
        self._ft = np.zeros(6)

    def _pose(self, q, off=None) -> None:
        a = self.arm
        d = a.d
        d.qpos[:] = a.mc["key"]
        if off is not None:
            d.qpos[:3] += a.tR @ np.asarray(off, float)
        for adr, v in zip(a.mc["qadr"], q):
            d.qpos[adr] = float(v)
        a.mj.mj_kinematics(a.m, d)

    def _samples(self, traj, off):
        """(t, q, offset) on the validator's own 20 Hz samples."""
        ub = self.arm.ub
        t, Q = ub.resample(*ub.normalize(traj, list(traj["q"][0])))
        at = off if callable(off) else (lambda _t: off)
        return [(float(ti), q, at(float(ti))) for ti, q in zip(t, Q)]

    def place_held(self, held: dict) -> None:
        """Put the model's held geom where `held` says (the wrist frame). Its pose is data of
        the compiled model: one model serves every grasp pose of the same object (a compiled
        model of the robot is ~100 MB, a compile a good part of a second)."""
        mj, m = self.arm.mj, self.arm.m
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, np.ascontiguousarray(held["R"], dtype=np.float64).reshape(9))
        m.geom_pos[self.held] = np.asarray(held["pos"], dtype=np.float64)
        m.geom_quat[self.held] = quat

    def _dist(self, A, B) -> float:
        mj, a = self.arm.mj, self.arm
        return min(mj.mj_geomDistance(a.m, a.d, ga, gb, 0.3, self._ft) for ga in A for gb in B)

    def of(self, traj, off=None, legs=(0.0, None)) -> dict:
        """{"torso", "legs", "desk"} in mm over the trajectory ("desk": the nearest scene box,
        the desk or a neighbour). `legs` = (from, to): the legs count only between these times
        (the resting arm hangs against the hip: a stage that starts or ends there says when)."""
        out = {"torso": 9.0, "legs": 9.0, "desk": 9.0}
        pairs = [("torso", self.far, self.torso), ("legs", self.far, self.legs)]
        if self.scene:
            pairs.append(("desk", self.armg, self.scene))
        t_lo, t_hi = legs
        for ti, q, o in self._samples(traj, off):
            self._pose(q, o)
            for key, A, B in pairs:
                if key == "legs" and (ti < t_lo or (t_hi is not None and ti > t_hi)):
                    continue
                out[key] = min(out[key], self._dist(A, B))
        return {k: round(v * 1000) for k, v in out.items()}

    def at(self, q, off=None) -> dict:
        """{"torso", "legs", "desk"} in mm at one pose."""
        self._pose(q, off)
        out = {"torso": self._dist(self.far, self.torso), "legs": self._dist(self.far, self.legs)}
        out["desk"] = self._dist(self.armg, self.scene) if self.scene else 9.0
        return {k: round(v * 1000) for k, v in out.items()}

    def held_room(self, traj, off=None, t0: float = 0.0) -> dict:
        """The held object's nearest approach along the trajectory: {"desk": (mm, t) — from t0 on
        only: it rests on the desk when the lift begins —, "dip": (mm, t) how much DEEPER into
        the desk than at the first sample it goes before t0 (0 or less; (0, 0) with t0 = 0): the
        object may leave its support, not be pressed through it —, "things": (mm, t) the other
        scene boxes, "body": (mm, t, link) the robot's own body, not its own arm}.
        stand_plan4.py's bar_room(), which ignored the desk before t0; needs a model built with
        `held`."""
        desk, things, body = (9.0, 0.0), (9.0, 0.0), (9.0, 0.0, "")
        first, dip = None, (0.0, 0.0)
        for ti, q, o in self._samples(traj, off):
            self._pose(q, o)
            if self.desk:
                dd = self._dist([self.held], self.desk)
                if first is None:
                    first = dd
                if ti >= t0:
                    if dd < desk[0]:
                        desk = (dd, ti)
                elif dd - first < dip[0]:
                    dip = (dd - first, ti)
            if self.things:
                dd = self._dist([self.held], self.things)
                if dd < things[0]:
                    things = (dd, ti)
            for g in self.body:
                db = self._dist([self.held], [g])
                if db < body[0]:
                    body = (db, ti, self.nm(g))
        return {
            "desk": (round(desk[0] * 1000), desk[1]),
            "dip": (round(dip[0] * 1000, 1), dip[1]),
            "things": (round(things[0] * 1000), things[1]),
            "body": (round(body[0] * 1000), body[1], body[2]),
        }


def arm_fault(rm: dict) -> str | None:
    """Why a stage's rooms (Rooms.of) refuse it, or None: the arm or the gripper within
    MIN_ROOM_MM of the robot's own body or of a scene box."""
    words = {"torso": "the robot's own torso", "legs": "its own legs or the other arm"}
    low = min(rm, key=rm.get)
    if rm[low] >= MIN_ROOM_MM:
        return None
    what = words.get(low, "the desk or a neighbour")
    return f"the arm or the gripper comes within {MIN_ROOM_MM} mm of {what}"


def held_fault(hr: dict) -> str | None:
    """Why the held object's rooms (Rooms.held_room) refuse a stage, or None. No ranking bonus
    here: scoring the body 15 mm kinder than the desk let a carry pass with the bar 1 mm INSIDE
    the torso."""
    for key, what in (
        ("body", "the robot's own body"),
        ("things", "a neighbour"),
        ("desk", "the desk"),
    ):
        if hr[key][0] < MIN_ROOM_MM:
            return f"the held object comes within {MIN_ROOM_MM} mm of {what}"
    dip = hr.get("dip")
    if dip is not None and dip[0] < -SUPPORT_DIP_MM:
        return (
            f"the held object is pressed {-dip[0]:.0f} mm into the desk as it leaves it "
            f"(at {dip[1]:.2f} s)"
        )
    return None


def rebuild(plan: dict, q_live=None, model=None) -> dict:
    """The chain's arm stages rebuilt and validated exactly as the poster rebuilds them, on
    `q_live` (default the plan's own start, q0): the planned right arm on the live waist and left
    arm, the lift-off pose on the live joints, the stage durations. Returns {stage:
    {"trajectory", "report"}}; raises upper_body.TrajectoryError where the platform would refuse.
    The platform's check alone: verify() adds the planner's own."""
    ub = _ub()
    model = ub.DEFAULT_MODEL if model is None else model
    J = ub.UPPER_BODY_JOINTS
    side = plan.get("side", "right")
    q_live = [float(v) for v in (plan["q0"] if q_live is None else q_live)]

    waist = bool(plan.get("waist_planned"))  # grasp_plan.py --waist: the waist is the plan's

    def here(q):
        return [
            float(q[k])
            if n.startswith(f"{side}_") or (waist and n.startswith("waist_"))
            else q_live[k]
            for k, n in enumerate(J)
        ]

    swing = -LIFT_OFF_RAD if side == "right" else LIFT_OFF_RAD
    k_roll = J.index(f"{side}_shoulder_roll_joint")
    lift_off = list(q_live)
    lift_off[k_roll] += swing
    q_pre, q_grasp, q_lift = here(plan["q_pre"]), here(plan["q_grasp"]), here(plan["q_lift"])
    via = ([lift_off] + [here(v) for v in plan["via"][1:]]) if plan.get("via") else None
    legs = [
        ("PRE-GRASP", q_live, q_pre, via),
        ("SLIDE IN", q_pre, q_grasp, None),
        ("LIFT", q_grasp, q_lift, None),
    ]
    if plan.get("carry_end") == "hold" and plan.get("q_hold") is not None:
        legs.append(("CARRY", q_lift, here(plan["q_hold"]), None))
    elif plan.get("carry_via") is not None:
        q_end = list(q_live)
        q_end[k_roll] += swing
        legs.append(("CARRY", q_lift, q_end, [here(v) for v in plan["carry_via"]]))
    out = {}
    for name, qa, qb, v in legs:
        held_up = name == "CARRY" and plan.get("carry_end") == "hold"
        dur, hold = DURATIONS["HOLD" if held_up else name]
        tr = ub.trajectory_between(qa, qb, duration_s=dur, hold_s=hold, via=v, model_xml=model)
        out[name] = {"trajectory": tr, "report": ub.validate(tr, model, qa, plan["scene"])}
    return out


def verify(plan: dict, q_live=None, *, clearance_model="plan") -> dict:
    """The chain AS IT WILL BE POSTED, put through every check the planner made — not the
    platform's validator alone. rebuild() builds the stages on `q_live` (default the plan's own
    start); then, on those exact trajectories (ChainPlanner.check): the arm's rooms on the
    clearance model where the hand is expected to be; the solved grasp pose's real boxes against
    the desk as a solid; the open gripper's way to the pre-grasp and in, against the object's
    cloud; the held object, attached where the rebuilt grasp pose holds it, through LIFT and
    CARRY. The object and its cloud are the plan's own (`object`, `object_cloud`), in the LOOK's
    torso frame: with a waist that has moved since, the live arm is read in that frame.

    clearance_model: "plan" takes the plan's own (the real gripper's model file when it is on
    this machine); a path; or None for the platform's model. Either gets the fingers' travel box.

    Returns {"stages": rebuild()'s dict, "rooms", "held", "swept", "clearance", "problems":
    [str], "skipped": [str], "notes": [str], "planner"}. `problems` empty AND `skipped` empty
    means the chain passed everything the planner checks; `skipped` names a check that could NOT
    be made here (a plan without its object or its cloud: grasp_post.py refuses to post such a
    chain); `notes` are for the reader (the rooms read on another model than the plan's). Raises
    upper_body.TrajectoryError where the platform would refuse a stage."""
    side = plan.get("side", "right")
    q0 = [float(v) for v in plan["q0"]]
    q_live = q0 if q_live is None else [float(v) for v in q_live]
    stages = rebuild(plan, q_live)
    skipped, notes = [], []
    if clearance_model == "plan":
        clearance_model = plan.get("clearance_model")
        if clearance_model in (None, "platform", PLATFORM):
            clearance_model = None
        elif not Path(clearance_model).expanduser().exists():
            notes.append(
                f"the plan's clearance model {clearance_model} is not on this machine: the rooms "
                "are read on the platform's model with the fingers' travel box"
            )
            clearance_model = None
    pts = None
    try:
        pts = np.asarray(plan.get("object_cloud"), dtype=float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
    except (TypeError, ValueError):
        pass
    if pts is None or len(pts) < MIN_CLOUD_POINTS:
        pts = None
        skipped.append(
            f"the plan carries no cloud of the object (object_cloud, {MIN_CLOUD_POINTS} points "
            "or more): the gripper's way in cannot be tested against it"
        )
    obj = plan.get("object")
    fault = "the plan carries no object" if obj is None else gc.object_fault(obj, pts)
    if fault:
        obj = None
        skipped.append(
            f"the plan's object cannot be held through the lift and the carry: {fault} (object: "
            "axes, extents, base_centre..., as grasp_plan.py writes them)"
        )
    desk = gc.Desk(plan["n_t"], plan["c_t"], plan["edge_fit"], plan["E0"])
    pl = ChainPlanner(
        q_live, desk, plan["scene"], plan.get("corrections"), side=side, n_seeds=1,
        clearance_model=clearance_model, obj=obj, object_points=pts, q_look=q0,
    )  # fmt: skip
    out = pl.check({k: v["trajectory"] for k, v in stages.items()})
    if plan.get("carry_held_clear") is False:  # declared by the planner (RETRACE_WHEN_HELD_BLOCKED)
        held_carry = [x for x in out["problems"] if x.startswith("CARRY: the held object")]
        out["problems"] = [x for x in out["problems"] if x not in held_carry]
        notes += [f"declared by the plan: {x}" for x in held_carry]
    out.update(stages=stages, clearance=pl.clearance, skipped=skipped, notes=notes, planner=pl)
    return out


class ChainPlanner:
    """Candidates -> chains, for one look: the start pose q0 (17 joints, SONIC order), the desk,
    the scene boxes (body frame) and the corrections (grasp_corrections.json's dict, or None).

    The IK, the judgement of a pose and every validate() are the platform's model: that is what
    the device will check the chain against. The ROOMS are read on a model with the real
    fingers' reach: `clearance_model` — the real gripper's own model file — or, with None, the
    platform's model; either gets the fingers' travel box (build_model). Never the platform's
    jaws as they are: they end 17 mm short of the fingers.

    `obj` (points.mask_to_points' result, or its summary) and `object_points` (its cloud): the
    platform's scene does not hold the object (it is meant to end between the jaws), so it is
    tested here — the open gripper against its points on the way to the pre-grasp, on the way in
    and at the solved grasp pose, and, once held (grasp_candidates.held_primitive, seen from the
    wrist as the solved pose holds it), against the desk, the neighbours and the robot's own body
    through LIFT and CARRY. Without them those tests are skipped.

    FRAMES. The desk, the object, its cloud and the corrections are in the torso frame OF THE
    LOOK. The arm's FK is in the torso frame at q0. They are one frame when q0 is the look's own
    pose (planning); `q_look` names the look's joints when q0 is something else (verify() on the
    live joints, the waist moved): every wrist pose is then taken into the look's frame before
    it meets the desk or the object."""

    def __init__(
        self,
        q0,
        desk: gc.Desk,
        scene: list,
        corrections: dict | None = None,
        *,
        side: str = "right",
        model=None,
        clearance_model=None,
        n_seeds: int = 120,
        obj: dict | None = None,
        object_points=None,
        q_look=None,
        waist_free: bool = False,
    ):
        ub = _ub()
        self.ub = ub
        self.waist_free = bool(waist_free)
        self.q0 = np.array(q0, float)
        self.obj = obj
        self.obj_pts = None if object_points is None else np.asarray(object_points, float)
        self.desk, self.scene, self.side = desk, scene, side
        self.corr = corrections or {}
        self.model = ub.DEFAULT_MODEL if model is None else model
        self.clearance_path = self.model if clearance_model is None else str(clearance_model)
        self.clearance = (
            PLATFORM if clearance_model is None else str(Path(self.clearance_path).expanduser())
        )
        self.J = ub.UPPER_BODY_JOINTS
        self.R_IDX = [k for k, n in enumerate(self.J) if n.startswith(f"{side}_")]
        self.own = -desk.e if side == "right" else desk.e
        # p_look = Rl @ p_here + pl, for a point in the torso frame at q0
        self.Rl, self.pl = np.eye(3), np.zeros(3)
        if q_look is not None:
            t0, t1 = ub.torso_frame(list(map(float, q_look))), ub.torso_frame(list(map(float, q0)))
            R0, R1 = np.array(t0["R"]), np.array(t1["R"])
            self.Rl = R0.T @ R1
            self.pl = R0.T @ (np.array(t1["pos"]) - np.array(t0["pos"]))
        first = []
        self.q_ref = self.q0.copy()
        q_hold = (self.corr.get("adopted_pose") or {}).get("q17")
        if q_hold is not None and (self.corr.get("adopted_pose") or {}).get("enabled", True):
            self.q_ref[self.R_IDX] = np.asarray(q_hold, float)[self.R_IDX]
            first = [self.q_ref.copy()]
        self.arm = Arm(
            q0, scene, model=self.model, side=side, n_seeds=n_seeds, first_seeds=first,
            waist=WAIST_RANGE_RAD if self.waist_free else None,
        )  # fmt: skip
        self.rooms = Rooms(self._clearance_arm(None), side)
        self._held_rooms: dict = {}
        self.k_roll = self.J.index(f"{side}_shoulder_roll_joint")
        self.lift_off = self.q0.copy()
        self.lift_off[self.k_roll] += -LIFT_OFF_RAD if side == "right" else LIFT_OFF_RAD
        hand = self.corr.get("hand_offsets") or {}
        on = hand.get("enabled", True)
        self.w = np.asarray(hand.get("default", (0, 0, 0)), float) if on else np.zeros(3)
        self.w_by = (
            {k: np.asarray(v, float) for k, v in (hand.get("by_stage") or {}).items()} if on else {}
        )
        # where the hand IS against the look's scene minus where it is commanded, per stage
        # (the same for every candidate): the hand offset less the torso shift. Look frame.
        zero = {k: np.zeros(3) for k in ("PRE-GRASP", "GRASP", "LIFT")}
        _des, cmd = gc.apply_corrections(zero, desk, self.corr)
        self.off = {k: -cmd[k] for k in zero}
        self.off["REST"] = np.zeros(3)

    # ---- frames, models

    def _clearance_arm(self, held) -> Arm:
        mc = build_model(self.clearance_path, self.scene, self.side, held=held)
        return Arm(self.q0, self.scene, model=self.clearance_path, side=self.side, n_seeds=1, mc=mc)

    def _held(self, held: dict) -> Rooms:
        """The rooms of the clearance model carrying `held`: one model per shape of the held
        object, its geom moved to this grasp's pose. The answer is good until the next call."""
        size = (held["radius"], held["half_height"]) if held["type"] == "cylinder" else held["half"]
        key = (held["type"], *np.round(np.ravel(size), 6))
        if self._held_rooms.get("key") != key:
            rooms = Rooms(self._clearance_arm(held), self.side)
            self._held_rooms = {"key": key, "rooms": rooms}
        self._held_rooms["rooms"].place_held(held)
        return self._held_rooms["rooms"]

    def _here(self, v) -> np.ndarray:
        """A look-frame vector in the torso frame at q0 (what Rooms moves the robot by)."""
        return self.Rl.T @ np.asarray(v, float)

    def _span(self, traj, a: str, b: str):
        """The offset along a stage that starts at stage-end `a` and ends at `b`, for Rooms."""
        return ramp(traj, self._here(self.off[a]), self._here(self.off[b]))

    def scene_wrist(self, q, off) -> tuple[np.ndarray, np.ndarray]:
        """(p, R) of the wrist at q in the LOOK's torso frame, where the hand is expected to be:
        its FK plus `off` (a look-frame vector)."""
        p, R = self.arm.wrist(q)
        return self.Rl @ p + self.pl + np.asarray(off, float), self.Rl @ R

    def held_at(self, qg) -> dict | None:
        """The held object as the wrist of the solved grasp pose qg holds it, or None without an
        object."""
        if self.obj is None:
            return None
        p, R = self.scene_wrist(qg, self.off["GRASP"])
        return gc.held_primitive(self.obj, wrist=(R, p))

    def _w(self, key: str) -> np.ndarray:
        return self.w_by.get(key, self.w)

    def _near_ref(self, q) -> float:
        return float(np.abs(np.asarray(q)[self.R_IDX] - self.q_ref[self.R_IDX]).max())

    # ---- the checks, shared by the planner and by verify()

    def grasp_fault(self, qg) -> str | None:
        """Why the SOLVED grasp pose will not do, or None. The candidate was screened at its
        ideal pose and either roll of the wrist; the solver's pose is up to IK_TOL off it and has
        one roll, so it is tested itself, where the hand is expected to be: the clearance
        model's rooms, the real boxes against the desk as a solid, and against the object's
        points."""
        at = self.off["GRASP"]
        fault = arm_fault(self.rooms.at(qg, self._here(at)))
        if fault:
            return f"at the grasp pose {fault}"
        p, R = self.scene_wrist(qg, at)
        d, part = gc.wrist_clearance(R, p, self.desk)
        if d < gc.DESK_CLEAR_M - 1e-6:
            least = f"{gc.DESK_CLEAR_M * 1000:.0f} mm"
            return f"the solved grasp pose leaves the real {part} under {least} from the desk"
        if self.obj_pts is not None and len(self.obj_pts):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            if gc.sweep_hits(T[None], self.obj_pts)[0]:
                return "the solved grasp pose puts the open gripper through the object"
        return None

    def sweeps(self, traj, off) -> bool:
        """Does the open real gripper pass through the object's points along `traj`? The wrist on
        the validator's own 20 Hz samples of the motion, the stage's final pose included, each
        where the hand is expected to be (`off`: a look-frame vector as a function of time)."""
        if self.obj_pts is None or not len(self.obj_pts):
            return False
        ub = self.ub
        t, Q = ub.resample(*ub.normalize(traj, list(traj["q"][0])))
        poses = []
        for ti, q in zip(t, Q):
            T = np.eye(4)
            T[:3, 3], T[:3, :3] = self.scene_wrist(q, off(float(ti)))
            poses.append(T)
        return bool(gc.sweep_hits(np.stack(poses), self.obj_pts).any())

    def check(self, stages: dict) -> dict:
        """Every check of the planner on a finished chain's trajectories ({stage: trajectory},
        PRE-GRASP, SLIDE IN, LIFT and, when there is one, CARRY): {"rooms": {stage: {...}},
        "held": {stage: {...}} | None, "swept": bool | None, "problems": [str]}."""
        spans = {
            "PRE-GRASP": ("REST", "PRE-GRASP"),
            "SLIDE IN": ("PRE-GRASP", "GRASP"),
            "LIFT": ("GRASP", "LIFT"),
            "CARRY": ("LIFT", "REST"),
        }
        problems, rooms = [], {}
        for name, tr in stages.items():
            legs = (1.0, None) if name == "PRE-GRASP" else (0.0, None)
            rooms[name] = self.rooms.of(tr, self._span(tr, *spans[name]), legs)
            fault = arm_fault(rooms[name])
            if fault:
                problems.append(f"{name}: {fault} (rooms mm {rooms[name]})")
        qg = stages["SLIDE IN"]["q"][-1]
        fault = self.grasp_fault(qg)
        if fault:
            problems.append(f"SLIDE IN: {fault}")
        swept = None
        if self.obj_pts is not None and len(self.obj_pts):
            swept = False
            for name in ("PRE-GRASP", "SLIDE IN"):
                a, b = spans[name]
                if self.sweeps(stages[name], ramp(stages[name], self.off[a], self.off[b])):
                    swept = True
                    problems.append(f"{name}: the open gripper would push the object on its way")
        held = None
        primitive = self.held_at(qg)
        if primitive is not None:
            rooms_h = self._held(primitive)
            held = {}
            for name in ("LIFT", "CARRY"):
                if name not in stages:
                    continue
                tr = stages[name]
                t0 = LIFT_FREE_S if name == "LIFT" else 0.0
                held[name] = rooms_h.held_room(tr, self._span(tr, *spans[name]), t0)
                fault = held_fault(held[name])
                if fault:
                    problems.append(f"{name}: {fault} ({held[name]})")
        return {"rooms": rooms, "held": held, "swept": swept, "problems": problems}

    def check_reach(self, traj, out_s: float) -> list[str]:
        """The reach test's own trajectory (out to the pre-grasp in out_s, held, back the same
        way): its rooms and its sweep against the object, the hand's offset growing on the way
        out and shrinking on the way back. The problems, empty when there are none."""
        end = float(traj["t"][-1])

        def share(t):
            return min(1.0, max(0.0, t / out_s), max(0.0, (end - t) / out_s))

        problems = []
        pre = self.off["PRE-GRASP"]
        rm = self.rooms.of(traj, lambda t: self._here(pre) * share(t), (1.0, end - 1.0))
        fault = arm_fault(rm)
        if fault:
            problems.append(f"REACH TEST: {fault} (rooms mm {rm})")
        if self.sweeps(traj, lambda t: pre * share(t)):
            problems.append("REACH TEST: the open gripper would push the object on its way")
        return problems

    # ---- PRE-GRASP, SLIDE IN, LIFT

    def plan(self, cand: dict, max_poses: int = 3) -> dict:
        """One candidate -> {"status": "ok", "plan": {...}, "approach": "back" | "sideways",
        "n_poses", "n_chains", "seconds"} or {"status": "unreachable" | "no chain", "why": {reason:
        count}, ...}. The plan has no CARRY yet (carry() adds it)."""
        t0 = time.time()
        f, j, G = cand["fingers"], cand["jaw"], cand["grip"]
        _des, cmd = gc.apply_corrections({"GRASP": G}, self.desk, self.corr)
        poses, why = self.arm.poses(cmd["GRASP"], f, j)
        if not poses:
            out = {"status": "unreachable", "why": why, "n_poses": 0, "seconds": time.time() - t0}
            miss = self.arm.nearest_miss
            if miss is not None and why.get("not reached", 0) == sum(why.values()):
                out["short_mm"], out["short_deg"] = round(miss["mm"], 1), round(miss["deg"], 1)
                out["short_judge"] = self.arm.judge(miss["q"])
            return out
        poses.sort(key=self._near_ref)
        offs = gc.approach_offsets(cand, self.desk, self.side)
        lifts = gc.lift_offsets(cand, self.desk, self.side)
        fails: dict[str, int] = {}
        good = []
        for q in poses[:max_poses]:
            fault = self.grasp_fault(q)
            if fault:
                fails[fault] = fails.get(fault, 0) + 1
            else:
                good.append(q)

        def best_of(group: str) -> tuple[dict | None, int]:
            got: list[dict] = []
            for qg in good:
                for words, d in offs[group]:
                    chain = self._chain(cand, qg, d, words, lifts, fails)
                    if chain is not None:
                        near = [
                            k
                            for k in ("q_pre", "q_lift")
                            if self.arm.wrist_margin(chain[k]) < WRIST_MARGIN_RAD
                        ]
                        if near:
                            why = f"a wrist joint within {WRIST_MARGIN_RAD} rad of its limit at "
                            why += "/".join(k[2:] for k in near)
                            fails[why] = fails.get(why, 0) + 1
                            chain = None
                    if chain is not None:
                        chain["approach"] = group
                        got.append(chain)
                if got:
                    break  # the first grasp pose (nearest the adopted one) that gives a chain
            if not got:
                return None, 0
            top = max(c["score"] for c in got)
            near_top = (c for c in got if c["score"] >= top - 2)
            return max(near_top, key=lambda c: c["self_min"]), len(got)

        best, n_chains = best_of("back")
        if best is None or best["self_min"] < SELF_ROOM_OK_MM:
            side, n_side = best_of("sideways")
            n_chains += n_side
            if side is not None and (
                best is None
                or (
                    side["score"] >= best["score"] - 2
                    and side["self_min"] >= best["self_min"] + SIDEWAYS_GAIN_MM
                )
            ):
                best = side
        if best is None:
            return {
                "status": "no chain",
                "why": fails,
                "n_poses": len(poses),
                "seconds": time.time() - t0,
            }
        return {
            "status": "ok",
            "plan": best,
            "approach": best["approach"],
            "n_poses": len(poses),
            "n_chains": n_chains,
            "seconds": time.time() - t0,
        }

    def _chain(self, cand, qg, d, words, lifts, fails) -> dict | None:
        arm, desk, off = self.arm, self.desk, self.off
        f, j, G = cand["fingers"], cand["jaw"], cand["grip"]

        def fail(k):
            fails[k] = fails.get(k, 0) + 1

        scene_pts = {"PRE-GRASP": G + d, "GRASP": G}
        des, cmd = gc.apply_corrections(scene_pts, desk, self.corr)
        qp, ep, fp, jp = arm.ik(qg, cmd["PRE-GRASP"], f, j)
        if ep > IK_TOL_M or max(fp, jp) > IK_TOL_DEG:
            return fail("pre-grasp not reached")
        v = arm.judge(qp)
        if v != "ok":
            return fail("pre-grasp: " + _reason(v))
        s2, txt, d2 = arm.leg(qp, qg, *DURATIONS["SLIDE IN"])
        if s2 is None:
            return fail("SLIDE IN: " + _reason(txt))
        if self.sweeps(s2, ramp(s2, off["PRE-GRASP"], off["GRASP"])):
            return fail("SLIDE IN: the open gripper would push the object on its way in")
        rm2 = self.rooms.of(s2, self._span(s2, "PRE-GRASP", "GRASP"))
        if arm_fault(rm2):
            return fail("SLIDE IN: " + arm_fault(rm2))
        held = self.held_at(qg)
        rooms_h = None if held is None else self._held(held)
        lift, lift_fault = None, "no LIFT reached and valid"
        for lwords, dl in lifts:
            des_l, cmd_l = gc.apply_corrections({"LIFT": G + dl}, desk, self.corr)
            ql, el, fl, jl = arm.ik(qg, cmd_l["LIFT"], f, j)
            if el > IK_TOL_M or max(fl, jl) > IK_TOL_DEG or arm.judge(ql) != "ok":
                continue
            s3, txt, d3 = arm.leg(qg, ql, *DURATIONS["LIFT"])
            if s3 is None:
                continue
            up = self._span(s3, "GRASP", "LIFT")
            rm3 = self.rooms.of(s3, up)
            hr3 = None if rooms_h is None else rooms_h.held_room(s3, up, LIFT_FREE_S)
            fault = arm_fault(rm3) or (None if hr3 is None else held_fault(hr3))
            if fault:
                lift_fault = "LIFT: " + fault
                continue
            lift = (lwords, dl, ql, s3, d3, des_l["LIFT"], cmd_l["LIFT"], rm3, hr3)
            break
        if lift is None:
            return fail(lift_fault)
        lwords, dl, ql, s3, d3, des_lift, cmd_lift, rm3, hr3 = lift
        out = self._way_out(qp, des["PRE-GRASP"], f, j)
        if out is None:
            return fail("PRE-GRASP: no way out from the resting arm that is valid and clear")
        s1, via, d1, rm1 = out
        rm = {"PRE-GRASP": rm1, "SLIDE IN": rm2, "LIFT": rm3}
        self_min = min(min(v["torso"], v["legs"]) for v in rm.values())
        desk_min = min(v["desk"] for v in rm.values())
        # the jaw as the solved pose holds it: the wrist's own y, not the candidate's axis
        _p, Rg = arm.wrist(qg)
        js = j if float(Rg[:, 1] @ j) >= 0 else -j
        R_des = np.column_stack([f, js, np.cross(f, js)])
        e, a, n = desk.e, desk.a, desk.n
        plan = {
            "yaw": math.degrees(math.atan2(float(f @ e), float(f @ a))),
            "R_des": R_des.tolist(),
            "G": np.asarray(G, float).tolist(),
            "room": rm,
            "self_min": self_min,
            "score": min(self_min, 2 * desk_min),
            "s": float(-(d @ e)),
            "b": float(-(d @ a)),
            "dz": float(dl @ n),
            "r": float(-(dl @ e)),
            "pre_grasp": words,
            "lift": lwords,
            "near_adopted_rad": self._near_ref(qp),
            "q_pre": qp.tolist(),
            "q_grasp": np.asarray(qg).tolist(),
            "q_lift": ql.tolist(),
            "via": via,
            "stages": {"PRE-GRASP": s1, "SLIDE IN": s2, "LIFT": s3},
            "desk_mm": {"PRE-GRASP": d1, "SLIDE IN": d2, "LIFT": d3},
            "desired": {
                "PRE-GRASP": des["PRE-GRASP"].tolist(),
                "GRASP": des["GRASP"].tolist(),
                "LIFT": des_lift.tolist(),
            },
            "desired_scene": {
                "PRE-GRASP": (G + d).tolist(),
                "GRASP": G.tolist(),
                "LIFT": (G + dl).tolist(),
            },
            "commanded": {
                "PRE-GRASP": cmd["PRE-GRASP"].tolist(),
                "GRASP": cmd["GRASP"].tolist(),
                "LIFT": cmd_lift.tolist(),
            },
        }
        if held is not None:
            plan["held"] = held
            plan["bar"] = {
                "lift_desk_mm": hr3["desk"][0],
                "lift_dip_mm": hr3["dip"][0],
                "lift_body_mm": hr3["body"][0],
                "lift_things_mm": hr3["things"][0],
            }
        return plan

    def _way_out(self, qp, des_pre, f, j):
        """The PRE-GRASP stage from the resting arm: the lift-off pose first, then at most one
        waypoint out in front of the desk; the option whose transit stays furthest from the desk
        and from the robot's own body on the clearance model, does not come within MIN_ROOM_MM
        of anything and does not pass through the object. (stage, via, desk mm, rooms)."""
        arm, desk = self.arm, self.desk
        lift_off = self.lift_off.tolist()
        options = [[lift_off]]
        for back, drop, side in WAY_OUT:
            wp = des_pre - desk.a * back - desk.n * drop + self.own * side
            qv, ev, _, _ = arm.ik(qp, wp - self._w("PRE-GRASP"), f, j)
            if ev < 0.01 and arm.judge(qv) == "ok":
                options.append([lift_off, qv.tolist()])
        # the folded way up (the chain's way home, reversed): fold the elbow at the rest, raise
        # the folded arm to the pre-grasp's shoulder (the hand rises close in front of the body,
        # behind the desk's edge), then reach out to the pre-grasp. Example: a
        # counter's front 31 cm ahead at chest height, every waypoint way up passed through it
        ke = self.J.index(f"{self.side}_elbow_joint")
        for e in FOLD_ELBOW_RAD:
            v1 = self.lift_off.copy()
            v1[ke] = e
            v2 = np.array(qp, dtype=np.float64)
            v2[ke] = max(float(v2[ke]), e)
            options.append([lift_off, v1.tolist(), v2.tolist()])
        best = None
        for via in options:
            s1, _txt, d1 = arm.leg(self.q0, qp, *DURATIONS["PRE-GRASP"], via=via)
            if s1 is None:
                continue
            if self.sweeps(s1, ramp(s1, self.off["REST"], self.off["PRE-GRASP"])):
                continue
            rm = self.rooms.of(s1, self._span(s1, "REST", "PRE-GRASP"), (1.0, None))
            if arm_fault(rm):
                continue
            dd = min(rm.values())
            if best is None or dd > best[0]:
                best = (dd, s1, via, d1, rm)
        return None if best is None else best[1:]

    # ---- CARRY

    def carry(self, plan: dict) -> dict | None:
        """Add the CARRY to a plan, in place: from the lift pose back from the desk and down to
        the arm's resting pose swung LIFT_OFF_RAD out (at the measured rest itself the gripper
        sits against the hip in the model: a contact the validator accepts only as a START). The
        waypoint (CARRY_OUT; CARRY_FAR only when none of those will do) and the vias are chosen
        for the HELD OBJECT's room to the desk and the body
        (plan["held"]; without it the arm alone is scored); an option that brings the arm or the
        held object within MIN_ROOM_MM of anything is refused. Returns the plan, or None with
        plan["carry_fail"] saying why no CARRY will do."""
        arm, desk = self.arm, self.desk
        R_des = np.array(plan["R_des"])
        f, j = R_des[:, 0], R_des[:, 1]
        ql = np.array(plan["q_lift"])
        q_rest = self.lift_off.copy()
        rooms_h = self._held(plan["held"]) if plan.get("held") is not None else None
        back_vias = list(reversed((plan.get("via") or [])[1:]))
        options, fails, blocked = [], [], []
        for tier in (CARRY_OUT, CARRY_FAR):  # the far waypoints only when the near ones fail
            pitches = (0.0,) if tier is CARRY_OUT else CARRY_PITCH_DEG
            for back, up, side, pitch in ((*w, p) for w in tier for p in pitches):
                fp = _pitched_up(f, j, desk.n, pitch)
                wp = (
                    np.array(plan["desired"]["LIFT"])
                    - desk.a * back
                    + desk.n * up
                    + self.own * side
                )
                qw, ew, fw, jw = arm.ik(ql, wp - self._w("PRE-GRASP"), fp, j)
                verdict = arm.judge(qw) if ew <= 0.008 and max(fw, jw) <= 8 else None
                wpt = f"waypoint {back * 100:.0f} back/{up * 100:.0f} up/{side * 100:.0f} out"
                if pitch:
                    wpt += f", fingers {pitch:.0f} deg up"
                if verdict != "ok":
                    fails.append(
                        f"{wpt}: {verdict or f'IK {ew * 1000:.0f} mm, {max(fw, jw):.0f} deg'}"
                    )
                    continue
                tried = []
                for extra in (back_vias, back_vias[-1:], []):
                    if extra in tried:
                        continue
                    tried.append(extra)
                    via = [qw.tolist()] + list(extra)
                    tr, txt, _dk = arm.leg(ql, q_rest, *DURATIONS["CARRY"], via=via)
                    if tr is None:
                        fails.append(f"{wpt} + {len(extra)} more: {_reason(txt)}")
                        continue
                    home = self._span(tr, "LIFT", "REST")
                    rm = self.rooms.of(tr, home)
                    hr = rooms_h.held_room(tr, home) if rooms_h else None
                    fault = arm_fault(rm) or (None if hr is None else held_fault(hr))
                    if fault:
                        fails.append(f"{wpt} + {len(extra)} more: {fault}")
                        if arm_fault(rm) is None and hr is not None:  # only the held object
                            blocked.append(
                                (hr["desk"][0], tr, via, hr, rm, (back, up, side), pitch)
                            )
                        continue
                    # the score: the held object's room to the desk, to the body
                    # (15 mm kinder: it passes the torso on every way back) and the arm's to
                    # the desk
                    score = rm["desk"]
                    if hr is not None:
                        score = min(hr["desk"][0], hr["things"][0], hr["body"][0] + 15, rm["desk"])
                    options.append((score, tr, via, hr, rm, (back, up, side), pitch))
            if options:
                break
        end = "rest"
        if not options:  # fold the elbow, lower the folded arm, extend to the rest
            ke = self.J.index(f"{self.side}_elbow_joint")
            wr = [self.J.index(f"{self.side}_wrist_{w}_joint") for w in ("roll", "pitch", "yaw")]
            for e in FOLD_ELBOW_RAD:
                for keep_wrist in (True, False):
                    v1 = ql.copy()
                    v1[ke] = max(float(v1[ke]), e)
                    v2 = q_rest.copy()
                    v2[ke] = e
                    if keep_wrist:  # the held object keeps its attitude while the arm comes down
                        v2[wr] = ql[wr]
                    wpt = f"fold the elbow to {e:.1f} rad, lower, extend"
                    if keep_wrist:
                        wpt += ", the wrist kept"
                    via = [v1.tolist(), v2.tolist()]
                    tr, txt, _dk = arm.leg(ql, q_rest, *DURATIONS["CARRY"], via=via)
                    if tr is None:
                        fails.append(f"{wpt}: {_reason(txt)}")
                        continue
                    home = self._span(tr, "LIFT", "REST")
                    rm = self.rooms.of(tr, home)
                    hr = rooms_h.held_room(tr, home) if rooms_h else None
                    fault = arm_fault(rm) or (None if hr is None else held_fault(hr))
                    if fault:
                        fails.append(f"{wpt}: {fault}")
                        if arm_fault(rm) is None and hr is not None:
                            blocked.append((hr["desk"][0], tr, via, hr, rm, (0.0, 0.0, 0.0), 0.0))
                        continue
                    score = rm["desk"]
                    if hr is not None:
                        score = min(hr["desk"][0], hr["things"][0], hr["body"][0] + 15, rm["desk"])
                    options.append((score, tr, via, hr, rm, (0.0, 0.0, 0.0), 0.0))
        if not options and ALLOW_HOLD_END:  # no way down to the rest: end HELD UP
            for back, up, side, pitch in CARRY_HOLD:
                fp = _pitched_up(f, j, desk.n, pitch)
                wp = (
                    np.array(plan["desired"]["LIFT"])
                    - desk.a * back
                    + desk.n * up
                    + self.own * side
                )
                qw, ew, fw, jw = arm.ik(ql, wp - self._w("PRE-GRASP"), fp, j)
                verdict = arm.judge(qw) if ew <= 0.008 and max(fw, jw) <= 8 else None
                wpt = f"hold {back * 100:.0f} back/{up * 100:.0f} up/{side * 100:.0f} out"
                if pitch:
                    wpt += f", fingers {pitch:.0f} deg up"
                if verdict != "ok":
                    fails.append(
                        f"{wpt}: {verdict or f'IK {ew * 1000:.0f} mm, {max(fw, jw):.0f} deg'}"
                    )
                    continue
                tr, txt, _dk = arm.leg(ql, qw, *DURATIONS["HOLD"])
                if tr is None:
                    fails.append(f"{wpt}: {_reason(txt)}")
                    continue
                home = self._span(tr, "LIFT", "LIFT")
                rm = self.rooms.of(tr, home)
                hr = rooms_h.held_room(tr, home) if rooms_h else None
                fault = arm_fault(rm) or (None if hr is None else held_fault(hr))
                if fault:
                    fails.append(f"{wpt}: {fault}")
                    continue
                score = rm["desk"]
                if hr is not None:
                    score = min(hr["desk"][0], hr["things"][0], hr["body"][0] + 15, rm["desk"])
                options.append((score, tr, None, hr, rm, (back, up, side), pitch, qw))
            end = "hold" if options else "rest"
        held_clear = True
        if not options and blocked and RETRACE_WHEN_HELD_BLOCKED:
            options = [max(blocked, key=lambda o: o[0])]  # the held object's least intrusion
            held_clear = False
        if not options:
            plan["carry_fail"] = fails[:6]
            return None
        if end == "hold":
            score, tr, via, hr, rm, wpt, pitch, q_hold = max(options, key=lambda o: o[0])
            plan["q_hold"] = q_hold.tolist()
        else:
            score, tr, via, hr, rm, wpt, pitch = max(options, key=lambda o: o[0])
        plan.update(
            carry_held_clear=held_clear,
            carry_warning=None
            if held_clear
            else (
                f"the arm goes home the way it came, its rooms kept; the held object comes "
                f"{-hr['desk'][0]:.0f} mm into the desk on the way and is likely to be knocked out "
                "of the jaws: step back before the CARRY to bring it home"
            ),
            carry_end=end,
            carry_pitch_deg=pitch,
            carry=tr,
            carry_via=via,
            q_rest=q_rest.tolist(),
            carry_room=rm,
            carry_wpt=list(wpt),
            carry_score=score,
        )
        if hr is not None:
            plan.setdefault("bar", {}).update(
                carry_desk_mm=hr["desk"][0],
                carry_desk_t=hr["desk"][1],
                carry_things_mm=hr["things"][0],
                carry_body_mm=hr["body"][0],
                carry_body_t=hr["body"][1],
                carry_body_link=hr["body"][2],
            )
        plan["stages"]["CARRY"] = tr
        q_end = np.array(plan["q_hold"]) if end == "hold" else q_rest
        plan["desired"]["CARRY"] = [float(v) for v in arm.grip(q_end)]
        return plan
