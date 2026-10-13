#!/usr/bin/env python3
"""Two body-language answers for the motion library: a YES (both arms raised into an arch,
hands near each other at head height — the 'circle') and a NO (the upper body shakes 'no' — the
waist turned left and right twice, the arms eased out a little so the grippers clear the hips).
Designed with the same solver and validator as the six shipped gestures, held at the apex long
enough to read, back down the same path.

The arm-cross NO ("batsu", forearms crossed in front of the chest) is NOT buildable today: in the
MuJoCo model any arm reaching across the midline puts its upper arm (the shoulder-yaw link) into the
torso hull, and the solver refuses new self-contacts — 120 target combinations, two-stage
(rear arm first), both handednesses, chest and belly height, all "torso_link would touch
*_shoulder_yaw_link". The real arm may rest against the chest plate; allowing that one pair a
tolerance in the validator is a safety decision for the maintainers, not this script's.

    uv run --with mujoco python scripts/motion_library/build_yesno_motions.py [--hold-s 2.0]

Writes refs/robot/motions/yes_circle.json and no_shake.json, records the two in
refs/robot/poses/gestures.json and the motions README. A sign that fails validation is not written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from capra.device import upper_body as ub  # noqa: E402

OUT = REPO / "refs/robot/motions"
GESTURES = REPO / "refs/robot/poses/gestures.json"
README = OUT / "README.md"

#: wrist targets in the levelled body frame (x forward, y LEFT, z up from the soles). The
#: arms reach ~1.31 m at most (robot.md), so the circle is an arch in front of and over the face,
#: not a ring above the head; wrists 0.40 m apart keep the fingers off each other. The cross puts
#: the right forearm in front of the left with 0.12 m of depth between them.
SIGNS = {
    "yes_circle": {
        "desc": "YES — both arms raised into an arch, hands near each other at head height "
        "(a circle)",
        "targets_m": {"left": [0.32, 0.20, 1.1118], "right": [0.32, -0.20, 1.1118]},
        "hold_s": 2.0,
        "duration_s": 2.5,
    },
    "no_shake": {
        "desc": "NO — the upper body shakes 'no': waist turned left and right twice, the arms "
        "eased 0.12 rad out so the grippers clear the hips",
        # 0.45 rad asked: SONIC's waist tracked 62 % of it on the robot, ~16°
        # each way; peak speed 1.8 rad/s, under the 2.5 cap. The YAM grippers hang beside the
        # hips at SONIC's idle: turning the waist with the arms at rest drives the left hip 10 mm
        # into its gripper, so the shoulders roll out first — the solver's own lift-off
        "shake": {"amp_rad": 0.45, "period_s": 1.6, "cycles": 2, "abduct_rad": 0.12},
        "hold_s": 0.0,
        "duration_s": 4.4,
    },
    # blocked by the model's torso/upper-arm contact (see the module docstring); kept as the record
    # of what was tried, skipped by the builder
    "_no_cross_blocked": {
        "desc": "NO — forearms crossed in front of the chest, right in front of left (a cross)",
        "stages": [("left", [0.20, -0.14, 0.9118]), ("right", [0.33, 0.14, 0.9318])],
        "hold_s": 2.0,
        "duration_s": 1.6,
    },
}


def shake(
    idle, amp_rad: float, period_s: float, cycles: int, abduct_rad: float = 0.0,
    ramp_s: float = 0.6, dt: float = 0.1,
) -> dict:
    """A waist-yaw sinusoid about the idle pose: a head-shake with the whole upper body (the G1 has
    no neck joint). With `abduct_rad` both shoulders first roll out by that much over `ramp_s`
    (raised cosine), the shake runs there, and they roll back after it. Peak speed
    amp*2*pi/period (0.45 rad, 1.6 s -> 1.8 rad/s, under MAX_VEL_RAD_S 2.5; the per-row speed
    change stays under MAX_VEL_JUMP_RAD_S 1.5)."""
    import math

    k = ub.UPPER_BODY_JOINTS.index("waist_yaw_joint")
    base = list(idle)
    base[ub.UPPER_BODY_JOINTS.index("left_shoulder_roll_joint")] += abduct_rad
    base[ub.UPPER_BODY_JOINTS.index("right_shoulder_roll_joint")] -= abduct_rad
    t: list[float] = []
    q: list[list[float]] = []

    def add(ti: float, row) -> None:
        t.append(round(ti, 3))
        q.append([round(float(v), 4) for v in row])

    def ramp(a_from, a_to, t0: float) -> None:
        nr = int(round(ramp_s / dt))
        for i in range(1, nr + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / nr)
            add(t0 + i * dt, [p + a * (r - p) for p, r in zip(a_from, a_to)])

    add(0.0, idle)
    if abduct_rad:
        ramp(idle, base, 0.0)
    t0 = t[-1]
    n = int(round(cycles * period_s / dt))
    for i in range(1, n + 1):
        ti = i * dt
        # a raised-cosine envelope over the first and last half period softens the start and stop
        env = min(1.0, ti / (period_s / 2), (cycles * period_s - ti) / (period_s / 2))
        env = 0.5 - 0.5 * math.cos(math.pi * max(0.0, env))
        row = list(base)
        row[k] = idle[k] + amp_rad * env * math.sin(2 * math.pi * ti / period_s)
        add(t0 + ti, row)
    q[-1] = [round(float(v), 4) for v in base]
    if abduct_rad:
        ramp(base, idle, t[-1])
    q[-1] = list(idle)
    return {"t": t, "q": q}


def staged(idle, stages, leg_s, hold_s, gain):
    """idle -> stage 1 pose -> stage 2 pose, hold, then back along the same rows reversed. Each
    stage is solved from the pose the previous stage actually ends in (gain applied)."""
    import numpy as np

    t, q = [0.0], [list(idle)]
    start = list(idle)
    sols = []
    for k, (side, target) in enumerate(stages):
        sol = ub.solve_hands({side: target}, start)
        sols.append(sol)
        leg = ub.trajectory_between(
            start,
            sol["q"],
            duration_s=leg_s,
            hold_s=(hold_s if k == len(stages) - 1 else 0.0),
            back=False,
            gain=gain,
            via=sol["via"],
        )
        t += [round(t[-1] + x, 3) for x in leg["t"][1:]]
        q += leg["q"][1:]
        start = leg["q"][-1]
    # the way back: the forward rows (without the hold copy) in reverse, same time steps reversed
    fwd_t, fwd_q = (t[:-1], q[:-1]) if hold_s > 0 else (t, q)
    dts = np.diff(fwd_t)[::-1]
    for dt, row in zip(dts, fwd_q[::-1][1:]):
        t.append(round(t[-1] + float(dt), 3))
        q.append(row)
    return {"t": t, "q": q}, sols


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--hold-s", type=float, default=None, help="override the apex hold (s)")
    ap.add_argument("--gain", type=float, default=1.3)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    idle = list(ub.SONIC_IDLE)
    lib = json.load(open(GESTURES))
    rows = []
    for name, ent in SIGNS.items():
        if name.startswith("_") or (a.only and name not in a.only):
            continue
        hold = a.hold_s if a.hold_s is not None else ent["hold_s"]
        if ent.get("shake"):
            traj = shake(idle, **ent["shake"])
            sol = {"q": traj["q"][len(traj["q"]) // 4], "err_m": {}, "hands": {}}
        elif ent.get("stages"):
            traj, sols = staged(idle, ent["stages"], ent["duration_s"], hold, a.gain)
            sol = {
                "q": traj["q"][len(traj["q"]) // 2],
                "err_m": {k: v for s_ in sols for k, v in s_["err_m"].items()},
                "hands": ub.hand_positions(sols[-1]["q"]),
            }
        else:
            sol = ub.solve_hands(ent["targets_m"], idle)
            traj = ub.trajectory_between(
                idle,
                sol["q"],
                duration_s=ent["duration_s"],
                hold_s=hold,
                back=True,
                gain=a.gain,
                via=sol["via"],
            )
        rep = ub.validate(traj, q_now=idle)
        p = ub.save_motion(
            OUT / f"{name}.json",
            name,
            ent["desc"],
            traj,
            source="build_yesno_motions.py + solve_hands",
            targets_m=ent.get("targets_m", {}),
            designed_from="SONIC_IDLE",
            validated={k: rep[k] for k in ("duration_s", "max_vel_rad_s", "max_speed_jump_rad_s")},
            played_on_robot=False,
        )
        if ent.get("targets_m"):
            # gestures.json is the HAND-TARGET catalogue (the renderer and the shipped builder
            # re-solve every entry); a joint-space sign like the shake lives only in motions/
            lib[name] = {
                "desc": ent["desc"],
                "targets_m": ent["targets_m"],
                "hold_s": hold,
                "duration_s": ent["duration_s"],
                "q": [round(float(v), 4) for v in sol["q"]],
                "hands": sol["hands"],
            }
        err = {k: round(v, 3) for k, v in sol["err_m"].items()}
        print(
            f"  {name}: {traj['t'][-1]:.1f} s, {len(traj['t'])} rows, wrist residual {err} m, "
            f"hands {sol['hands']} -> {p.name}"
        )
        rows.append(f"| `{name}` | {traj['t'][-1]:.1f} s | validated only | {ent['desc']} |")
    json.dump(lib, open(GESTURES, "w"), indent=1)
    if README.exists() and rows:
        txt = README.read_text()
        add = [r for r in rows if r.split("|")[1].strip() not in txt]
        if add:
            README.write_text(txt.rstrip("\n") + "\n" + "\n".join(add) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
