#!/usr/bin/env python3
"""Post a planned grasp chain (grasp_plan.py's JSON) to the device as a proposal.

The chain of a plan file as cards, for any object: the stages are rebuilt on the
LIVE joints (the planned arm on the waist and the other arm as they are now), checked here with
the platform's validator AND with the planner's own checks (the real fingers' rooms, the solved
grasp pose against the desk, the way in against the object's cloud, the held object through LIFT
and CARRY: grasp_stages.verify; the plan carries the object and its cloud, and a plan without
them is not posted), and sent to the device's upper_body tool. The device validates again and
puts one card per stage on the deck: NOTHING MOVES until a person presses GO, stage by stage. A
waist that has moved more than 0.05 rad since the look refuses the post (--waist-ok overrides):
the plan is for that look. "Since the look" means since the look's BODY SAMPLE (the plan's q0):
grasp_plan.py refuses a look whose body sample is not its frame's, a plan made past that
refusal (--stale-body-ok) is named here before anything else, and a plan that does not say how
its look was paired (one made by an older planner) is not posted: plan again.

    grasp_post.py <plan.json> chain --base http://192.168.123.166:5580 [--dry]
        five cards: PRE-GRASP, SLIDE IN, close (the plan's expected width), LIFT, CARRY
    grasp_post.py <plan.json> reach --base ... [--dry]
        one card: out to the commanded pre-grasp, hold 2 s, back the same way (no grasp): the
        test of where the hand really lands, before the first chain of a session. (3 s out; where
        the platform finds that too abrupt, 3.5 s out and 1 s held.)

--base is the device server and has no default on purpose: http://192.168.123.166:5580 from the
Mac (the gate token for the live-joints read: $CAPRA_TOK, else ~/.capra/gate_token — `just
groot-token-pull`), http://127.0.0.1:5580 on the Thor. --dry reads the joints, rebuilds, validates
and stops: nothing is posted. It needs mujoco: `uv run --no-sync --with mujoco python ...`.

The answer (where each stage landed, HOLDING / EMPTY) is printed and saved beside the plan as
<plan>_<mode>_result_<unix time>.txt. The call waits for the person's cards: up to 25 minutes.

Rehearse it without the robot against replay_look.py on loopback: the live-joints read, the rebuild and the local validation, and the
device server's own argument checks on the chain it would receive.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: the waist the plan was made at against the live one: past this the torso frame the targets
#: live in has turned enough to say so (0.02 rad at 0.3 m is 6 mm)
WAIST_WARN_RAD = 0.02
#: ...and past this the chain is not posted: 0.05 rad at 0.3 m is 15 mm, more than the finger
#: ends are kept short of the desk
WAIST_REFUSE_RAD = 0.05


#: the jaws' opening for the chain's first card (the service's travel is 3..91 mm)
OPEN_MM = 90.0


def look_fault(plan: dict) -> str | None:
    """Why the plan's LOOK cannot be taken as one moment, or None. The waist guard below compares
    the live joints with the plan's q0, which is the look's body sample: it is blind to a body
    sample that was not the frame's. So the plan must say how far apart the two were
    (`body_gap_s`, `stale_body_ok`: grasp_plan.py writes them),
    and a gap past grab_look.MAX_BODY_GAP_S must have been accepted by a person at plan time."""
    import grab_look

    if "body_gap_s" not in plan or "stale_body_ok" not in plan:
        return (
            "the plan does not say how far its look's body sample was from its frame "
            "(body_gap_s, stale_body_ok): an older planner made it, without the check of the "
            "look and with the grasp's hand offset on the lift. Plan again "
            "with grasp_plan.py"
        )
    stale = grab_look.body_gap_fault(plan["body_gap_s"])
    if stale and not plan["stale_body_ok"]:
        return f"the plan's look: {stale}, and no --stale-body-ok is recorded. Plan again"
    return None


def live_joints(base: str, timeout_s: float = 5.0) -> list[float]:
    """The 29 measured joints from the device's /raw/body (token-gated from the network)."""
    headers = {}
    tok = os.environ.get("CAPRA_TOK")
    if not tok:
        try:
            tok = Path("~/.capra/gate_token").expanduser().read_text().strip()
        except OSError:
            tok = ""
    if tok:
        headers["X-Capra-Token"] = tok
    req = urllib.request.Request(base.rstrip("/") + "/raw/body", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        body = json.loads(r.read())
    q = body.get("q")
    if not isinstance(q, list) or len(q) != 29:
        raise ValueError(f"/raw/body answered no 29 joints: {str(body)[:200]}")
    return [float(v) for v in q]


def build(plan: dict, q_live: list[float], mode: str) -> tuple[dict, list[str]]:
    """The tool's params for `mode` on the live joints: (params, the lines to print). The chain
    is rebuilt on the live joints and put through the platform's validator AND the planner's own
    checks (grasp_stages.verify: the real fingers' rooms, the solved grasp pose against the desk,
    the way in against the object's cloud, the held object through LIFT and CARRY); what is
    posted is exactly what was checked — the reach test's own round trip included. Raises
    upper_body.TrajectoryError where the platform would refuse, and ValueError with the reasons
    where the planner's checks do, or where one of them could not be made (a plan that does not
    carry its object and its cloud: grasp_plan.py's plans do)."""
    import grasp_stages as gs

    from capra.device import upper_body as ub

    J = ub.UPPER_BODY_JOINTS
    side = plan.get("side", "right")
    checked = gs.verify(plan, q_live)
    lines = [f"rooms read on {checked['clearance']}"]
    lines += [f"note: {note}" for note in checked["notes"]]
    if checked["skipped"]:
        raise ValueError(
            "a check the planner makes cannot be made on this plan, so it is not posted ("
            + "; ".join(checked["skipped"])
            + "): plan again with grasp_plan.py"
        )
    if checked["problems"]:
        raise ValueError("; ".join(checked["problems"]))
    rebuilt = checked["stages"]
    for name, r in rebuilt.items():
        rep, rm = r["report"], checked["rooms"][name]
        lines.append(
            f"{name:10} ok: {rep['duration_s']} s, {len(r['trajectory']['t'])} rows; "
            f"{rep.get('scene_text')}; rooms mm {rm}"
        )
    for name, hr in (checked["held"] or {}).items():
        lines.append(
            f"{name:10} the held object: desk {hr['desk'][0]} mm, neighbours {hr['things'][0]} mm, "
            f"own body {hr['body'][0]} mm ({hr['body'][2]})"
        )
    if mode == "reach":

        def here(q):
            return [float(q[k]) if n.startswith(f"{side}_") else q_live[k] for k, n in enumerate(J)]

        lift_off = list(q_live)
        swing = -gs.LIFT_OFF_RAD if side == "right" else gs.LIFT_OFF_RAD
        lift_off[J.index(f"{side}_shoulder_roll_joint")] += swing
        via = ([lift_off] + [here(v) for v in plan["via"][1:]]) if plan.get("via") else None
        # the chain's own PRE-GRASP path (checked above), out, held, and back the same way:
        # 3 s and 2 s, as a reach test on the robot played them; where that asks a joint for too abrupt
        # a change of speed, 3.5 s and 1 s (8 s is the platform's cap; 1 s held still reads a
        # landing)
        tr = rep = last = None
        for dur, hold in ((3.0, 2.0), (3.5, 1.0)):
            try:
                tr = ub.trajectory_between(
                    q_live, here(plan["q_pre"]), duration_s=dur, hold_s=hold, back=True, via=via
                )
                rep = ub.validate(tr, ub.DEFAULT_MODEL, q_live, plan["scene"])
            except ub.TrajectoryError as exc:
                lines.append(f"REACH TEST  {dur:g} s out, {hold:g} s held: refused ({exc})")
                tr = rep = None
                last = exc
                continue
            # the same path as the chain's PRE-GRASP at another pace is another set of poses:
            # the planner's rooms and the object's cloud are read on THIS round trip
            faults = checked["planner"].check_reach(tr, dur)
            if faults:
                raise ValueError("; ".join(faults))
            break
        if rep is None:
            raise last
        lines.append(
            f"REACH TEST  ok: {rep['duration_s']} s, {len(tr['t'])} rows; {rep.get('scene_text')}; "
            "its own rooms and its way past the object checked as the chain's"
        )
        summary = (
            f"REACH TEST (no grasp): {side} gripper out to the pre-grasp pose by the "
            f"{plan.get('name', 'object')}, hold {hold:g} s, back the same way"
        )
        return {"trajectory": tr, "scene": plan["scene"], "summary": summary}, lines
    close = plan.get("close") or {"name": "close", "gripper": side, "width_mm": 18}
    # the jaws rest nearly closed and open only here, as the chain's own first card: opening at the
    # rest pose, before the arm moves, keeps the swing of the
    # pads away from the object
    stages = [
        {"name": "open", "gripper": side, "width_mm": OPEN_MM},
        {"name": "PRE-GRASP", "trajectory": rebuilt["PRE-GRASP"]["trajectory"]},
        {"name": "SLIDE IN", "trajectory": rebuilt["SLIDE IN"]["trajectory"]},
        {"name": "close", "gripper": close["gripper"], "width_mm": close["width_mm"]},
        {"name": "LIFT", "trajectory": rebuilt["LIFT"]["trajectory"]},
    ]
    if "CARRY" in rebuilt:
        stages.append({"name": "CARRY", "trajectory": rebuilt["CARRY"]["trajectory"]})
    lines.append(f"open       {side} gripper to {OPEN_MM:g} mm, before the arm moves")
    lines.append(f"close      {close['gripper']} gripper, expecting {close['width_mm']:g} mm")
    summary = plan.get("summary") or f"GRASP the {plan.get('name', 'object')} and bring it back"
    return {"stages": stages, "scene": plan["scene"], "summary": summary}, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="post a planned grasp chain to the device (a proposal)"
    )
    ap.add_argument("plan", help="grasp_plan.py's plan JSON")
    ap.add_argument("mode", nargs="?", default="chain", choices=["chain", "reach"])
    ap.add_argument(
        "--base",
        required=True,
        help="the device server: http://192.168.123.166:5580 from the Mac, http://127.0.0.1:5580 "
        "on the Thor",
    )
    ap.add_argument("--dry", action="store_true", help="rebuild and validate only: post nothing")
    ap.add_argument(
        "--waist-ok",
        action="store_true",
        help=f"post although the waist has moved more than {WAIST_REFUSE_RAD} rad since the look",
    )
    a = ap.parse_args(argv)
    from capra.device import upper_body as ub

    plan = json.loads(Path(a.plan).read_text())
    fault = look_fault(plan)
    if fault:
        print(f"[{a.mode}] REFUSED: {fault}")
        return 1
    if plan.get("stale_body_ok"):
        gap = plan.get("body_gap_s")
        print(
            f"[{a.mode}] *** this plan's look paired its frame with a body sample "
            f"{'an unknown time' if gap is None else f'{gap:+.1f} s'} from it (--stale-body-ok at "
            "plan time): the plan's start pose and the waist compared below are that sample's, "
            "not the frame's moment. If the robot moved between the two, take a new look.",
            flush=True,
        )
    try:
        body = live_joints(a.base)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[{a.mode}] REFUSED: the live joints could not be read from {a.base}: {exc}")
        return 1
    q_live = [body[i] for i in ub.UB_FROM_BODY]
    dev = np.abs(np.array(q_live) - np.array(plan["q0"]))
    waist = float(dev[:3].max())
    print(
        f"[{a.mode}] live joints differ from the plan's start by at most {dev.max():.3f} rad "
        f"(waist {waist:.3f})",
        flush=True,
    )
    if waist > WAIST_WARN_RAD:
        print(
            f"[{a.mode}] *** the waist has moved {waist:.3f} rad since the look: the torso frame "
            f"the targets were measured in has turned, about {waist * 300:.0f} mm at 0.3 m. "
            "Take a new look and plan again.",
            flush=True,
        )
    if waist > WAIST_REFUSE_RAD and not a.waist_ok:
        print(
            f"[{a.mode}] REFUSED: more than {WAIST_REFUSE_RAD} rad of waist since the look: the "
            "same arm joints would put the hand centimetres from where the plan means it "
            "(--waist-ok posts it all the same)"
        )
        return 1
    try:
        params, lines = build(plan, q_live, a.mode)
    except ub.TrajectoryError as exc:
        print(f"[{a.mode}] REFUSED locally (the device would refuse it too): {exc}")
        return 1
    except ValueError as exc:
        print(f"[{a.mode}] REFUSED locally (the planner's own checks, on the live joints): {exc}")
        return 1
    for line in lines:
        print(f"[{a.mode}] {line}", flush=True)
    if a.dry:
        print(f"[{a.mode}] dry run: not posted", flush=True)
        return 0
    req = urllib.request.Request(
        a.base.rstrip("/") + "/tool/upper_body",
        data=json.dumps({"params": params}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1500) as resp:
            d = json.loads(resp.read())
        txt = d.get("text") or d.get("message") or json.dumps(d)
    except urllib.error.HTTPError as exc:
        txt = f"CALL REFUSED ({exc.code}): {exc.read().decode(errors='replace')[:2000]}"
    except Exception as exc:  # noqa: BLE001 — whatever happened, it goes into the result file
        txt = f"CALL FAILED: {exc!r}"
    print(f"[{a.mode}] answered after {time.time() - t0:.0f} s:\n{txt}", flush=True)
    out = Path(a.plan).with_name(f"{Path(a.plan).stem}_{a.mode}_result_{int(t0)}.txt")
    out.write_text(str(txt))
    print(f"[{a.mode}] saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
