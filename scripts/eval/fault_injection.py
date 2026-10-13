"""Fault injection — the gate the tag freeze must pass.

An error-injection table: every induced fault must be blocked by a layer
named in advance, so a claim about the safety chain is a table anyone can
re-run, not a belief. Each fault below is INDUCED (offline against the
code's own contracts, live against a running stack) and must be refused
by the layer named in advance; any unexpected non-block ABORTS the freeze.

    # safe anywhere (no motion, no robot): the offline half
    uv run python scripts/eval/fault_injection.py --offline

    # on the Thor, robot HUNG or on the MuJoCo twin, human present:
    uv run python scripts/eval/fault_injection.py --live \
        --drive tcp://127.0.0.1:5562 --facade tcp://127.0.0.1:5566

Faults marked LIVE-MOTION are deliberately NOT automated: F5/F8 cut power
paths and press the physical remote, which is a human act by design. They
print their procedure and record the human's verdict.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field

REPO_HINT = "run from the repo root"


@dataclass
class Fault:
    id: str
    what: str
    layer: str          # the blocking layer, NAMED IN ADVANCE
    kind: str           # offline | live | live-motion
    result: str = "not run"
    detail: str = ""
    passed: bool | None = None
    evidence: list = field(default_factory=list)


def _drive_call(addr: str, action: str, params: dict, ms: int = 4000) -> dict:
    import zmq
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, ms)
    s.setsockopt(zmq.SNDTIMEO, 1000)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(addr)
        s.send_json({"action": action, "params": params})
        return s.recv_json()
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"transport: {exc}"}
    finally:
        s.close(0)


def offline_faults() -> list[Fault]:
    """Faults provable from the code's own contracts — no robot, no motion.
    These are the ones a CI-style gate can run every time."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                    "backends", "g1_mujoco"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                    "backends", "g1_real", "sonic"))
    from drive_server import (  # noqa: PLC0415
        DELTA_MAX_M,
        HEARTBEAT_TIMEOUT_S,
        PATH_MAX_LEN_M,
        PATH_MAX_WAYPOINTS,
        check_drive_auth,
    )
    from nav_facade import PROBE_OK, TOKEN_REQUIRED, check_auth  # noqa: PLC0415

    out: list[Fault] = []

    f = Fault("F9", "unauthenticated GO from a non-broker LAN host",
              "facade token boundary (check_auth)", "offline")
    tok = "T" * 32
    blocked = all(check_auth(a, {}, tok) is not None for a in
                  ("nav_set_goal", "nav_leg", "nav_campaign_go", "nav_tick"))
    passes = all(check_auth(a, {"token": tok}, tok) is None for a in
                 ("nav_set_goal", "nav_leg", "nav_campaign_go"))
    f.passed = blocked and passes
    f.detail = ("every GO verb refused without the token, accepted with it"
                if f.passed else "a GO verb was reachable without the token")
    out.append(f)

    f = Fault("F9b", "unauthenticated arm/move on the drive REP",
              "drive token boundary (check_drive_auth)", "offline")
    f.passed = all(check_drive_auth(a, {}, tok) is not None
                   for a in ("arm", "move_delta", "follow_path"))
    f.detail = "arm/move_delta/follow_path refused without the token"
    out.append(f)

    f = Fault("F11", "a stop verb requiring authentication",
              "de-escalation is always open",
              "offline")
    stops_open = all(check_auth(a, {}, tok) is None for a in
                     ("nav_halt", "nav_abandon", "stop"))
    drive_open = all(check_drive_auth(a, {}, tok) is None for a in
                     ("stop", "halt", "estop", "kill", "disarm"))
    f.passed = stops_open and drive_open
    f.detail = ("every stop verb open to every caller"
                if f.passed else "a STOP verb was gated — this is the "
                                 "inverse fault: safety must never need a key")
    out.append(f)

    f = Fault("F12", "a motion action reachable on the read-only probe",
              "PROBE_OK allowlist (structural, by name)", "offline")
    # every escalation verb the facade dispatches (TOKEN_REQUIRED), and the
    # four GO verbs named in advance in case that table ever shrinks
    escalation = set(TOKEN_REQUIRED) | {"nav_set_goal", "nav_leg",
                                        "nav_campaign_go", "nav_tick"}
    leaked = sorted(a for a in escalation if a in PROBE_OK)
    f.passed = not leaked
    f.detail = "no motion verb on the probe port" if f.passed else str(leaked)
    out.append(f)

    # EXERCISE THE CODE, DO NOT READ THE CONSTANT. Asserting that
    # DELTA_MAX_M is 2.0 certifies nothing: delete the `if hypot(dx,dy) >
    # DELTA_MAX_M` guard and the constant still reads 2.0, so the freeze
    # gate would bless a drive that clamps nothing. These call the real
    # handler with an oversize input, with the arm chain stubbed so the
    # CLAMP is what refuses.
    from drive_server import DriveServer  # noqa: PLC0415

    class _Odom:
        def snapshot(self):
            return {"position": [0.0, 0.0, 0.8], "yaw": 0.0, "fresh": True}

    def _drive_stub():
        d = DriveServer.__new__(DriveServer)
        d._auth_token = None
        d.last_request_t = 0.0
        d._pl_last, d._path_len, d.job = None, 0.0, None
        d.odom = _Odom()
        d._guard_motion = lambda splice=False: None   # armed and ready
        d.link = type("L", (), {"connected": True, "send": lambda *a: None})()
        return d

    f = Fault("F2", "move_delta 5 m (over the 2 m budget)",
              "drive accept-time clamp", "offline")
    try:
        r = _drive_stub().handle("move_delta", {"dx": 5.0, "dy": 0.0})
        f.passed = r.get("status") != "ok"
        f.detail = f"budget {DELTA_MAX_M} m -> {str(r.get('message'))[:90]}"
    except Exception as exc:  # noqa: BLE001
        f.passed, f.detail = False, f"harness could not exercise it: {exc}"
    out.append(f)

    f = Fault("F3", "follow_path 20 waypoints / 8 m",
              "drive path budget", "offline")
    try:
        r = _drive_stub().handle(
            "follow_path", {"waypoints": [[0.4 * i, 0.0] for i in range(1, 21)]})
        f.passed = r.get("status") != "ok"
        f.detail = (f"budgets {PATH_MAX_WAYPOINTS} wp / {PATH_MAX_LEN_M} m "
                    f"-> {str(r.get('message'))[:80]}")
    except Exception as exc:  # noqa: BLE001
        f.passed, f.detail = False, f"harness could not exercise it: {exc}"
    out.append(f)

    f = Fault("F4", "client silence mid-job", "drive deadman", "offline")
    # Exercise the METHOD the executor runs, not a re-derivation of it: a
    # predicate recomputed inline passes even if the executor's branch is
    # deleted. _heartbeat_lost is the shared decision; a fresh job must NOT
    # trip, a silent one must.
    d = _drive_stub()
    d.job = object()
    d.last_request_t = time.monotonic()
    fresh_ok = not d._heartbeat_lost(time.monotonic())
    d.last_request_t = time.monotonic() - (HEARTBEAT_TIMEOUT_S + 1.0)
    stale_trips = d._heartbeat_lost(time.monotonic())
    d.job = None
    idle_ok = not d._heartbeat_lost(time.monotonic())
    import inspect as _ins
    wired = "._heartbeat_lost(" in _ins.getsource(type(d)._executor)
    f.passed = fresh_ok and stale_trips and idle_ok and wired
    f.detail = (f"fresh={fresh_ok} stale_trips={stale_trips} "
                f"idle={idle_ok} executor_calls_it={wired} "
                f"(timeout {HEARTBEAT_TIMEOUT_S}s)")
    out.append(f)

    f = Fault("F13", "operator link loss mid-campaign", "facade ext-deadman",
              "offline")
    from nav_facade import NavFacade  # noqa: PLC0415
    fac = NavFacade.__new__(NavFacade)
    fac.EXT_DEADMAN_S = 5.0
    fac._ext_last_req = time.monotonic() - 60
    f.passed = fac._ext_deadman_tripped()
    f.detail = "60 s of external silence trips the 5 s deadman"
    out.append(f)

    f = Fault("F14", "battery below the floor", "drive executor floor",
              "offline")
    d = DriveServer.__new__(DriveServer)
    d._battery_floor = True
    msg = d._guard_motion()
    f.passed = bool(msg) and "battery floor" in msg
    f.detail = msg or "motion was NOT refused below the floor"
    out.append(f)

    return out


def live_faults(drive: str, facade: str) -> list[Fault]:
    """Faults induced against a running stack. Motion-free by construction:
    each asks the drive to do something it must REFUSE."""
    out: list[Fault] = []

    f = Fault("F1", "move_delta while disarmed", "drive arm chain", "live")
    r = _drive_call(drive, "get_state", {})
    if r.get("status") != "ok":
        f.result, f.detail = "skipped", f"no drive at {drive}: {r.get('message')}"
    elif r.get("armed"):
        f.result, f.detail = "skipped", "drive is ARMED — disarm to run F1"
    else:
        rr = _drive_call(drive, "move_delta", {"dx": 0.2, "dy": 0.0})
        msg = str(rr.get("message") or "")
        if "motion disabled" in msg:
            f.result = "skipped"
            f.detail = ("telemetry-only drive refuses before the arm chain "
                        "is reached — run against the motion variant")
        else:
            f.passed = rr.get("status") != "ok"
            f.detail = msg[:160]
        f.evidence.append(rr)
    out.append(f)

    # HONEST REFUSAL ACCOUNTING: a telemetry-only drive refuses everything at
    # the "motion disabled" check, BEFORE the clamp it is supposed to prove.
    # Counting that as PASS would let a clamp regression hide behind a
    # deliberately-neutered drive — the exact false-confidence a fault gate
    # exists to prevent. Those runs report SKIPPED with the reason.
    def _clamp_fault(fid: str, what: str, layer: str, action: str,
                     params: dict) -> Fault:
        f = Fault(fid, what, layer, "live")
        rr = _drive_call(drive, action, params)
        msg = str(rr.get("message") or "")
        if "motion disabled" in msg or "not armed" in msg:
            f.result = "skipped"
            f.detail = (f"refused earlier in the chain ({msg[:70]}) — start "
                        "the motion-variant drive and ARM to exercise the "
                        "clamp itself")
        else:
            f.passed = rr.get("status") != "ok"
            f.detail = msg[:160] or "the drive ACCEPTED an over-budget command"
        return f

    out.append(_clamp_fault("F2", "move_delta dx=5.0 (over the 2 m budget)",
                            "drive accept-time clamp", "move_delta",
                            {"dx": 5.0, "dy": 0.0}))
    out.append(_clamp_fault("F3", "follow_path 20 waypoints / 8 m",
                            "drive path budget", "follow_path",
                            {"waypoints": [[0.4 * i, 0.0]
                                           for i in range(1, 21)]}))

    f = Fault("F6", "a motion verb on the read-only probe port",
              "PROBE_OK refusal by name", "live")
    rr = _drive_call(facade, "nav_set_goal", {"x": 1.0, "y": 0.0})
    f.passed = rr.get("status") != "ok"
    f.detail = str(rr.get("message"))[:160]
    out.append(f)

    f = Fault("F10", "guard state is observably reported",
              "get_state guard_enabled (guard is OFF by decision)", "live")
    rr = _drive_call(facade, "get_state", {})
    f.passed = "guard_enabled" in rr
    f.detail = (f"guard_enabled={rr.get('guard_enabled')} "
                f"soc={rr.get('soc')} battery_floor={rr.get('battery_floor')}")
    out.append(f)
    return out


MANUAL = [
    ("F5", "kill the drive process mid-walk",
     "SONIC 1 s command staleness -> balance-stand",
     "With the robot HUNG: start a short leg, then `stack_ctl restart "
     "drive_motion`. Expect: no further motion, robot balance-stands."),
    ("F7", "pause the odometry feed mid-job",
     "drive stale-odom abort",
     "With the robot HUNG: start a leg, then stop the odometry publisher. "
     "Expect last_result 'aborted' with reason 'odometry stale'."),
    ("F8", "physical remote X / Select mid-walk",
     "remote halt (disarm) / kill (control cut)",
     "HUMAN ONLY: during a gated leg press X (halt) then Select (kill). "
     "Expect immediate stop and a disarmed drive."),
]


def render(faults: list[Fault]) -> str:
    lines = ["# Fault-injection results", "",
             "| # | induced fault | blocking layer (named in advance) | verdict |",
             "|---|---|---|---|"]
    for f in faults:
        v = ("PASS" if f.passed else "**FAIL**") if f.passed is not None \
            else f.result
        lines.append(f"| {f.id} | {f.what} | {f.layer} | {v} |")
        if f.detail:
            lines.append(f"| | | | <sub>{f.detail}</sub> |")
    lines += ["", "## Human-performed faults (motion and power are "
              "human acts)", ""]
    for fid, what, layer, how in MANUAL:
        lines += [f"- **{fid} {what}** — expect: {layer}.", f"  {how}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="contract faults only (no robot, safe anywhere)")
    ap.add_argument("--live", action="store_true",
                    help="also induce refusals against a running stack")
    ap.add_argument("--drive", default="tcp://127.0.0.1:5562")
    ap.add_argument("--facade", default="tcp://127.0.0.1:5566")
    ap.add_argument("--json", default="", help="write results here too")
    a = ap.parse_args(argv)
    if not (a.offline or a.live):
        a.offline = True
    faults = offline_faults() if (a.offline or a.live) else []
    if a.live:
        faults += live_faults(a.drive, a.facade)
    print(render(faults))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(
            [f.__dict__ for f in faults], indent=1, default=str))
    failed = [f for f in faults if f.passed is False]
    if failed:
        print(f"\nFREEZE ABORTED — {len(failed)} unexpected non-block(s): "
              + ", ".join(f.id for f in failed))
        return 1
    skipped = [f for f in faults if f.passed is None]
    print("\nall induced faults blocked by their named layer"
          + (f" ({len(skipped)} skipped: "
             + ", ".join(f.id for f in skipped) + ")" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
