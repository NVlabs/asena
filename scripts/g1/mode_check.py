#!/usr/bin/env python3
"""mode_check — derive the robot's deployment MODE from live state.

The one derivation ("derived, never assumed") that `just groot-mode`,
`groot-drift`'s mode row, the recorder's /session/mode lane and the deck's MODE
pill all call. Nothing here ASSERTS a mode; it reads three Thor-local facts and
names what they add up to:

    supervisor :5564 status  -> is the device unit running
    device     :5580 /tools  -> which toolset is served
    facade     :5566 probe   -> is a proposal pending / approved

Modes:
    platform      no operator unit running (what `groot-up none` ends in)
    coding_agent  the device unit runs and serves the raw toolset
    down          the supervisor is unreachable — "nothing to assert", never red
    MIXED         anything else: a device unit serving another toolset, or a
                  device server answering with no device unit running (a launch
                  outside the supervisor) — red on the deck

Every hop has a 3 s timeout (never stack_ctl's 25 s — measured, that default
is the hop that makes a check look stuck). Runs on the Mac (ssh-less: talks
to the Thor's ports directly) or on the Thor with --host 127.0.0.1.
Importable: derive(facts) is pure.

    uv run python scripts/g1/mode_check.py                 # print the JSON
    uv run python scripts/g1/mode_check.py --expect coding_agent   # exit 3 on mismatch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

DEVICE_ARMS = {"device": "raw"}
HOP_TIMEOUT_S = 3.0


def _retry(fn, n: int = 2):
    """One short retry: the supervisor's REP loop is single-threaded and the
    facade's probe is served by its main poller — a busy tick is not 'down'."""
    out = None
    for _ in range(n):
        out = fn()
        if out is not None:
            return out
    return out


def read_supervisor(host: str) -> dict | None:
    return _retry(lambda: _read_supervisor_once(host))


def _read_supervisor_once(host: str) -> dict | None:
    """status reply or None when unreachable."""
    import zmq
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, int(HOP_TIMEOUT_S * 1000))
    s.setsockopt(zmq.SNDTIMEO, 1000)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(f"tcp://{host}:5564")
        s.send_json({"action": "status"})
        r = s.recv_json()
        return r if isinstance(r, dict) else None
    except Exception:                          # noqa: BLE001
        return None
    finally:
        s.close(linger=0)


def read_device(host: str) -> dict | None:
    """GET /tools or None when the device is not answering."""
    try:
        with urllib.request.urlopen(f"http://{host}:5580/tools",
                                    timeout=HOP_TIMEOUT_S) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def read_proposal(host: str) -> dict | None:
    return _retry(lambda: _read_proposal_once(host))


def _read_proposal_once(host: str) -> dict | None:
    """The facade's current proposal record ({} when none) or None."""
    import zmq
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, int(HOP_TIMEOUT_S * 1000))
    s.setsockopt(zmq.SNDTIMEO, 1000)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(f"tcp://{host}:5566")
        s.send_json({"action": "pixel_proposal", "params": {}})
        r = s.recv_json()
        return (r.get("proposal") or {}) if isinstance(r, dict) else None
    except Exception:                          # noqa: BLE001
        return None
    finally:
        s.close(linger=0)


def derive(sup: dict | None, dev: dict | None, prop: dict | None) -> dict:
    """Pure: three facts in, one mode out. Never raises."""
    out = {"mode": "down", "arm": None, "units": [], "device_toolset": None,
           "pending_proposal": None, "why": ""}
    # device and facade facts are reported even when the supervisor is down:
    # a deck pill or a drift row still wants to say "device serves raw,
    # proposal pending" next to DOWN
    if dev is not None:
        out["device_toolset"] = dev.get("toolset")
    if prop is not None:
        out["pending_proposal"] = (str(prop.get("state")) if prop else None)
    if sup is None:
        out["why"] = "supervisor unreachable"
        return out
    units = sup.get("units") or {}
    running = sorted(n for n, u in units.items()
                     if isinstance(u, dict) and u.get("running"))
    out["units"] = running
    arms = [n for n in running if n in DEVICE_ARMS]

    if len(arms) > 1:
        out["mode"] = "MIXED"
        out["why"] = f"two device arms running: {arms}"
    elif len(arms) == 1:
        arm = DEVICE_ARMS[arms[0]]
        served = out["device_toolset"]
        if served is not None and served != arm and not str(served).startswith(arm + "+"):
            out["mode"] = "MIXED"
            out["why"] = f"unit {arms[0]} runs but the device serves toolset {served!r}"
        else:
            out["mode"] = "coding_agent"
            out["arm"] = arm
    else:
        # a device answering with NO device unit running = a server the
        # supervisor does not own (launched by hand)
        if out["device_toolset"] is not None:
            out["mode"] = "MIXED"
            out["why"] = (f"a device server serves {out['device_toolset']!r} "
                          "but no device unit is running (external launch)")
        else:
            out["mode"] = "platform"
    return out


def check(host: str) -> dict:
    return derive(read_supervisor(host), read_device(host), read_proposal(host))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--expect", default=None,
                    help="platform | coding_agent | MIXED | down; exit 3 on mismatch")
    a = ap.parse_args()
    out = check(a.host)
    print(json.dumps(out, indent=1))
    if a.expect:
        got = out["mode"]
        if got != a.expect:
            print(f"\nmode mismatch: expected {a.expect}, robot is {got}"
                  + (f" — {out['why']}" if out["why"] else ""), file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
