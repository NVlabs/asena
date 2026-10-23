#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The deck's ARM / START / STOP buttons from a terminal — for the PERSON at the robot.

The deck's buttons are plain requests to the drive server (:5562) carrying the human-held
gate token (`~/.asena/gate_token` on the Thor). This is the same request, typed. It exists so the
deck is not the only way to arm and start when a browser is not at hand; it does not change who is
allowed to: the drive still refuses `arm` and `start` without the token, and the automation lanes
never hold it.

    # on the Thor (or over ssh from the Mac):
    PY=$ASENA_PY      # the runtime venv's python ($ASENA_HOME/.venv/bin/python)
    $PY scripts/g1/drive_ctl.py status         # armed? SONIC alive / started? odometry fresh?
    $PY scripts/g1/drive_ctl.py arm            # motion PERMITTED (drive runs --allow-motion)
    $PY scripts/g1/drive_ctl.py start          # command{start} to SONIC — the robot stands up
    $PY scripts/g1/drive_ctl.py stop           # cancel the job, keep standing (always allowed)
    $PY scripts/g1/drive_ctl.py halt           # disarm + balance-stand (always allowed)
    $PY scripts/g1/drive_ctl.py disarm

SONIC itself is NOT loaded from here on this rig: the drive runs with --keep-external-sonic and
the deploy binary is launched by hand in a tmux pane you keep focused (`just groot-sonic-cmd`
prints the command) — its `O` key is the e-stop, and the wireless remote's X / Select is the
other one (remote.py). Do ARM and START only with one of those under your hand, the robot
supported or clear, and nobody in front of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import zmq

VERBS = {
    "status": ("get_state", False),
    "arm": ("arm", True),
    "disarm": ("disarm", False),
    "start": ("sonic_start", True),
    "stop": ("stop", False),
    "halt": ("halt", False),
    "sonic": ("sonic_status", False),
}


def call(ep: str, action: str, params: dict | None = None, timeout_ms: int = 4000) -> dict:
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, 2000)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(ep)
        s.send_json({"action": action, "params": params or {}})
        r = s.recv_json()
        return r if isinstance(r, dict) else {"status": "error", "message": str(r)}
    except zmq.Again:
        return {"status": "error", "message": f"drive server not answering at {ep}"}
    finally:
        s.close(linger=0)


def read_token(path: str) -> str | None:
    try:
        return Path(path).expanduser().read_text().strip() or None
    except OSError:
        return None


def summarize_state(st: dict) -> str:
    odom = st.get("odom") or {}
    lines = [
        f"armed           {st.get('armed')}    motion_allowed {st.get('motion_allowed')}",
        f"sonic           connected={st.get('sonic_connected')} started={st.get('sonic_started')} "
        f"loaded={st.get('sonic_loaded')} init_done={st.get('sonic_init_done')} "
        f"external={st.get('sonic_external')}",
        f"odometry        fresh={odom.get('fresh')} pos={odom.get('position')}",
        f"job             active={st.get('job_active')} {((st.get('job') or {}).get('tag') or '')}",
        f"battery floor   {st.get('battery_floor')}    remote seen {st.get('remote_seen')}",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("verb", choices=sorted(VERBS))
    ap.add_argument("--drive", default="tcp://127.0.0.1:5562")
    ap.add_argument("--token-file", default="~/.asena/gate_token")
    ap.add_argument("--force", action="store_true", help="start: skip the Init-Done check")
    a = ap.parse_args(argv)
    action, needs_token = VERBS[a.verb]
    params: dict = {}
    if needs_token:
        tok = read_token(a.token_file)
        if not tok:
            print(
                f"no gate token at {a.token_file} — {a.verb} is a person's act; run this where "
                "the token lives (the Thor), or point --token-file at it",
                file=sys.stderr,
            )
            return 2
        params["token"] = tok
    if a.verb == "start" and a.force:
        params["force"] = True
    if a.verb == "halt":
        params["why"] = "drive_ctl halt"
    r = call(a.drive, action, params)
    if a.verb == "status" and r.get("status") == "ok":
        print(summarize_state(r))
    else:
        print(json.dumps({k: v for k, v in r.items() if k != "log_tail"}, indent=1))
        if r.get("log_tail"):
            print("\n".join(str(x) for x in list(r["log_tail"])[-6:]))
    return 0 if r.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
