#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stack-supervisor client: start/stop/restart/status units from the Mac.

The launch truth lives in ONE place — the supervisor's units dict
(backends/g1_real/stack_supervisor.py). This is just the remote control;
`groot-up` drives bring-up through it so the just-recipe copies of unit
argv can rot without consequence (unit drift is a recurring failure
class).

    uv run python scripts/g1/stack_ctl.py status
    uv run python scripts/g1/stack_ctl.py start slamlane facade drive theta
"""

from __future__ import annotations

import argparse
import json
import os

import zmq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["status", "start", "stop", "restart",
                                       "tail", "ping"])
    ap.add_argument("units", nargs="*", help="unit names (for start/stop/...)")
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--force", action="store_true",
                    help="stop/restart may signal a process this supervisor "
                         "did not start (one process, never its group)")
    a = ap.parse_args()

    ctx = zmq.Context.instance()

    def call(action: str, unit: str | None = None) -> dict:
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, int(a.timeout * 1000))
        s.setsockopt(zmq.SNDTIMEO, 2000)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{a.host}:5564")
        try:
            msg = {"action": action}
            if unit:
                msg["unit"] = unit
            if a.force and action in ("stop", "restart"):
                msg["force"] = True
            s.send_json(msg)
            r = s.recv_json()
            return r if isinstance(r, dict) else {"reply": r}
        except zmq.Again:
            return {"status": "error", "message": "supervisor not answering "
                    "(:5564) — start it: just groot-svc-stack"}
        finally:
            s.close(linger=0)

    if a.action in ("status", "ping"):
        r = call(a.action)
        print(json.dumps(r, indent=1)[:2000])
        return 0 if r.get("status") != "error" else 1

    rc = 0
    for u in a.units:
        r = call(a.action, u)
        ok = r.get("status") != "error"
        extra = ""
        if ok and r.get("note"):
            extra = f" — {r['note']}"
        print(f"[{a.action}] {u}: {'ok' if ok else r.get('message', 'error')}{extra}")
        rc = rc or (0 if ok else 1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
