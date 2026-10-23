#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Talk to a gripper service by hand, on the Thor. The token-gated verbs read the gate
token from ~/.asena/gate_token; the stop tiers and reads need none.

    gripper_ctl.py right state
    gripper_ctl.py right home                       # opens to the open stop (motion)
    gripper_ctl.py right calibrate --yes [--w-stroke-mm 92.1]   # end to end: jaws clear!
    gripper_ctl.py right close [--hold-nm 0.4] [--expect-mm 40]
    gripper_ctl.py right open [--width-mm 60]
    gripper_ctl.py right release | halt | stop | kill | reset
    gripper_ctl.py right watch                      # the telemetry lane, one line per snapshot
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link import PORTS, GripperLink  # noqa: E402

GATED = {"home", "calibrate", "open", "close", "reset"}


def line(s: dict) -> str:
    w = s.get("width_mm")
    f = s.get("force_est_n")
    return (f"{s.get('side')} {s.get('state'):<11} "
            f"{'homed' if s.get('homed') else 'NOT homed':<9} "
            f"width {'?' if w is None else f'{w:5.1f} mm'}  tau {s.get('tau_cmd')}  "
            f"{'' if f is None else f'~{f} N  '}T {s.get('t_mos')}/{s.get('t_rotor')} C  "
            f"{s.get('reason', '')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", choices=sorted(PORTS))
    ap.add_argument("verb", choices=sorted(GATED | {"state", "release", "halt", "stop", "kill",
                                                     "watch"}))
    ap.add_argument("--hold-nm", type=float)
    ap.add_argument("--expect-mm", type=float)
    ap.add_argument("--width-mm", type=float)
    ap.add_argument("--w-stroke-mm", type=float)
    ap.add_argument("--yes", action="store_true", help="calibrate: the jaws are clear")
    ap.add_argument("--token-file", default="~/.asena/gate_token")
    a = ap.parse_args(argv)
    token = None
    if a.verb in GATED:
        try:
            token = Path(a.token_file).expanduser().read_text().strip()
        except OSError as e:
            print(f"cannot read the gate token {a.token_file}: {e}")
            return 2
    link = GripperLink(a.side, token=token)
    if a.verb == "watch":
        link.start()
        try:
            while True:
                time.sleep(0.5)
                print(line(link.state()), flush=True)
                for ev in link.events():
                    print(f"  event {json.dumps(ev)}", flush=True)
        except KeyboardInterrupt:
            return 0
    if a.verb == "state":
        r = link.call("get_state")
        print(line(r["snapshot"]) if r.get("status") == "ok" else r)
        return 0 if r.get("status") == "ok" else 1
    params = {k: v for k, v in (("hold_nm", a.hold_nm), ("expect_width_mm", a.expect_mm),
                                ("width_mm", a.width_mm), ("w_stroke_mm", a.w_stroke_mm))
              if v is not None}
    if a.verb == "calibrate":
        params["confirm_clear"] = a.yes
    r = link.call(a.verb, params, token=a.verb in GATED)
    print(json.dumps(r))
    return 0 if r.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
