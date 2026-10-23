#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live SLAM-vs-leg-odom watch — the bag-free acceptance test of the SLAM lane.

Tape the start. Walk a closed loop. Come back to the tape, stand still,
read the table: each estimator's distance-from-start IS its drift over the
loop (the loop supplies the ground truth). SLAM should sit near zero while
leg odom shows its accumulated error — if not, the SLAM lane fails the test.

    uv run python scripts/g1/slam_pose_watch.py [--host 192.168.123.166]

Ctrl-C prints the final verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import zmq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    a = ap.parse_args()

    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"slam_pose")
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    sub.connect(f"tcp://{a.host}:5561")

    drive = ctx.socket(zmq.REQ)
    drive.setsockopt(zmq.RCVTIMEO, 500)
    drive.setsockopt(zmq.LINGER, 0)
    drive.connect(f"tcp://{a.host}:5562")

    slam0 = odom0 = None
    slam = odom = None
    t_last = 0.0
    print("waiting for slam_pose on :5561 (is the slam lane up? just groot-up, "
          "or: uv run python scripts/g1/stack_ctl.py start slamlane) "
          "— Ctrl-C for the verdict\n")
    try:
        while True:
            try:
                parts = sub.recv_multipart()
                m = json.loads(parts[1])
                slam = m["position"][:2]
                if slam0 is None:
                    slam0 = list(slam)
                    print(f"SLAM anchored at ({slam0[0]:.2f}, {slam0[1]:.2f})")
            except zmq.Again:
                pass
            now = time.time()
            if now - t_last >= 1.0:
                t_last = now
                try:
                    drive.send_json({"action": "get_state"})
                    st = drive.recv_json()
                    pos = ((st.get("odom") or {}).get("position")
                           or [None, None])[:2]
                    if pos[0] is not None:
                        odom = pos
                        if odom0 is None:
                            odom0 = list(odom)
                except zmq.Again:
                    drive.close(linger=0)
                    drive = ctx.socket(zmq.REQ)
                    drive.setsockopt(zmq.RCVTIMEO, 500)
                    drive.setsockopt(zmq.LINGER, 0)
                    drive.connect(f"tcp://{a.host}:5562")
                def d(p, p0):
                    if p is None or p0 is None:
                        return float("nan")
                    return math.hypot(p[0] - p0[0], p[1] - p0[1])
                print(f"\rfrom start:  SLAM {d(slam, slam0):6.2f} m   "
                      f"leg-odom {d(odom, odom0):6.2f} m   "
                      f"(walk a loop; both should return to ~0)",
                      end="", flush=True)
    except KeyboardInterrupt:
        print("\n\n=== LOOP VERDICT (distance from start at the tape) ===")
        if slam is not None and slam0 is not None:
            print(f"  SLAM loop-closure gap:     "
                  f"{math.hypot(slam[0]-slam0[0], slam[1]-slam0[1]):.3f} m")
        else:
            print("  SLAM: no poses received")
        if odom is not None and odom0 is not None:
            print(f"  leg-odom loop-closure gap: "
                  f"{math.hypot(odom[0]-odom0[0], odom[1]-odom0[1]):.3f} m")
        print("  (stand ON the tape when reading; smaller = better)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
