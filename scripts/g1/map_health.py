#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""map_health — is the SLAM global map calling the robot's OWN floor an
obstacle? One live number for the operator.

Subscribes to the SLAM bridge's `slam_map` + `slam_pose` (ZMQ PUB :5561) and,
every map (~2 s), prints the share of cells the robot has stood on this
session that the map now marks obstacle / wall, plus the state of the cell
the robot started on. On a polluted recording this reads 49 % / 25 % and the
return home is refused; a healthy map reads ~0 %. Anything climbing during a
session means people are standing on the robot's path long enough to be
remembered — move them, or the robot will route around ghosts.

    uv run python scripts/g1/map_health.py --host 192.168.123.166   # wire
    just groot-map-health
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from asena.nav.map.walls import blocking, obstacle  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--port", type=int, default=5561)
    ap.add_argument(
        "--radius",
        type=float,
        default=0.25,
        help="a cell within this of a past pose is 'the robot stood here'",
    )
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.RCVTIMEO = 15000
    sub.connect(f"tcp://{a.host}:{a.port}")
    for t in (b"slam_map", b"slam_pose"):
        sub.setsockopt(zmq.SUBSCRIBE, t)
    track: list[tuple[float, float]] = []
    start: tuple[float, float] | None = None
    print(f"[health] listening to tcp://{a.host}:{a.port} — Ctrl-C to stop")
    while True:
        try:
            parts = sub.recv_multipart()
        except zmq.Again:
            print("[health] no slam_map/slam_pose for 15 s — is the SLAM lane up?")
            continue
        topic = parts[0]
        if topic == b"slam_pose":
            p = json.loads(parts[1])["position"]
            xy = (float(p[0]), float(p[1]))
            if start is None:
                start = xy
            if not track or math.hypot(xy[0] - track[-1][0], xy[1] - track[-1][1]) >= 0.1:
                track.append(xy)
            continue
        if topic != b"slam_map":
            continue
        meta = json.loads(parts[1])
        n, res, half = int(meta["n"]), float(meta["res"]), float(meta["half"])
        raw = np.frombuffer(parts[2], np.uint8)
        if raw.size < 4 * n * n or not track:
            continue
        hits, seen, h, b = (raw[k * n * n : (k + 1) * n * n].reshape(n, n) for k in range(4))
        blk = blocking(h, b)
        obs = obstacle(hits, h, b)
        tr = np.array(track)
        i = ((tr[:, 0] + half) / res).astype(int)
        j = ((tr[:, 1] + half) / res).astype(int)
        r = max(1, int(round(a.radius / res)))
        on = np.zeros((n, n), bool)
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if di * di + dj * dj <= r * r:
                    ii, jj = i + di, j + dj
                    ok = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
                    on[ii[ok], jj[ok]] = True
        si, sj = int((start[0] + half) / res), int((start[1] + half) / res)
        s_state = "WALL" if blk[si, sj] else "obstacle" if obs[si, sj] else "free"
        cells = int(on.sum())
        o_pct = 100.0 * float(obs[on].mean()) if cells else 0.0
        w_pct = 100.0 * float(blk[on].mean()) if cells else 0.0
        flag = "  <-- ghosts on the robot's path" if o_pct > 5 else ""
        print(
            f"[health] {time.strftime('%H:%M:%S')} track {len(track) * 0.1:5.1f} m · own floor "
            f"obstacle {o_pct:4.1f} % · wall {w_pct:4.1f} % · start cell {s_state} · "
            f"obstacle {float(obs.sum()) * res * res:5.1f} m² of "
            f"{float((seen > 0).sum()) * res * res:5.1f} m² seen"
            f"{flag}"
        )
        if a.once:
            return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
