#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exit 0 iff a topic is flowing on a ZMQ PUB wire. Bring-up verification:
'started' and 'streaming' are different claims, and only this one counts."""

from __future__ import annotations

import argparse
import os
import time

import zmq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("ASENA_THOR_IP", "192.168.123.166"),
                    help="the Thor's address (default: ASENA_THOR_IP, else 192.168.123.166)")
    ap.add_argument("--port", type=int, default=5561)
    ap.add_argument("--topic", default="lidar")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--min-frames", type=int, default=3)
    a = ap.parse_args()

    s = zmq.Context.instance().socket(zmq.SUB)
    s.setsockopt(zmq.SUBSCRIBE, a.topic.encode())
    s.setsockopt(zmq.RCVTIMEO, 1000)
    s.connect(f"tcp://{a.host}:{a.port}")
    n, t0 = 0, time.time()
    while time.time() - t0 < a.seconds:
        try:
            s.recv_multipart()
            n += 1
            if n >= a.min_frames:
                print(f"[wire] {a.topic}: flowing ({n} frames)")
                return 0
        except zmq.Again:
            pass
    print(f"[wire] {a.topic}: SILENT ({n} frames in {a.seconds:.0f}s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
