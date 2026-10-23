#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""twin_isolation_probe.py — prove the twin's DDS never mixes with the robot's.

Runs ON the Thor, once per interface (one DDS factory per process). Subscribes for a few
seconds to three topics and counts messages:

    rt/odostate       published ONLY by the sim bridge (loopback)    -> must be 0 on the wire
    rt/odommodestate  published ONLY by the robot's firmware (wire)  -> must be 0 on loopback
    rt/lowstate       published by both, each in its own world       -> present on both

Read-only: subscribers only, no publisher, no motion.

    python scripts/g1/twin_isolation_probe.py --iface lo   [--seconds 3]
    python scripts/g1/twin_isolation_probe.py --iface wire
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "backends", "g1_real", "sonic"
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--iface", default="lo", help="lo | wire (the 192.168.123.x NIC) | a NIC name")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, OdoState_

    iface = a.iface
    if iface == "wire":
        from sdk_path import resolve_iface

        iface = resolve_iface("")
    ChannelFactoryInitialize(0, iface)
    counts = {"rt/odostate": 0, "rt/odommodestate": 0, "rt/lowstate": 0}

    def make(topic, typ):
        def cb(_msg):
            counts[topic] += 1

        s = ChannelSubscriber(topic, typ)
        s.Init(cb, 10)
        return s

    subs = [
        make("rt/odostate", OdoState_),
        make("rt/odommodestate", SportModeState_),
        make("rt/lowstate", LowState_),
    ]
    time.sleep(a.seconds)
    for s in subs:
        try:
            s.Close()
        except Exception:  # noqa: BLE001
            pass
    verdict = {
        "iface": iface,
        "seconds": a.seconds,
        "counts": counts,
        "sim_only_topic_leaks": counts["rt/odostate"] > 0 and iface not in ("lo", "lo0"),
        "robot_only_topic_leaks": counts["rt/odommodestate"] > 0 and iface in ("lo", "lo0"),
    }
    verdict["isolated"] = not (verdict["sim_only_topic_leaks"] or verdict["robot_only_topic_leaks"])
    print(json.dumps(verdict))
    return 0 if verdict["isolated"] else 1


if __name__ == "__main__":
    sys.exit(main())
