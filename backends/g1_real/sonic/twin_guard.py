# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""twin_guard.py — the one check that keeps the twin's commands off the real robot.

With both worlds live on the Thor, the twin drive publishes planner frames on its own port and
WHICHEVER SONIC deploy process subscribes to that port acts on them. Sim mode binds the loopback
interface, so a sim SONIC on the twin's port can only move the simulated robot. The hazard is a
human launching a REAL-interface SONIC pointed at the twin's port: the agent's rehearsals would
then walk the real robot. This module reads /proc for exactly that and both the sim loop (at
start) and the twin drive (at arm and before every motion) refuse when it is the case.

The deploy binary's argv: `<binary> <iface> <decoder> ... --zmq-port N ...` (upstream's launcher
passes the interface as the first positional argument; sim mode passes the loopback name).
"""

from __future__ import annotations

import glob
import os

LOOPBACK = ("lo", "lo0", "127.0.0.1")
MARK = "deploy_onnx_ref"
DEFAULT_ZMQ_PORT = 5556


def sonic_processes(proc_glob: str = "/proc/[0-9]*/cmdline") -> list[dict]:
    """Every SONIC deploy process: {pid, iface, zmq_port}."""
    out = []
    for path in glob.glob(proc_glob):
        try:
            raw = open(path, "rb").read()
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if not argv or MARK not in argv[0].rsplit("/", 1)[-1]:
            continue
        positional = [a for a in argv[1:] if not a.startswith("-")]
        port = DEFAULT_ZMQ_PORT
        for i, a in enumerate(argv):
            if a == "--zmq-port" and i + 1 < len(argv):
                try:
                    port = int(argv[i + 1])
                except ValueError:
                    port = -1
            elif a.startswith("--zmq-port="):
                try:
                    port = int(a.split("=", 1)[1])
                except ValueError:
                    port = -1
        out.append(
            {
                "pid": os.path.basename(os.path.dirname(path)),
                "iface": positional[0] if positional else "?",
                "zmq_port": port,
            }
        )
    return out


def wrong_world_sonic(port: int, proc_glob: str = "/proc/[0-9]*/cmdline") -> str | None:
    """A SONIC on a NON-loopback interface subscribed to the twin's planner port: "pid iface",
    else None. This is the real robot's controller wired to the twin — refuse everything."""
    for p in sonic_processes(proc_glob):
        if p["zmq_port"] == int(port) and p["iface"] not in LOOPBACK:
            return f"{p['pid']} {p['iface']}"
    return None


def real_sonic_running(proc_glob: str = "/proc/[0-9]*/cmdline") -> str | None:
    """Any SONIC on a non-loopback interface: "pid iface", else None (informational)."""
    for p in sonic_processes(proc_glob):
        if p["iface"] not in LOOPBACK:
            return f"{p['pid']} {p['iface']}"
    return None
