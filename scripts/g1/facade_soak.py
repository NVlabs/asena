# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Soak test for the nav facade — the gate for the ZMQ thread crash.

Run it after ANY change to nav_facade.py threading, socket handling, or the
live-plan / guard loops:

    just groot-soak            # 25 s, 4 threads
    just groot-soak 60 6       # longer / heavier

It fails on a facade that shares a socket between threads. Keep it passing.

THE FAILURE it reproduces.

The facade's live-plan thread writes _plan_pub and reads the drive REQ socket at
10 Hz. If every probe also made the MAIN thread touch the same two sockets,
hammering probes would collide and fire the ZMQ assertion, after which the
poller is dead and every port stops replying.

PASS = facade still answering after the hammer.
FAIL = any port stops answering.

The facade's host is ASENA_THOR_IP (default 192.168.123.166, the Thor on the
robot LAN), or --host.
"""
import os
import sys
import threading
import time

import zmq

HOST = os.environ.get("ASENA_THOR_IP", "192.168.123.166")
PROBE, NAV, PLAN = 5566, 5568, 5565


def alive(port: int, timeout_ms: int = 2000) -> tuple[bool, float]:
    """One REQ round-trip on its own socket. Returns (ok, ms)."""
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, 500)
    s.setsockopt(zmq.LINGER, 0)
    t0 = time.time()
    try:
        s.connect(f"tcp://{HOST}:{port}")
        s.send_json({"action": "nav_state", "params": {}})
        s.recv_json()
        return True, (time.time() - t0) * 1000
    except Exception:
        return False, (time.time() - t0) * 1000
    finally:
        s.close(linger=0)


def plan_pub_alive(timeout_ms: int = 3000) -> bool:
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.SUB)
    s.setsockopt(zmq.SUBSCRIBE, b"")
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(f"tcp://{HOST}:{PLAN}")
        s.recv_multipart()
        return True
    except Exception:
        return False
    finally:
        s.close(linger=0)


def hammer(n_threads: int, seconds: float) -> dict:
    """Concurrent probes — each opens its own socket, like the viewer does.
    Half the workers plan (nav_plan_goal: the terrain-map lock and the plan
    PUB), half read (pixel_proposal: the card record)."""
    stop = time.time() + seconds
    stats = {"ok": 0, "fail": 0, "max_ms": 0.0}
    lock = threading.Lock()

    def worker(kind: str) -> None:
        ctx = zmq.Context.instance()
        while time.time() < stop:
            s = ctx.socket(zmq.REQ)
            s.setsockopt(zmq.RCVTIMEO, 2500)
            s.setsockopt(zmq.SNDTIMEO, 500)
            s.setsockopt(zmq.LINGER, 0)
            t0 = time.time()
            try:
                s.connect(f"tcp://{HOST}:{PROBE}")
                if kind == "read":
                    s.send_json({"action": "pixel_proposal", "params": {}})
                else:
                    s.send_json({"action": "nav_plan_goal",
                                 "params": {"x": 2.5, "y": 0.0}})
                s.recv_json()
                ms = (time.time() - t0) * 1000
                with lock:
                    stats["ok"] += 1
                    stats["max_ms"] = max(stats["max_ms"], ms)
            except Exception:
                with lock:
                    stats["fail"] += 1
            finally:
                s.close(linger=0)
            time.sleep(0.05)

    ts = []
    for i in range(n_threads):
        ts.append(threading.Thread(target=worker,
                                   args=("read" if i % 2 else "goal",),
                                   daemon=True))
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return stats


def main() -> int:
    global HOST
    argv = list(sys.argv[1:])
    if "--host" in argv:
        i = argv.index("--host")
        HOST = argv[i + 1]
        del argv[i:i + 2]
    secs = float(argv[0]) if len(argv) > 0 else 25.0
    nthreads = int(argv[1]) if len(argv) > 1 else 4

    print("--- baseline ---")
    for port, name in ((PROBE, "probe"), (NAV, "nav")):
        ok, ms = alive(port)
        print(f"  {name:6s} {'OK' if ok else 'DEAD'}  {ms:.0f}ms")
        if not ok:
            print("  facade already down — restart it before running this")
            return 2
    print(f"  plan_pub {'OK' if plan_pub_alive() else 'DEAD'}")

    print(f"\n--- hammering {nthreads} threads x {secs:.0f}s ---")
    st = hammer(nthreads, secs)
    print(f"  probes ok={st['ok']} fail={st['fail']} max={st['max_ms']:.0f}ms")

    print("\n--- after ---")
    bad = []
    for port, name in ((PROBE, "probe"), (NAV, "nav")):
        ok, ms = alive(port, timeout_ms=3000)
        print(f"  {name:6s} {'OK' if ok else 'DEAD'}  {ms:.0f}ms")
        if not ok:
            bad.append(name)
    pp = plan_pub_alive()
    print(f"  plan_pub {'OK' if pp else 'DEAD'}")
    if not pp:
        bad.append("plan_pub")

    if bad:
        print(f"\nFAIL — dead after hammer: {', '.join(bad)}")
        return 1
    if st["fail"]:
        print(f"\nFAIL — {st['fail']} probe calls errored during hammer")
        return 1
    print("\nPASS — facade survived")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
