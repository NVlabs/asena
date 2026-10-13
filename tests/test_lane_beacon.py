"""The device server asserts the coding-agent lane (its beacon); the facade records the
assertion, and an assertion that is not re-asserted expires. The arm and jaw cards are served
only while it is fresh. There is no automatic approval: every card waits for a person's GO."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))


def _facade():
    nav_facade = importlib.import_module("nav_facade")
    return nav_facade.NavFacade.__new__(nav_facade.NavFacade)


def test_the_lane_assertion_is_recorded_then_expires():
    f = _facade()
    assert f._lane() is None
    r = f.dispatch("set_lane", {"lane": "coding_agent"})
    assert r["status"] == "ok" and r["lane"] == "coding_agent" and r["ttl_s"] == f.LANE_TTL_S
    assert f._lane() == "coding_agent"
    # the assertion expires without the beacon
    f._lane_st["t"] -= f.LANE_TTL_S + 1
    assert f._lane() is None
    # clearing the lane explicitly also restores the default
    f.dispatch("set_lane", {"lane": "coding_agent"})
    f.dispatch("set_lane", {"lane": None})
    assert f._lane() is None


def test_auto_is_not_a_verb_any_more():
    f = _facade()
    f.dispatch("set_lane", {"lane": "coding_agent"})
    for on in (True, False):
        r = f.dispatch("set_auto", {"on": on})
        assert r["status"] == "error" and "unknown action" in r["message"], r
    assert not hasattr(f, "_auto"), "no automatic-approval state"


def test_rawnav_device_server_beacons_the_lane():
    from capra.device import server as srv

    calls = []

    class Probe:
        def call(self, action, params=None, **kw):
            calls.append((action, dict(params or {})))
            return {"status": "ok"}

    class Box:
        probe = Probe()

    th = srv.start_lane_beacon(Box(), "coding_agent", period_s=0.05)
    t0 = time.time()
    while len(calls) < 2 and time.time() - t0 < 2.0:
        time.sleep(0.02)
    assert th.daemon and calls[0] == ("set_lane", {"lane": "coding_agent"}) and len(calls) >= 2
