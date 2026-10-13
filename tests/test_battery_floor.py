"""The drive-side battery hard floor.

The old ≤20% behavior was an announce that fired only when someone happened
to poll get_state — no floor at all against a hung agent or a dead Wi-Fi
link. The floor now lives in the drive's own executor thread: these tests
pin that it sets at ≤20%, cancels the active job, refuses ALL motion first
(before armed/allow-motion are even consulted), clears only at ≥30%
(hysteresis: a pack swap, never sag-recovery), and is inert on the sim twin
(no bms in the odom snapshot).
"""
import os
import sys
import threading
import types

_SONIC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backends", "g1_real", "sonic"))
sys.path.insert(0, _SONIC)

import drive_server as ds  # noqa: E402


class _Odom:
    def __init__(self, soc):
        self.soc = soc

    def snapshot(self):
        base = {"position": [0, 0, 0.8], "yaw": 0.0, "fresh": True}
        if self.soc is not None:
            base["bms"] = {"soc": self.soc}
        return base


def _floor_server(soc, job=None):
    s = ds.DriveServer.__new__(ds.DriveServer)
    s._battery_floor = False
    s._floor_check_t = -10.0            # due immediately
    s._lock = threading.Lock()
    s.job = job
    s.last_result = None
    s.odom = _Odom(soc)
    s.announced = []
    s.announce = lambda key, text, min_gap_s=8.0: s.announced.append(
        (key, text))
    return s


def test_floor_sets_at_20_and_cancels_the_active_job():
    job = types.SimpleNamespace(tag="lap-leg")
    s = _floor_server(soc=19, job=job)
    out = s._check_battery_floor(t0=100.0, job=job)
    assert s._battery_floor is True
    assert out is None and s.job is None, "the floor must cancel the job"
    assert s.last_result == {"status": "stopped", "reason": "battery floor"}
    # the announcement states the FACTS a human needs (level, that motion
    # stopped, that a swap is wanted) — not one fixed phrase; the wording
    # was rephrased ("Human: take me to the gantry" was awkward)
    msg = s.announced[0][1].lower()
    assert s.announced and "19" in msg
    assert "stopped" in msg and "swap" in msg


def test_floor_refuses_motion_before_any_other_check():
    """First check in _guard_motion on purpose: token or not, armed or not,
    nothing walks below the floor."""
    s = _floor_server(soc=19)
    s._battery_floor = True
    # deliberately NOT setting armed/allow_motion/sonic_started: reaching
    # any of those checks would AttributeError — proving floor runs first
    msg = s._guard_motion()
    assert "battery floor" in msg and "swap the pack" in msg


def test_hysteresis_holds_between_20_and_30():
    s = _floor_server(soc=19)
    s._check_battery_floor(100.0, None)
    assert s._battery_floor
    s.odom = _Odom(soc=25)              # sagged pack recovering: still floored
    s._floor_check_t = -10.0
    s._check_battery_floor(200.0, None)
    assert s._battery_floor, "25% must not clear the floor (hysteresis)"
    s.odom = _Odom(soc=95)              # a fresh pack
    s._floor_check_t = -10.0
    s._check_battery_floor(300.0, None)
    assert not s._battery_floor


def test_sim_twin_without_bms_is_inert():
    s = _floor_server(soc=None)
    out = s._check_battery_floor(100.0, "job")
    assert s._battery_floor is False and out == "job"


def test_check_is_rate_limited_to_one_hz():
    s = _floor_server(soc=19)
    s._floor_check_t = 100.0
    s._check_battery_floor(100.5, None)     # 0.5 s since last: skipped
    assert s._battery_floor is False
    s._check_battery_floor(101.1, None)
    assert s._battery_floor is True


def test_facade_get_state_surfaces_soc_floor_and_guard():
    """The facade's get_state dropped odom.bms entirely — the one consumer
    of 'should I wrap up?' couldn't see SoC (AUTO_G1 review). Now soc,
    battery_floor, and guard_enabled ride the reply, None-safe for sim."""
    sys.path.insert(0, os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "backends", "g1_mujoco")))
    from nav_facade import NavFacade

    class FakeDrive:
        def state(self):
            return {"status": "ok", "battery_floor": True,
                    "odom": {"position": [1, 2, 0.8], "yaw": 0.0,
                             "fresh": True, "bms": {"soc": 19}},
                    "path_length": 12.0}

    f = NavFacade.__new__(NavFacade)
    f.drive = FakeDrive()
    f._slam_fresh = lambda: None
    f._path_total = 0.0
    st = f.get_state()
    assert st["soc"] == 19 and st["battery_floor"] is True
    assert st["guard_enabled"] is False        # platform default, by decision

    class SimDrive(FakeDrive):
        def state(self):
            return {"status": "ok",
                    "odom": {"position": [0, 0, 0.8], "yaw": 0.0,
                             "fresh": True}}

    f.drive = SimDrive()
    st = f.get_state()
    assert st["soc"] is None and st["battery_floor"] is None
