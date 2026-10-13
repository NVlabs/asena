"""The floor solve changes navigation geometry, with fresh/disarmed capture gates."""
from __future__ import annotations

import copy
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
import nav_facade as nf  # noqa: E402
from nav_facade import NAV_WRITE, PROBE_OK, TOKEN_REQUIRED, LidarTap, NavFacade  # noqa: E402

VALUES = dict(roll_deg=0., pitch_deg=12., yaw_deg=0., tx=0., ty=0., tz=1.23,
              flip_y=False)


def state():
    return dict(status="ok", armed=False, job_active=False,
                odom=dict(fresh=True, age_s=0., position=[0., 0., .79],
                          velocity=[0., 0., 0.], yaw_speed=0., rpy=[0., 0., 0.]))


def facade():
    f = NavFacade.__new__(NavFacade)
    f.drive = type("Drive", (), {"state": lambda self: state()})()
    f._pixel_proposal = {}
    f._tmap_lock = threading.Lock()
    return f


def test_calibration_is_operator_write_and_status_is_read_only():
    assert "lidar_floor_align" in NAV_WRITE & TOKEN_REQUIRED
    assert "lidar_floor_align" not in PROBE_OK
    assert "lidar_floor_status" in PROBE_OK


@pytest.mark.parametrize("change", [
    {"armed": True}, {"job_active": True}, {"status": "error"},
    {"odom": {}}, {"odom": {**state()["odom"], "fresh": False}},
    {"odom": {**state()["odom"], "velocity": [.1, 0., 0.]}},
    {"odom": {**state()["odom"], "yaw_speed": float("nan")}},
])
def test_capture_refuses_unsafe_or_missing_state(change):
    s = state()
    s.update(change)
    with pytest.raises(ValueError):
        NavFacade._floor_stationary(s)


def test_zero_velocity_and_yaw_rate_are_valid():
    assert np.isfinite(NavFacade._floor_stationary(state())).all()


def test_success_changes_obstacle_geometry_and_discards_old_evidence():
    from capra.nav.map.lidar_obstacles import LidarExtrinsic, lidar_to_body
    f = facade()
    f._pixel_proposal = {"state": "proposed", "id": "old"}
    f._last_plan = {"decision": "clear"}
    f._tmap_t = time.time()
    f._floor_status_data()
    result = {"status": "ok", "values": VALUES, "fit": {"rms_mm": 5.}}
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment(result, meta)
    status = f.lidar_floor_status()["alignment"]
    assert status["values"] == VALUES
    assert f._tmap_clear_pending and f._tmap_t == 0
    assert not f._last_plan
    assert f._pixel_proposal["state"] == "denied"
    # The same accepted extrinsic actually removes a tilted floor from the checker.
    rng = np.random.default_rng(2)
    floor = np.column_stack([rng.uniform(1.5, 3., 5000),
                             rng.uniform(-2., 2., 5000), np.zeros(5000)])
    extr = LidarExtrinsic(**VALUES)
    raw = (floor - [0., 0., extr.tz]) @ extr.rotation()
    cloud = f._obstacle_cloud(meta, raw)
    assert cloud.is_empty
    assert np.max(np.abs(lidar_to_body(raw, extr)[:, 2])) < 1e-10


def test_invalidated_stream_never_reuses_previous_boot_alignment():
    f = facade()
    f._floor_status_data()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": VALUES, "fit": {}}, meta)
    f._pixel_proposal = {"state": "proposed"}
    halt_seq = f._halt_seq
    f._floor_values_for_scan({**meta, "t": meta["t"] + 5.})
    st = f._floor_status_data()
    assert st["values"] is None and st["state"] == "uncalibrated"
    assert f._tmap_clear_pending
    assert f._pixel_proposal["state"] == "denied"
    assert f._halt_seq > halt_seq and f._pose_frame_changed


def test_status_snapshot_cannot_mutate_calibration():
    f = facade()
    st = f._floor_status_data()
    st["values"] = copy.copy(VALUES)
    assert f._floor_status_data()["values"] is None


def test_worker_failure_preserves_accepted_calibration(monkeypatch):
    f = facade()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._floor_status_data()
    f._apply_floor_alignment({"values": VALUES, "fit": {}}, meta)
    f.lidar = type("Lidar", (), {"latest": lambda self: None})()
    f.FLOOR_CAPTURE_TIMEOUT_S = .01
    f._lidar_floor_worker()
    st = f._floor_status_data()
    assert st["state"] == "failed"
    assert st["values"] == VALUES


def test_apply_map_lock_timeout_is_failure_and_leaves_old_values():
    f = facade()
    f._floor_status_data()
    f._tmap_lock_timeout = .001
    with f._tmap_lock:
        with pytest.raises(ValueError, match="map"):
            f._apply_floor_alignment({"values": VALUES, "fit": {}},
                                    {"t": time.time(), "frame": "flu"})
    assert f._floor_status_data()["values"] is None


def test_concurrent_consumer_order_does_not_invalidate_good_alignment():
    f = facade()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane", "_stream_epoch": 0}
    f._apply_floor_alignment({"values": VALUES, "fit": {}}, meta)
    f._floor_values_for_scan({**meta, "t": meta["t"] + .1})
    values, _ = f._floor_values_for_scan(meta)
    assert values == VALUES
    f._floor_values_for_scan({**meta, "_stream_epoch": 1})
    assert f._floor_status_data()["values"] is None


def test_idle_consumers_do_not_expire_a_continuously_receiving_tap():
    f = facade()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane", "_stream_epoch": 0}
    f._apply_floor_alignment({"values": VALUES, "fit": {}}, meta)
    values, _ = f._floor_values_for_scan({**meta, "t": meta["t"] + 30.})
    assert values == VALUES


def test_tap_detects_restarts_at_ingress():
    tap = LidarTap.__new__(LidarTap)
    tap._lock = threading.Lock()
    tap._latest = None
    for stamp, received, epoch in [(10., 0., 0), (10.1, .1, 0),
                                    (1., .2, 1), (5., 4., 2)]:
        tap._record_latest({"t": stamp, "src": "slam_lane", "frame": "flu"}, b"", received)
        assert tap._latest[0]["_stream_epoch"] == epoch


def test_invalidation_does_not_allow_a_second_worker():
    f = facade()
    meta = {"t": time.time(), "frame": "flu"}
    f._apply_floor_alignment({"values": VALUES, "fit": {}}, meta)
    f._lidar_floor_active = True
    f.lidar = object()
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert f.lidar_floor_align()["status"] == "error"
    assert f._lidar_floor_active


class Clock:
    def __init__(self):
        self.t = 1000.

    def time(self):
        return self.t

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def capture_facade(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(nf, "time", clock)
    f = facade()
    f._floor_status_data()
    from test_floor_alignment import scene
    pts = scene(roll=4, pitch=-14)
    f.lidar = type("Lidar", (), {"latest": lambda self: (
        {"t": clock.time(), "window_s": .05, "frame": "flu", "src": "slam_lane",
         "_stream_epoch": 0}, pts, 0.)})()
    return f, clock


def test_full_capture_fit_commit_without_hardware(monkeypatch):
    f, _ = capture_facade(monkeypatch)
    f._lidar_floor_worker()
    st = f._floor_status_data()
    assert st["state"] == "aligned", st
    assert st["values"]["pitch_deg"] == pytest.approx(-14, abs=.15)
    assert st["values"]["roll_deg"] == pytest.approx(4, abs=.15)
    assert 8 <= st["fit"]["n_sweeps"] <= 20
    assert not f._lidar_floor_active


@pytest.mark.parametrize("failure", ["motion", "armed", "stale", "epoch", "nan", "posture"])
def test_post_fit_changes_refuse_commit(monkeypatch, failure):
    from capra.nav.geometry import floor_alignment
    f, clock = capture_facade(monkeypatch)
    fit = floor_alignment.fit_floor_alignment
    original_latest = f.lidar.latest

    def tamper(samples):
        result = fit(samples)
        if failure in ("motion", "armed", "posture"):
            s = state()
            if failure == "armed":
                s["armed"] = True
            elif failure == "posture":
                s["odom"]["rpy"] = [.06, 0., 0.]
            else:
                s["odom"]["velocity"] = [.1, 0., 0.]
            f.drive.state = lambda: s
        else:
            meta, pts, age = original_latest()
            if failure == "stale":
                clock.sleep(1.)
            elif failure == "epoch":
                meta["_stream_epoch"] = 1
            else:
                meta["t"] = float("nan")
            f.lidar.latest = lambda: (meta, pts, age)
        return result

    monkeypatch.setattr(floor_alignment, "fit_floor_alignment", tamper)
    f._lidar_floor_worker()
    st = f._floor_status_data()
    assert st["state"] == "failed", st
    assert st["values"] is None


def test_commit_revalidates_after_waiting_for_map_lock():
    f = facade()
    f._floor_status_data()

    def validate():
        assert f._tmap_lock.locked()
        raise ValueError("source changed while waiting")

    with pytest.raises(ValueError, match="source changed"):
        f._apply_floor_alignment({"values": VALUES, "fit": {}}, {}, validate=validate)
    assert f._floor_status_data()["values"] is None
    assert not f._tmap_lock.locked()


def test_calibrated_map_uses_current_height_and_conservative_visibility():
    from capra.nav.map.terrain_map import LocalTerrainMap
    f = facade()
    meta = {"t": time.time(), "frame": "flu"}
    values = {**VALUES, "pitch_deg": 20., "tz": 1.33}
    f._apply_floor_alignment({"values": values, "fit": {}}, meta)
    tmap = LocalTerrainMap(half_extent_m=2., res_m=.1, min_obstacle_m=.3)
    f._floor_configure_terrain(tmap, meta)
    assert tmap.sensor_height == 1.33
    assert tmap.fov_min_deg == -51. and tmap.fov_max_deg == 6.
    assert tmap.stood_radius_m == pytest.approx(.723, abs=.002)
    sensor_up = tmap.sensor_up_world.copy()
    f._floor_configure_terrain(tmap, meta, yaw=np.pi / 2)
    assert tmap.sensor_up_world == pytest.approx([-sensor_up[1], sensor_up[0], sensor_up[2]])
