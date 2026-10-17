"""Three defects of the LiDAR floor alignment, each reproduced and fixed:

1. a calibration change cleared the terrain map, and the next update marked the robot's blind disk
   FREE (`stood`) with an obstacle it had seen on the way in forgotten — re-applying the SAME
   calibration deleted a 50 cm box 40 cm ahead. Now: the clear keeps the memory near the robot.
2. the SLAM lane publishes no body attitude, so the fit took the body as level and a steady lean
   became part of the MOUNT. Now: every captured sweep carries the drive's fused attitude when the
   stream has none; the stream's own meta still names the source.
3. an automatic invalidation (stream restart, gap, source change) retired plans and denied cards but
   never stopped a drive job already running on the lost geometry. Now: it stops it."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))

import test_lidar_floor_facade as fl  # noqa: E402  the facade stand-in, its clock and capture
from test_terrain_map import _live_rig_map  # noqa: E402

from asena.nav.map.terrain_map import FREE, OCCUPIED  # noqa: E402

# ---------- 1: the blind disk's memory ----------


def _box_seen_then_approached(keep: bool):
    """A 50 cm box seen 1 m ahead, then the robot 60 cm nearer (the box in its blind disk), then a
    calibration clear — kept near, or plain — and one more empty sweep where it stands."""
    m = _live_rig_map(stood_radius_m=0.724)
    box = np.column_stack((np.full(80, 1.0), np.linspace(-0.1, 0.1, 80), np.full(80, 0.5)))
    m.update(box, (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().any()
    m.update(np.empty((0, 3)), (0.6, 0.0, 0.0), t=1.0)
    assert m.blocked_mask().any()  # inside the blind disk: never looked at again, never decays
    m.clear(keep_near=((0.6, 0.0), 1.5) if keep else None)
    m.update(np.empty((0, 3)), (0.6, 0.0, 0.0), t=2.0)
    return m


BOX_AHEAD = np.array([[0.425, 0.0]])  # the box's cell, in the grid the robot's pose centres


def test_a_calibration_clear_keeps_the_obstacle_in_the_blind_disk():
    m = _box_seen_then_approached(keep=True)
    assert m.blocked_mask().any()
    grid = m.to_occupancy((0.6, 0.0, 0.0))
    assert grid.state_at(BOX_AHEAD).tolist() == [OCCUPIED]


def test_a_plain_clear_is_what_the_review_reproduced():
    """The frame-change clear still forgets everything: the robot standing in the disk
    then makes the box's cell FREE. That is the failure a calibration change must not repeat."""
    m = _box_seen_then_approached(keep=False)
    assert not m.blocked_mask().any()
    grid = m.to_occupancy((0.6, 0.0, 0.0))
    assert grid.state_at(BOX_AHEAD).tolist() == [FREE]


def test_the_near_keep_forgets_what_lies_beyond_its_radius_and_the_stood_disk():
    m = _live_rig_map(stood_radius_m=0.724)
    near = np.column_stack((np.full(60, 1.0), np.linspace(-0.1, 0.1, 60), np.full(60, 0.5)))
    far = np.column_stack((np.full(60, 3.0), np.linspace(-0.1, 0.1, 60), np.full(60, 0.5)))
    m.update(np.vstack([near, far]), (0.0, 0.0, 0.0), t=0.0)
    assert m.stood.any()
    m.clear(keep_near=((0.0, 0.0), 1.5))
    assert not m.stood.any()  # the standing evidence is re-earned by the next update
    grid = m.to_occupancy((0.0, 0.0, 0.0))
    assert grid.state_at(np.array([[1.025, 0.0]])).tolist() == [OCCUPIED]
    assert grid.state_at(np.array([[3.025, 0.0]])).tolist() != [OCCUPIED]


def test_a_clear_before_any_placement_is_a_plain_clear():
    m = _live_rig_map(stood_radius_m=0.724)
    m.clear(keep_near=((0.0, 0.0), 1.5))  # nothing placed: nothing to keep, nothing to index
    assert not m._placed and not m.blocked_mask().any()


def test_apply_and_invalidation_ask_the_live_loop_to_keep_the_near_memory():
    f = fl.facade()
    f._floor_status_data()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    assert f._tmap_clear_pending and f._tmap_keep_near_pending
    f._tmap_clear_pending = False  # the live loop consumed it
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert f._tmap_clear_pending and f._tmap_keep_near_pending
    assert f.FLOOR_KEEP_NEAR_M == 1.5


def test_a_pending_full_clear_is_not_turned_into_a_partial_one():
    """The anchor frame changed (or RESET MAP) and the live loop has not consumed that clear yet:
    a calibration change landing now must not keep old-frame memory."""
    f = fl.facade()
    f._floor_status_data()
    f._tmap_clear_pending, f._tmap_keep_near_pending = True, False  # as the frame setters leave it
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    assert f._tmap_clear_pending and not f._tmap_keep_near_pending
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert f._tmap_clear_pending and not f._tmap_keep_near_pending


def test_an_unknown_motion_state_is_stopped_like_motion():
    f = fl.facade()
    f._floor_status_data()
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    halts = []
    f._halt_everything = lambda why: halts.append(why) or {"status": "ok"}
    f.drive.state = lambda: {"status": "error", "message": "timeout"}  # the drive gave no state
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert halts == ["LiDAR floor calibration lost"]
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta) if False else None
    f._floor_status_data()

    def boom():
        raise RuntimeError("no drive")

    f.drive.state = boom
    f._lidar_floor["values"] = dict(fl.VALUES)  # something to invalidate again
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert halts == ["LiDAR floor calibration lost"] * 2


# ---------- 2: the body's attitude ----------


def _fit_with_drive_pitch(monkeypatch, pitch_rad: float):
    f, _clock = fl.capture_facade(monkeypatch)
    s = fl.state()
    s["odom"]["rpy"] = [0.0, pitch_rad, 0.0]
    f.drive.state = lambda: s
    f._lidar_floor_worker()
    return f, f._floor_status_data()


def test_the_capture_takes_the_drives_attitude_when_the_stream_has_none(monkeypatch):
    _f0, level = _fit_with_drive_pitch(monkeypatch, 0.0)
    assert level["state"] == "aligned"
    assert level["values"]["pitch_deg"] == pytest.approx(-14, abs=.15)
    f, leaned = _fit_with_drive_pitch(monkeypatch, math.radians(-5.0))
    assert leaned["state"] == "aligned", leaned
    # the same floor seen by a body pitched 5 deg: the MOUNT solved differs by those 5 deg (the
    # sign is the IMU convention's); before the fix the lean was invisible and the mount read -14
    gap = abs(leaned["values"]["pitch_deg"] - level["values"]["pitch_deg"])
    assert gap == pytest.approx(5.0, abs=.3)
    assert leaned["values"]["roll_deg"] == pytest.approx(4, abs=.3)
    # the accepted record names the STREAM's source (no attitude of its own): the next live sweep
    # of that stream does not read as another source and invalidate the fit
    assert leaned["source"][2] is False
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane", "_stream_epoch": 0}
    values, _rev = f._floor_values_for_scan(meta, 0.0)
    assert values is not None and values["pitch_deg"] == leaned["values"]["pitch_deg"]


def test_a_stream_that_carries_its_own_attitude_is_left_alone(monkeypatch):
    f, clock = fl.capture_facade(monkeypatch)
    original = f.lidar.latest
    seen = []

    def latest():
        meta, pts, age = original()
        meta = {**meta, "rpy": [0.0, 0.0, 0.0]}
        return meta, pts, age

    f.lidar.latest = latest
    from asena.nav.geometry import floor_alignment
    fit = floor_alignment.fit_floor_alignment

    def spy(samples):
        seen.extend(m for m, _ in samples)
        return fit(samples)

    monkeypatch.setattr(floor_alignment, "fit_floor_alignment", spy)
    f._lidar_floor_worker()
    assert f._floor_status_data()["state"] == "aligned"
    assert seen and all(m.get("rpy_source") is None for m in seen)


# ---------- 3: motion on lost geometry ----------


def _facade_with_motion(job_active: bool):
    f = fl.facade()
    s = fl.state()
    s["job_active"] = job_active
    f.drive.state = lambda: s
    f._floor_status_data()
    halts = []
    f._halt_everything = lambda why: halts.append(why) or {"status": "ok"}
    return f, halts


def test_invalidation_stops_a_drive_job_running_on_the_lost_geometry():
    f, halts = _facade_with_motion(job_active=False)
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    assert halts == []  # an apply is gated on no motion: nothing to stop
    s = fl.state()
    s["job_active"] = True
    f.drive.state = lambda: s
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert halts == ["LiDAR floor calibration lost"]
    assert f._floor_status_data()["values"] is None


def test_invalidation_with_nothing_moving_sends_no_stop():
    f, halts = _facade_with_motion(job_active=False)
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert halts == []


def test_a_campaign_counts_as_motion():
    f, halts = _facade_with_motion(job_active=False)
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    f._campaign_stop = object()
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert halts == ["LiDAR floor calibration lost"]


def test_a_stop_that_raises_does_not_mask_the_invalidation():
    f, _halts = _facade_with_motion(job_active=False)
    meta = {"t": time.time(), "frame": "flu", "src": "slam_lane"}
    f._apply_floor_alignment({"values": fl.VALUES, "fit": {}}, meta)
    s = fl.state()
    s["job_active"] = True
    f.drive.state = lambda: s

    def boom(_why):
        raise RuntimeError("drive link down")

    f._halt_everything = boom
    f._invalidate_floor_alignment(f._lidar_floor_revision)
    assert f._floor_status_data()["state"] == "uncalibrated"
