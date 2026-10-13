"""The floor button changes the facade's geometry, never just the display."""
from __future__ import annotations

import os
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("CAPRA_VIEWER_TAPS", "0")


@pytest.fixture
def viewer(monkeypatch):
    import capra.web.g1_real_viewer as v

    monkeypatch.setenv("CAPRA_VIEWER_TAPS", "0")
    monkeypatch.setattr(v, "LIDAR_CAL", dict(v.LIDAR_CAL))
    return v


class Tap:
    decisions = None

    def snapshot(self):
        return {}, [], {}

    def ages(self):
        return {}

    def get_latest(self, topic):
        return None


def app_client(v, monkeypatch, reply, *, nav=True, probe=True):
    calls = []

    def call(endpoint, cache, action, params, rcv_ms):
        calls.append((endpoint, action, params))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(v, "_tl_call", call)
    app = v.build_app(Tap(),
                      nav=SimpleNamespace(endpoint="control") if nav else None,
                      probe=SimpleNamespace(endpoint="probe") if probe else None)
    return TestClient(app), calls


def status(v, state="aligned", values=True):
    extr = asdict(v.lo.LidarExtrinsic(roll_deg=-3.5, pitch_deg=7.0, tz=1.23))
    return {"status": "ok", "alignment": {"state": state, "run_id": "test-run",
            "message": "test fit", "values": extr if values else None,
            "fit": {"rms_mm": 4.5, "n_inliers": 800}}}


def test_start_relays_token_without_claiming_alignment(viewer, monkeypatch):
    v = viewer
    reply = status(v, "collecting", values=False)
    c, calls = app_client(v, monkeypatch, reply)
    r = c.post("/api/floorfit", json={"values": {"apply": 1, "roll_deg": 99},
                                     "token": "operator-token"})
    assert r.status_code == 200
    assert r.json()["alignment"]["state"] == "collecting"
    assert r.json()["applied"] is False
    assert calls == [("control", "lidar_floor_align", {"_link": 1, "token": "operator-token"})]
    assert v.LIDAR_CAL["roll_deg"] == v.lo.LidarExtrinsic().roll_deg


def test_status_mirrors_accepted_geometry_and_rides_frame(viewer, monkeypatch):
    v = viewer
    reply = status(v)
    c, calls = app_client(v, monkeypatch, reply)
    r = c.get("/api/floorfit")
    assert r.json()["applied"] is True
    assert r.headers["cache-control"] == "no-store"
    assert calls == [("probe", "lidar_floor_status", {})]
    for key, value in reply["alignment"]["values"].items():
        assert v.LIDAR_CAL[key] == value
    assert c.get("/api/frame").json()["floor_alignment"]["alignment"] == reply["alignment"]


def test_facade_restart_clears_previous_display_correction(viewer, monkeypatch):
    v = viewer
    v.LIDAR_CAL.update(roll_deg=12, pitch_deg=-8, tz=1.1, band_lo=0.25)
    c, _ = app_client(v, monkeypatch, status(v, "uncalibrated", values=False))
    assert c.get("/api/floorfit").json()["applied"] is False
    for key, value in asdict(v.lo.LidarExtrinsic()).items():
        assert v.LIDAR_CAL[key] == value
    assert v.LIDAR_CAL["band_lo"] == 0.25


@pytest.mark.parametrize("reply", [
    {"status": "error", "error": "auth", "message": "token required"},
    {"status": "error", "message": "facade unavailable", "applied": True},
    TimeoutError(),
])
def test_failed_request_cannot_mutate_or_claim_success(viewer, monkeypatch, reply):
    v = viewer
    v.LIDAR_CAL["roll_deg"] = 4.0
    before = dict(v.LIDAR_CAL)
    c, _ = app_client(v, monkeypatch, reply)
    d = c.post("/api/floorfit", json={"values": {"apply": 1}}).json()
    assert d["status"] == "error" and d["applied"] is False
    assert v.LIDAR_CAL == before


def test_malformed_authoritative_values_are_not_displayed(viewer, monkeypatch):
    v = viewer
    reply = status(v)
    reply["alignment"]["values"]["pitch_deg"] = float("nan")
    before = dict(v.LIDAR_CAL)
    c, _ = app_client(v, monkeypatch, reply)
    d = c.get("/api/floorfit").json()
    assert d["status"] == "error" and not d["applied"]
    assert v.LIDAR_CAL == before


def test_legacy_measure_is_read_only_and_missing_nav_refuses(viewer, monkeypatch):
    v = viewer
    c, calls = app_client(v, monkeypatch, status(v, "uncalibrated", values=False), nav=False)
    assert c.post("/api/floorfit", json={"values": {"apply": 0}}).json()["status"] == "ok"
    d = c.post("/api/floorfit", json={"values": {"apply": 1}}).json()
    assert d["status"] == "error" and not d["applied"]
    assert calls == [("probe", "lidar_floor_status", {})]


def test_sync_runs_without_opening_alignment_page(viewer, monkeypatch):
    v = viewer
    c, calls = app_client(v, monkeypatch, status(v))
    with c:
        deadline = time.monotonic() + 3
        while v.LIDAR_CAL["roll_deg"] != -3.5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert v.LIDAR_CAL["roll_deg"] == -3.5
        assert calls[0] == ("probe", "lidar_floor_status", {})
        assert c.get("/api/frame").json()["floor_alignment"]["applied"] is True


def test_each_accumulated_sweep_uses_its_own_attitude_and_frame(viewer):
    v = viewer
    pts = np.array([[2.0, 0.8, -1.1, 4], [3, -1.2, -1.2, 2]], dtype=np.float32)
    batches = [({"frame": "flu", "rpy": [0.07, -0.03, 0]}, pts.tobytes()),
               ({"frame": "raw", "rpy": [-0.05, 0.02, 0]}, pts.tobytes())]
    body, rpy, cloud = v._lidar_points(batches)
    expected = np.concatenate([v.lo.lidar_to_body(pts, v._extr(meta["frame"]),
                                                 meta["rpy"], level=True)
                               for meta, _ in batches])
    np.testing.assert_allclose(body, expected)
    assert rpy == batches[-1][0]["rpy"]
    assert cloud.n_raw == 4


def test_authoritative_calibration_requires_levelled_display(viewer, monkeypatch):
    v = viewer
    v.LIDAR_CAL["level"] = 0.0
    c, _ = app_client(v, monkeypatch, status(v))
    c.get("/api/floorfit")
    assert v.LIDAR_CAL["level"] == 1.0
    response = c.post("/api/lidarcal", json={"values": {"level": 0.0}}).json()
    assert response["values"]["level"] == 1.0


def test_failed_refit_retains_previous_geometry_and_level(viewer, monkeypatch):
    v = viewer
    v.LIDAR_CAL["level"] = 0.0
    reply = status(v, "failed")
    c, _ = app_client(v, monkeypatch, reply)
    response = c.get("/api/floorfit").json()
    assert response["alignment"]["state"] == "failed"
    assert response["applied"] is False
    assert response["alignment"]["values"] == reply["alignment"]["values"]
    assert v.LIDAR_CAL["roll_deg"] == -3.5
    assert v.LIDAR_CAL["level"] == 1.0
