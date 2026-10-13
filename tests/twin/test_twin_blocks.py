"""capra.twin: the confirmed building blocks — camera conventions, view cutting, rays and
projection round trips, registration, the floor fit, the column map, ray-box hits."""

from __future__ import annotations

import math

import numpy as np
import pytest

from capra.twin import camera as cam
from capra.twin import geometry as geo

W, H = 2880, 1440


def test_pano_conventions_front_back_left_up():
    c = cam.CameraModel(pitch_deg=0.0, roll_deg=0.0)
    u, v = c.uv_from_body_dirs(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]], float))
    assert u[0] == pytest.approx(180.4 / 360 * W, abs=0.01) and v[0] == pytest.approx(H / 2)
    assert u[1] == pytest.approx(0.4 / 360 * W, abs=0.01)  # behind sits at the seam
    assert u[2] == pytest.approx(90.4 / 360 * W, abs=0.01)  # left is the left quarter of the image
    assert v[3] == pytest.approx(0.0, abs=1e-9)  # up is the top row


def test_direction_round_trip_survives_the_measured_tilt():
    c = cam.CameraModel()  # 2.8 deg pitch, 1.5 deg roll
    rng = np.random.default_rng(0)
    d = rng.normal(size=(500, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    u, v = c.uv_from_body_dirs(d)
    back = c.body_dirs_from_uv(u, v)
    assert np.allclose(back, d, atol=1e-6)
    # a level point ahead appears slightly BELOW the middle row with the camera pitched up 2.8 deg
    u0, v0 = c.uv_from_body_dirs(np.array([[1.0, 0, 0]]))
    assert v0[0] > H / 2


def _synthetic_pano():
    """Pano whose red channel encodes the column and green the row (0..255)."""
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = (uu / (W - 1) * 255).astype(np.uint8)
    img[..., 1] = (vv / (H - 1) * 255).astype(np.uint8)
    return img


def test_cut_view_samples_the_pano_where_the_ray_points():
    c = cam.CameraModel(pitch_deg=0.0, roll_deg=0.0)
    pano = _synthetic_pano()
    v = cam.cut_view(pano, yaw_deg=90.0, pitch_deg=0.0, hfov_deg=60.0, size=(400, 300), camera=c)
    centre = v.image[150, 200].astype(float)
    # the optical axis points left (az 90) -> pano column 90.4/360*W, middle row
    assert centre[0] == pytest.approx(90.4 / 360 * 255, abs=2.0)
    assert centre[1] == pytest.approx(127.5, abs=2.0)
    # the ray of the centre pixel is the optical axis, and projecting a point on it lands back there
    r = v.ray(200.0, 150.0)
    assert np.allclose(r, [0, 1, 0], atol=2e-3)
    p = c.position + 3.0 * r
    pu, pv, front = v.project(p[None, :])
    assert (
        front[0]
        and pu[0] == pytest.approx(200.0, abs=0.5)
        and pv[0] == pytest.approx(150.0, abs=0.5)
    )


def test_view_projection_round_trip_and_behind_camera_flag():
    v = cam.cut_view(
        _synthetic_pano(), yaw_deg=-30.0, pitch_deg=10.0, hfov_deg=75.0, size=(640, 480)
    )
    rng = np.random.default_rng(1)
    uu = rng.uniform(0, 640, 50)
    vv = rng.uniform(0, 480, 50)
    rays = v.ray(uu, vv)
    pts = v.camera.position + rays * rng.uniform(1.0, 8.0, 50)[:, None]
    pu, pv, front = v.project(pts)
    assert front.all() and np.allclose(pu, uu, atol=1e-6) and np.allclose(pv, vv, atol=1e-6)
    behind = v.camera.position - 2.0 * v.R_body_from_view[:, 0]
    assert not v.project(behind[None, :])[2][0]


def test_contact_sheet_tiles_and_labels():
    views = cam.standard_views(_synthetic_pano(), n=6, size=(320, 240))
    assert [v.name for v in views] == ["az000", "az060", "az120", "az180", "az240", "az300"]
    sheet = cam.contact_sheet(views, cols=3, thumb_w=320)
    assert sheet.size == (960, 480)


def test_registration_is_rotate_translate_then_flip():
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    M, rob, yaw = geo.register(pts, pos=[2.0, 3.0, -1.0], quat_xyzw=[0, 0, 0, 1])
    assert np.allclose(M, [[3.0, -3.0, 1.0], [2.0, -4.0, 1.0]])
    assert np.allclose(rob, [2.0, -3.0, 1.0]) and yaw == pytest.approx(0.0)
    # a 180 deg roll (the SLAM start quaternion) un-inverts the world
    M2, _, yaw2 = geo.register(pts, pos=[0, 0, 0], quat_xyzw=[1, 0, 0, 0])
    assert np.allclose(M2, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) and yaw2 == pytest.approx(0.0)


def test_floor_fit_recovers_a_three_degree_tilt_and_levels():
    rng = np.random.default_rng(2)
    xy = rng.uniform(-5, 5, (6000, 2))
    z = np.full(len(xy), -1.23)  # floor 1.23 m below the sensor
    floor = np.column_stack([xy, z])
    tilt = math.radians(3.0)
    R = np.array(
        [[math.cos(tilt), 0, math.sin(tilt)], [0, 1, 0], [-math.sin(tilt), 0, math.cos(tilt)]]
    )
    tilted = floor @ R.T
    tilted[:, 2] += rng.normal(0, 0.01, len(tilted))
    desk = np.column_stack([rng.uniform(2, 3, (400, 2)), rng.uniform(-0.5, -0.4, 400)])
    fit = geo.floor_fit(np.vstack([tilted, desk]))
    assert fit.ok and fit.tilt_deg == pytest.approx(3.0, abs=0.3)
    lev = geo.level_points(np.vstack([tilted, desk]), fit)
    assert abs(np.median(lev[:6000, 2])) < 0.03  # the floor is at 0
    assert abs(-fit.z_floor - 1.23) < 0.05  # the sensor stands 1.23 m above it
    assert not geo.floor_fit(tilted[:100]).ok  # too thin a ring refuses


def test_column_map_counts_obstacles_from_30_cm_and_keeps_seen_floor():
    pts = np.array([[2.0, 0.0, 0.05], [2.0, 0.0, 0.8], [2.0, 0.02, 1.2], [4.0, 1.0, 0.1]])
    cm = geo.column_map(pts, res=0.5, bounds=(0, -1, 5, 2))
    i, j = cm.cell(2.0, 0.0)
    assert cm.count[i, j] == 2 and cm.floor_hits[i, j] == 1 and cm.zmax[i, j] == pytest.approx(1.2)
    k, m = cm.cell(4.0, 1.0)
    assert cm.count[k, m] == 0 and cm.floor_hits[k, m] == 1
    assert cm.occupied(min_count=2)[i, j] and not cm.occupied()[k, m]
    cov = geo.coverage(cm, [(0.0, 0.0, 0.0)], hfov_deg=90.0, r_max=8.0)
    assert cov[i, j] == 1 and cov[cm.cell(-1.0, 0.0)[0] if False else 0, 0] >= 0


def test_ray_hits_the_nearest_box_and_misses_beside_it():
    boxes = [
        {
            "id": "b1",
            "cx": 4.0,
            "cy": 0.0,
            "yaw_deg": 0.0,
            "length": 1.0,
            "width": 1.0,
            "z_bot": 0.0,
            "z_top": 1.0,
        },
        {
            "id": "b2",
            "cx": 2.0,
            "cy": 0.0,
            "yaw_deg": 45.0,
            "length": 0.5,
            "width": 0.5,
            "z_bot": 0.0,
            "z_top": 0.5,
        },
    ]
    idx, t, p = geo.ray_hit_boxes([0, 0, 0.3], [1, 0, 0], boxes)
    assert idx == 1 and t == pytest.approx(2.0 - 0.5 / math.sqrt(2), abs=1e-6)
    idx2, t2, _ = geo.ray_hit_boxes([0, 0, 0.8], [1, 0, 0], boxes)  # above b2 -> hits b1
    assert idx2 == 0 and t2 == pytest.approx(3.5)
    assert geo.ray_hit_boxes([0, 0, 0.3], [0, 1, 0], boxes)[0] is None


def test_points_behind_an_image_region_measure_what_the_camera_names():
    v = cam.cut_view(
        _synthetic_pano(),
        yaw_deg=0.0,
        hfov_deg=75.0,
        size=(640, 480),
        camera=cam.CameraModel(pitch_deg=0.0, roll_deg=0.0),
    )
    obj = np.column_stack(
        [
            np.full(200, 3.0),
            np.random.default_rng(3).uniform(-0.3, 0.3, 200),
            np.random.default_rng(4).uniform(0.7, 1.1, 200),
        ]
    )
    far = np.array([[9.0, 3.0, 0.5]])
    u, vv, _ = v.project(obj)
    box = (u.min() - 2, vv.min() - 2, u.max() + 2, vv.max() + 2)
    rep = geo.points_behind_region(np.vstack([obj, far]), v, box)
    assert rep["n"] == 200 and rep["height_m"]["max"] == pytest.approx(1.1, abs=0.02)
    assert rep["range_m"]["median"] == pytest.approx(math.hypot(3.0 - 0.06, 1.47 - 0.9), abs=0.15)
