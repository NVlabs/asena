"""The head OAK's numpy camera model and the point math on top of it.

The model must be cv2's to the last term, because the solve fitted the calibration in cv2
with the whole dist vector: the forward map is checked against cv2.projectPoints on the full
1280x800 frame, the inverse against cv2's ITERATED undistort (its default is 35-40 px wrong at
this lens's corners, and a test pins that too). The depth, plane and sigma math runs on a chip bag
on a counter, ray-cast through the OAK's own lens. The cv2 comparisons skip without cv2; the rest
is numpy only, like the module.
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from capra.sensors import oak_geometry as og
from capra.sensors.oak import OAK_DIST

REPO = Path(__file__).resolve().parents[1]

W, H = 1280, 800
K = np.array([[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]])
#: OAK_DIST is the first 8 of what depthai returned (oak_caps printed [:8]); zero-padded to 14 it
#: is only a test lens — the runtime takes dist from the calibration file
OAK14 = og.pad_dist(OAK_DIST)
MILD14 = OAK14.copy()  # prism and tilt that stay invertible over the frame (first fold 81 deg)
MILD14[8:12] = [2e-4, -5e-5, -1.5e-4, 3e-5]
MILD14[12:14] = [0.01, -0.008]
STRONG14 = OAK14.copy()  # ten times the prism: folds at 73.7 deg, inside the frame
STRONG14[8:12] = [2e-3, -5e-4, -1.5e-3, 3e-4]
STRONG14[12:14] = [0.02, -0.015]
LENSES = {"oak8_padded14": OAK14, "mild14": MILD14, "strong14": STRONG14}
CORNERS = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], dtype=float)


def _grid(step: int = 4) -> np.ndarray:
    """Every `step` px over the frame plus the last row and column (64,521 pixels at 4)."""
    us = np.r_[np.arange(0, W, step), W - 1].astype(float)
    vs = np.r_[np.arange(0, H, step), H - 1].astype(float)
    uu, vv = np.meshgrid(us, vs)
    return np.column_stack([uu.ravel(), vv.ravel()])


def _cv_project(cv2, xy: np.ndarray, dist) -> np.ndarray:
    obj = np.column_stack([xy, np.ones(len(xy))]).reshape(-1, 1, 3)
    return cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)


def _roundtrip_px(xy: np.ndarray, uv: np.ndarray, dist) -> np.ndarray:
    back = og.project(np.column_stack([xy, np.ones(len(xy))]), K, dist)[0]
    return np.hypot(*(back - uv).T)


# ---- the camera model against cv2


@pytest.mark.parametrize("lens", list(LENSES))
def test_distort_matches_cv2_project_points_on_the_full_grid(lens):
    cv2 = pytest.importorskip("cv2")
    dist = LENSES[lens]
    uv = _grid()
    xy = og.undistort(uv, K, dist)
    xy = xy[np.isfinite(xy).all(axis=1)]  # the strong lens has no ray at its right edge
    assert len(xy) > 64_000
    ours = og.project(np.column_stack([xy, np.ones(len(xy))]), K, dist)[0]
    assert np.abs(ours - _cv_project(cv2, xy, dist)).max() < 1e-9  # measured 4.5e-13 .. 6.8e-13
    # distort() is the same map before K
    xyd = og.distort(xy, dist)
    assert np.abs(xyd[:, 0] * K[0, 0] + K[0, 2] - ours[:, 0]).max() < 1e-9
    # and at random rays out to the corner radius, not only at the grid's own rays
    rng = np.random.default_rng(0)
    r = np.hypot(xy[:, 0], xy[:, 1]).max() * np.sqrt(rng.uniform(0, 1, 20_000))
    th = rng.uniform(0, 2 * np.pi, 20_000)
    xr = np.column_stack([r * np.cos(th), r * np.sin(th)])
    ours = og.project(np.column_stack([xr, np.ones(len(xr))]), K, dist)[0]
    assert np.abs(ours - _cv_project(cv2, xr, dist)).max() < 1e-9


def test_undistort_round_trips_everywhere_on_the_oak_lens():
    uv = _grid()
    xy = og.undistort(uv, K, OAK14)
    assert np.isfinite(xy).all()  # converged fraction 1.0
    assert _roundtrip_px(xy, uv, OAK14).max() < 1e-6  # measured 1.0e-9
    # Newton after three fixed-point seeds: 8 iterations at every corner to 1e-9 px (OpenCV's
    # fixed point alone needs 44-47 for 0.01 px there)
    _, n_it, resid = og._invert(CORNERS, K, OAK14)
    assert (n_it <= 10).all(), n_it
    assert (resid < 1e-6).all()
    # the model puts the corners 75-76.5 deg off-axis, past the device's own 127 deg diagonal
    assert og.off_axis_deg(CORNERS, K, OAK14) == pytest.approx(
        [75.27, 75.35, 76.41, 76.50], abs=0.01
    )
    # a pixel's ray is z-normalised: depth times the ray is the point
    ray = og.pixel_ray([[899.0, 296.0]], K, OAK14)[0]
    assert ray[2] == 1.0
    assert og.project(0.47 * ray, K, OAK14)[0][0] == pytest.approx([899.0, 296.0], abs=1e-9)


def test_undistort_matches_cv2_undistort_points_iter():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "undistortPointsIter"):
        pytest.skip("this cv2 has no undistortPointsIter (OpenCV 5 folded it into undistortPoints)")
    uv = _grid()
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    ref = cv2.undistortPointsIter(uv.reshape(-1, 1, 2), K, OAK14, None, None, crit).reshape(-1, 2)
    ours = og.undistort(uv, K, OAK14)
    assert np.abs(ours - ref).max() * K[0, 0] < 1e-6  # measured 8.3e-9 px


def test_default_cv2_undistort_points_is_not_a_reference():
    """Why the plan compares against the iterated inverse: cv2.undistortPoints stops after 5
    fixed-point iterations, and at this lens's corners that is 35-40 px from the pixel it was
    given (35.2, 35.5, 39.2, 39.5 px)."""
    cv2 = pytest.importorskip("cv2")
    xy = cv2.undistortPoints(CORNERS.reshape(-1, 1, 2), K, OAK14).reshape(-1, 2)
    assert (_roundtrip_px(xy, CORNERS, OAK14) > 30.0).all()


def test_a_lens_that_folds_inside_the_frame_is_reported():
    inv = og.invertibility(K, STRONG14, W, H)
    assert inv["n_failed"] == 51 and inv["n"] == 161 * 101
    assert len(inv["failed_uv"]) == inv["n_failed"]
    assert (inv["failed_uv"][:, 0] >= 1228).all(), inv["failed_uv"][:, 0].min()
    assert inv["max_roundtrip_px"] < 1e-6  # where it does invert, it is exact
    assert np.isnan(og.undistort(inv["failed_uv"], K, STRONG14)).all()
    assert np.isnan(og.pixel_ray(inv["failed_uv"], K, STRONG14)).all()
    # on the full 4 px grid: 178 pixels, all in columns 1228-1279 (the prototype's count)
    xy = og.undistort(_grid(), K, STRONG14)
    bad = ~np.isfinite(xy).all(axis=1)
    assert bad.sum() == 178 and (_grid()[bad][:, 0] >= 1228).all()
    # the real lens and the mild one invert everywhere
    for dist in (OAK14, MILD14):
        ok = og.invertibility(K, dist, W, H)
        assert ok["n_failed"] == 0 and len(ok["failed_uv"]) == 0
        assert ok["max_roundtrip_px"] < 1e-6


def _r_d(uv: np.ndarray) -> np.ndarray:
    """The distorted normalised radius of each pixel (no tilt, no tangential terms)."""
    return np.hypot((uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1])


def test_an_answer_past_a_fold_has_no_ray_even_when_it_round_trips():
    """k1 = -1 alone: r_d = r - r^3 folds at r = 0.577, r_d = 2 / (3 sqrt 3) = 0.385, about
    218 px from the centre. Pixel (0, 388.3) solves to x = 1.354, which round-trips to 4e-12 px
    with det +3.7 — but both eigenvalues of the Jacobian there are negative: past r = 0.577 and
    r = 1 the map has flipped twice and the ray points the wrong way. The det-at-the-answer rule
    took it; it has no ray, and neither has any pixel past the fold
    radius, while every pixel inside it still inverts."""
    k1 = og.pad_dist([-1.0, 0.0, 0.0, 0.0, 0.0])
    px = np.array([[0.0, 388.3]])
    xy, _, resid = og._invert(px, K, k1)
    assert xy[0] == pytest.approx([1.35382178, 0.0], abs=1e-8) and resid[0] < 1e-9
    J = np.array(og._rtp_jacobian(xy[0, 0], xy[0, 1], k1)).reshape(2, 2)
    assert np.linalg.det(J) > 0.0 and (np.linalg.eigvals(J) < 0.0).all()
    assert np.isnan(og.undistort(px, K, k1)).all()
    assert np.isnan(og.pixel_ray(px, K, k1)).all()
    # the load-time check reports it: exactly the 13,924 pixels of the 8 px grid past the fold
    fold_r_d = 2.0 / (3.0 * math.sqrt(3.0))
    inv = og.invertibility(K, k1, W, H)
    assert inv["n_failed"] == 13_924 and (_r_d(inv["failed_uv"]) > fold_r_d).all()
    assert inv["max_roundtrip_px"] < 1e-6
    inside = _grid(8)[_r_d(_grid(8)) < fold_r_d]
    assert len(inside) == inv["n"] - inv["n_failed"]
    xy_in = og.undistort(inside, K, k1)
    assert np.isfinite(xy_in).all() and np.hypot(*xy_in.T).max() < 1 / math.sqrt(3.0)
    assert _roundtrip_px(xy_in, inside, k1).max() < 1e-6
    # 200 px left of the centre, inside the 218 px fold radius: the lens's own branch
    ray = og.pixel_ray([[439.5, 388.3]], K, k1)[0]
    assert ray == pytest.approx([-0.434849, 0.0, 1.0], abs=1e-6)
    assert og.project(ray, K, k1)[0][0] == pytest.approx([439.5, 388.3], abs=1e-9)


def test_a_fold_that_closes_again_is_seen_along_the_segment():
    """k1 = -1, k2 = 0.4: r_d = r - r^3 + 0.4 r^5 folds for r in (0.707, 1) only (det < 0
    there, both eigenvalues positive again beyond), so an answer past the band looks like the
    lens at its own pixel. Pixel (0, 388.3) solves to x = -1.492: only the samples along the
    segment from the optical axis see the band it crossed."""
    d = og.pad_dist([-1.0, 0.4, 0.0, 0.0, 0.0])
    px = np.array([[0.0, 388.3]])
    xy, _, resid = og._invert(px, K, d)
    assert xy[0, 0] == pytest.approx(-1.4919, abs=1e-4) and resid[0] < 1e-9
    J = np.array(og._rtp_jacobian(xy[0, 0], xy[0, 1], d)).reshape(2, 2)
    assert (np.linalg.eigvals(J) > 0.0).all()
    assert og._on_axis_branch(xy, d, n=1).tolist() == [True]  # the answer alone passes
    assert og._on_axis_branch(xy, d).tolist() == [False]
    assert np.isnan(og.undistort(px, K, d)).all()
    # the band's inner edge r = 1/sqrt(2) is the largest r_d the lens's own branch reaches: the
    # pixels past it fail, the ones inside (three preimages between r_d 0.4 and 0.424) invert
    edge_r_d = 1.0 / math.sqrt(2.0) * (1.0 - 0.5 + 0.4 * 0.25)
    inv = og.invertibility(K, d, W, H)
    assert inv["n_failed"] == int((_r_d(_grid(8)) > edge_r_d).sum()) == 13_421
    assert (_r_d(inv["failed_uv"]) > edge_r_d).all()


def test_local_scale():
    s = og.local_scale([[639.5, 388.3], [899.0, 296.0]], K, OAK14)
    assert s[0] == pytest.approx([567.2, 567.1], abs=0.5)
    assert s[1] == pytest.approx([520.5, 442.0], abs=0.5)  # the reach pixel
    # the analytic Jacobian is the derivative of project, tilt included
    for dist in (OAK14, STRONG14):
        uv = np.array([[899.0, 296.0], [100.0, 700.0], [1100.0, 120.0]])
        J = og.local_jacobian(uv, K, dist)
        xy = og.undistort(uv, K, dist)
        for i in range(2):
            e = np.zeros(2)
            e[i] = 1e-7
            fd = (
                og.project(np.column_stack([xy + e, np.ones(3)]), K, dist)[0]
                - og.project(np.column_stack([xy - e, np.ones(3)]), K, dist)[0]
            ) / 2e-7
            assert np.abs(fd - J[:, :, i]).max() < 1e-4
    # no ray, no scale
    assert np.isnan(og.local_scale([[1279.0, 0.0]], K, STRONG14)).all()


def test_to_depth_pixel_is_identity_for_raw_geometry_and_exact_for_pinhole():
    uv = _grid(16)
    raw = og.to_depth_pixel(uv, K, OAK14, K, OAK14)
    assert np.abs(raw - uv).max() < 1e-6
    # a pinhole-aligned depth: another K, no distortion — the ray, projected without the lens
    rng = np.random.default_rng(1)
    p = np.column_stack([rng.uniform(-1.5, 1.5, 500), rng.uniform(-1.0, 1.0, 500), np.ones(500)])
    p *= rng.uniform(0.3, 1.2, (500, 1))
    uv_c = og.project(p, K, OAK14)[0]
    K_d = np.array([[500.0, 0.0, 641.0], [0.0, 499.0, 401.0], [0.0, 0.0, 1.0]])
    want = (K_d @ (p / p[:, 2:3]).T).T[:, :2]
    got = og.to_depth_pixel(uv_c, K, OAK14, K_d, np.zeros(5))
    assert np.abs(got - want).max() < 1e-6


def test_pad_dist_and_project_behind_the_camera():
    for n in og.DIST_LENGTHS:
        d = og.pad_dist(np.arange(1.0, n + 1))
        assert d.shape == (14,) and d[:n].tolist() == list(range(1, n + 1)) and not d[n:].any()
    with pytest.raises(ValueError, match="4, 5, 8, 12 or 14"):
        og.pad_dist(np.zeros(6))
    uv, front = og.project([[0.1, 0.0, 0.5], [0.1, 0.0, -0.5], [0.0, 0.0, 0.0]], K, OAK14)
    assert front.tolist() == [True, False, False]
    assert np.isfinite(uv[0]).all() and np.isnan(uv[1:]).all()


# ---- up, stereo sigma


#: upper_body.torso_frame(SONIC_IDLE)["R"] (6 dp): the torso leans 7.876 deg at idle
R_IDLE = [
    [0.990804, 0.017993, 0.134105],
    [-0.014337, 0.9995, -0.028179],
    [-0.134545, 0.025997, 0.990566],
]


def _lean_deg(up) -> float:
    return math.degrees(math.acos(up[2] / np.linalg.norm(up)))


def test_up_in_torso():
    level = og.up_in_torso(R_IDLE, [1.0, 0.0, 0.0, 0.0])
    assert level == pytest.approx([-0.134545, 0.025997, 0.990566], abs=1e-6)
    assert _lean_deg(level) == pytest.approx(7.876, abs=0.01)
    # the pelvis pitched 3 deg forward (about +y: x toward -z): the torso leans 3 deg more
    h = math.radians(3.0) / 2
    pitched = og.up_in_torso(R_IDLE, [math.cos(h), 0.0, math.sin(h), 0.0])
    assert _lean_deg(pitched) == pytest.approx(10.83, abs=0.01)
    assert pitched == pytest.approx([-0.186215, 0.02502, 0.98219], abs=1e-5)
    # quat_wxyz_to_R: 90 deg about z takes x to y; an unnormalised quaternion is normalised
    assert og.quat_wxyz_to_R([2.0, 0.0, 0.0, 2.0]) @ [1.0, 0.0, 0.0] == pytest.approx([0, 1, 0])


def test_stereo_sigma_z():
    # gr00t's rectified mono fx 339.235 at 640 wide, B 75.04 mm, 0.2 px: 1.96 mm at 0.5 m
    assert og.stereo_sigma_z(0.5, 339.235, 0.07504) == pytest.approx(0.001964, abs=1e-6)
    assert og.stereo_sigma_z([0.3, 0.7], 339.235, 0.07504, 1.0) == pytest.approx(
        [0.3**2 / (339.235 * 0.07504), 0.7**2 / (339.235 * 0.07504)]
    )


# ---- a chip bag on a counter, through the OAK's own lens

TILT = math.radians(47.6)  # the stock D435 slot's pitch
UP = np.array([0.0, -math.cos(TILT), -math.sin(TILT)])  # the world's up in the optical frame
FWD = np.array([0.0, -math.sin(TILT), math.cos(TILT)])  # level forward
LEFT = np.array([-1.0, 0.0, 0.0])
CAM_H = 0.40  # the counter top, below the camera
# the bag: its front face 0.30 m ahead, centred 0.12 m to the right, 0.18 wide, 0.25 tall, 0.08
AHEAD, SIDE, BAG_W, BAG_H, BAG_T = 0.30, -0.12, 0.18, 0.25, 0.08


def _at(ahead: float, left: float, up: float) -> np.ndarray:
    return ahead * FWD + left * LEFT + up * UP


FACE_CENTRE = _at(AHEAD, SIDE, -CAM_H + BAG_H / 2)
FACE_BOTTOM = _at(AHEAD, SIDE, -CAM_H)
FACE_TOP = _at(AHEAD, SIDE, -CAM_H + BAG_H)


def _cast(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Depth z along z-normalised rays (the ray parameter is the depth) and whether the bag is
    what each ray hits first: the bag as a box (slabs), the counter as a plane."""
    comp = np.stack([rays @ FWD, rays @ LEFT, rays @ UP], axis=-1)
    lo = np.array([AHEAD, SIDE - BAG_W / 2, -CAM_H])
    hi = np.array([AHEAD + BAG_T, SIDE + BAG_W / 2, -CAM_H + BAG_H])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = lo / comp, hi / comp
        t_in = np.nanmax(np.minimum(t1, t2), axis=-1)
        t_out = np.nanmin(np.maximum(t1, t2), axis=-1)
        t_counter = np.where(comp[:, 2] < 0, -CAM_H / comp[:, 2], np.inf)
    hit = np.isfinite(t_in) & (t_in <= t_out) & (t_out > 0)
    t_bag = np.where(hit, t_in, np.inf)
    return np.minimum(t_bag, t_counter), hit & (t_bag <= t_counter)


def _depth_mm(z: np.ndarray, noise_m: float, rng) -> np.ndarray:
    zn = z + rng.normal(0.0, noise_m, z.shape)
    return np.where(np.isfinite(zn) & (zn < 5.0), np.round(zn * 1000.0), 0).astype("<u2")


@pytest.fixture(scope="module")
def scene():
    """The raw-aligned depth (the colour image's own grid and lens), and a pinhole-aligned one."""
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    z, bag = _cast(og.pixel_ray(uv, K, OAK14))
    K_d = np.array([[500.0, 0.0, 640.0], [0.0, 500.0, 400.0], [0.0, 0.0, 1.0]])
    rays_d = np.column_stack([(uv - K_d[:2, 2]) / np.diag(K_d)[:2], np.ones(len(uv))])
    z_d, _ = _cast(rays_d)
    rng = np.random.default_rng(0)
    return {
        "z": z.reshape(H, W),
        "bag": bag.reshape(H, W),
        "raw": _depth_mm(z.reshape(H, W), 0.001, rng),
        "pinhole": _depth_mm(z_d.reshape(H, W), 0.001, rng),
        "K_d": K_d,
    }


@pytest.mark.parametrize("geometry", ["raw", "pinhole"])
def test_stereo_point_on_a_synthetic_bag_within_2_mm(scene, geometry):
    uv = og.project(FACE_CENTRE, K, OAK14)[0]
    K_d, dist_d = (K, OAK14) if geometry == "raw" else (scene["K_d"], np.zeros(5))
    w = og.depth_window(scene[geometry], center_d=og.to_depth_pixel(uv, K, OAK14, K_d, dist_d)[0])
    assert w["n"] == 81 and w["valid_frac"] == 1.0 and not w["mixed"]
    p = w["z_m"] * og.pixel_ray(uv, K, OAK14)[0]
    assert np.linalg.norm(p - FACE_CENTRE) < 0.002  # measured 0.38 mm (1 mm depth noise)


def test_plane_base_plus_half_height_within_5_mm_when_the_bag_has_holes(scene):
    """Metallised film gives stereo nothing on the bag: the counter in a band under it, the
    bag's bottom and top pixels and `up` still place the middle of its front face."""
    rng = np.random.default_rng(3)
    depth = _depth_mm(scene["z"], 0.002, rng)
    depth[scene["bag"]] = 0
    depth[rng.uniform(size=depth.shape) < 0.3] = 0  # and a third of the counter is missing too
    vs, us = np.nonzero(scene["bag"])
    box = (us.min(), vs.min(), us.max(), vs.max())
    assert og.depth_window(depth, box_d=box)["valid_frac"] == 0.0
    # the band: the box's width, half its height, straight under it
    band_h = (box[3] - box[1]) // 2
    sub = depth[box[3] + 1 : box[3] + 1 + band_h, box[0] : box[2] + 1]
    bv, bu = np.nonzero(sub)
    uv = np.column_stack([bu + box[0], bv + box[3] + 1]).astype(float)
    pts = (sub[bv, bu] / 1000.0)[:, None] * og.pixel_ray(uv, K, OAK14)
    # the IMU's up, 0.5 deg off
    a = math.radians(0.5)
    up = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ UP
    plane = og.fit_plane(pts, up)
    assert plane is not None and plane["inlier_frac"] > 0.9
    assert plane["n"] @ UP > math.cos(math.radians(0.5)) and plane["d"] == pytest.approx(
        CAM_H, abs=0.002
    )
    ray_b = og.pixel_ray(og.project(FACE_BOTTOM, K, OAK14)[0], K, OAK14)[0]
    ray_t = og.pixel_ray(og.project(FACE_TOP, K, OAK14)[0], K, OAK14)[0]
    b = og.box_on_plane(ray_b, ray_t, plane["n"], plane["d"], up)
    assert np.linalg.norm(b["grasp"] - FACE_CENTRE) < 0.005
    assert np.linalg.norm(b["base"] - FACE_BOTTOM) < 0.005
    assert b["height_m"] == pytest.approx(BAG_H, abs=0.005)
    assert b["top_miss_m"] < 0.005 and 30.0 < b["grazing_deg"] < 70.0
    # deterministic: the same points and seed give the same plane
    again = og.fit_plane(pts, up)
    assert again["d"] == plane["d"] and (again["n"] == plane["n"]).all()


def test_edge_window_is_flagged_mixed(scene):
    """A 9x9 window at the bag's right edge sees the bag (0.41 m) and the counter behind it
    (0.59 m). Its median follows the centre pixel's surface; `mixed` says the other one is a
    pixel of pointing error away."""
    depth = scene["raw"]
    uv = og.project(FACE_CENTRE, K, OAK14)[0][0]
    row = int(round(uv[1]))
    edge = int(np.nonzero(scene["bag"][row])[0].max())  # the bag's last column on that row
    centre = og.depth_window(depth, center_d=uv)
    assert not centre["mixed"] and centre["spread_m"] < 0.005
    on_bag = og.depth_window(depth, center_d=(edge, row))
    beyond = og.depth_window(depth, center_d=(edge + 1, row))
    for w in (on_bag, beyond):
        assert w["mixed"] and w["spread_m"] > 0.015, w
    assert on_bag["z_m"] == pytest.approx(0.405, abs=0.005)
    assert beyond["z_m"] > 0.55
    # 3 px inside either surface is clean again
    assert not og.depth_window(depth, center_d=(edge - 3, row))["mixed"]
    assert not og.depth_window(depth, center_d=(edge + 4, row))["mixed"]
    # why the spread is an IQR: 1.4826 x MAD of the same straddling window stays under 15 mm
    u0, v0, u1, v1 = beyond["window"]
    z = depth[v0 : v1 + 1, u0 : u1 + 1] / 1000.0
    assert 1.4826 * np.median(np.abs(z - np.median(z))) < 0.015


def test_depth_window_edges_and_refusals():
    depth = np.full((40, 60), 500, dtype="<u2")
    depth[:, :3] = 0
    w = og.depth_window(depth, center_d=(0.2, 0.4))  # the corner clips the window to 5x5
    assert w["window"] == (0, 0, 4, 4) and w["n"] == 10 and w["valid_frac"] == pytest.approx(0.4)
    assert w["z_m"] == 0.5 and w["spread_m"] == 0.0
    w = og.depth_window(depth, box_d=(10, 10, 30, 20))  # the central 40 %: 20 +- 4, 15 +- 2
    assert w["window"] == (16, 13, 24, 17) and w["n"] == 45
    assert og.depth_window(depth, center_d=(float("nan"), 3))["n"] == 0
    assert og.depth_window(depth, center_d=(500, 500))["window"] is None
    too_near = og.depth_window(np.full((9, 9), 100, dtype="<u2"), center_d=(4, 4))
    assert too_near["n"] == 0 and math.isnan(too_near["z_m"]) and not too_near["mixed"]
    with pytest.raises(ValueError, match="exactly one"):
        og.depth_window(depth)


def test_plane_and_ray_degenerate_cases():
    # a wall is no counter: every candidate is tilted 90 deg from up
    rng = np.random.default_rng(0)
    wall = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), np.full(200, 2.0)])
    assert og.fit_plane(wall, [0.0, -1.0, 0.0]) is None
    assert og.fit_plane(wall[:2], [0.0, 0.0, -1.0]) is None
    # parallel and behind
    assert og.ray_plane([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], -0.5) is None
    assert og.ray_plane([0.0, -1.0, 1.0], [0.0, 1.0, 0.0], -0.5) is None
    hit = og.ray_plane([0.0, 1.0, 1.0], [0.0, -1.0, 0.0], 0.5)
    assert hit["t"] == pytest.approx(0.5) and hit["grazing_deg"] == pytest.approx(45.0)
    assert (
        og.box_on_plane([0.0, -1.0, 1.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], 0.5, [0, -1, 0])
        is None
    )
    # a non-unit normal is the same plane: 2 * (-y) + 1 = 0 is y = 0.5, not y = 1 (the plane a
    # counter height and `up` give need not arrive normalised)
    scaled = og.ray_plane([0.0, 1.0, 1.0], [0.0, -2.0, 0.0], 1.0)
    assert scaled["t"] == pytest.approx(0.5) and scaled["point"] == pytest.approx([0, 0.5, 0.5])
    assert scaled["grazing_deg"] == pytest.approx(45.0)
    b = og.box_on_plane([0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, -3.0, 0.0], 1.5, [0, -1, 0])
    assert b["base"] == pytest.approx([0.0, 0.5, 0.5]) and b["height_m"] == pytest.approx(0.5)
    # a top ray passing below the base (the two pixels swapped, or not one box): no box, rather
    # than a grasp point 12.5 cm under the counter
    assert (
        og.box_on_plane([0.0, 1.0, 1.0], [0.0, 1.5, 1.0], [0.0, -1.0, 0.0], 0.5, [0, -1, 0]) is None
    )
    assert og.ray_plane([0.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1.0) is None  # no normal, no plane
    assert og.ray_plane([0.0, 1.0, 1.0], [0.0, -1.0, 0.0], float("nan")) is None


def test_a_bad_up_refuses_instead_of_passing_the_level_test():
    """An `up` that is NaN or zero must not pass as level. The body wire's quat_wxyz is all zeros before the IMU's first packet and empty without
    an IMU, so the quaternion itself is refused, not normalised into NaN."""
    rng = np.random.default_rng(0)
    wall = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), np.full(200, 2.0)])
    nan = float("nan")
    for q in ([0.0, 0.0, 0.0, 0.0], [], [1.0, 0.0, 0.0], [nan, 0.0, 0.0, 0.0], [1e-12, 0, 0, 0]):
        with pytest.raises(ValueError, match="not a rotation quaternion"):
            og.quat_wxyz_to_R(q)
        with pytest.raises(ValueError):
            og.up_in_torso(np.eye(3), q)
    for up in ([nan, nan, nan], [0.0, 0.0, 0.0], [0.0, -1.0, nan], [0.0, -np.inf, 0.0], [0, 1]):
        assert og.fit_plane(wall, up) is None
        assert og.box_on_plane([0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], 0.5, up) is None
    # the good up still sees the counter, and a top pixel with no ray (a NaN row) is no box
    floor = np.column_stack([rng.uniform(-1, 1, 200), np.full(200, 0.5), rng.uniform(0.5, 2, 200)])
    assert og.fit_plane(floor, [0.0, -1.0, 0.0])["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
    b = og.box_on_plane([0.0, 1.0, 1.0], [nan, nan, nan], [0.0, -1.0, 0.0], 0.5, [0, -1, 0])
    assert b is None


# ---- how sure the point is


def _rodrigues(w) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = og._skew(np.asarray(w) / th)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * k @ k


def test_sigma_covers_the_error_in_about_68_percent():
    """500 seeded trials of pointing, stereo and calibration error at the reach target
    (899, 296): the covariance is right when about 68.3 % land inside d^2 <= 3.53 (chi-square
    with 3 degrees of freedom). Too small a sigma covers less, too large more."""
    R_tc = np.array(  # the stock D435 slot, 47.6 deg down, as T_torso<-optical
        [
            [0.0, -math.sin(TILT), math.cos(TILT)],
            [-1.0, 0.0, 0.0],
            [0.0, -math.cos(TILT), -math.sin(TILT)],
        ]
    )
    t_tc = np.array([0.057624, 0.01753, 0.42987])
    target = np.array([0.3919, -0.1896, 0.1728])  # torso_link
    p_cam = R_tc.T @ (target - t_tc)
    uv0 = og.project(p_cam, K, OAK14)[0][0]
    assert uv0 == pytest.approx([899.2, 296.2], abs=0.1)
    sig_px, sig_z = 1.0, 0.003
    pos_std, rot_std = np.array([0.002, 0.002, 0.003]), np.radians([0.3, 0.3, 0.3])
    rng = np.random.default_rng(0)
    d2 = []
    for _ in range(500):
        # the calibration the tool believes differs from the camera's true pose
        R_est = _rodrigues(rng.normal(0.0, rot_std)) @ R_tc
        t_est = t_tc + rng.normal(0.0, pos_std)
        uv = uv0 + rng.normal(0.0, sig_px, 2)
        z = p_cam[2] + rng.normal(0.0, sig_z)
        ray = og.pixel_ray(uv, K, OAK14)[0]
        p = R_est @ (z * ray) + t_est
        C = og.cov_torso(
            og.cov_cam(ray[:2], z, sig_z, sig_px, og.local_jacobian(uv, K, OAK14)[0]),
            R_est,
            p - t_est,
            pos_std,
            rot_std,
        )
        e = p - target
        d2.append(float(e @ np.linalg.solve(C, e)))
    frac = float(np.mean(np.array(d2) <= 3.53))
    assert 0.62 <= frac <= 0.75, frac  # measured 0.652


def test_lateral_sigma_is_the_local_jacobian_not_fx():
    """The test above is dominated by the calibration term: with diag(fx, fy) in place of the
    local Jacobian it still covers 0.646. Here pointing error alone, at a
    fixed depth, isolates cov_cam's lateral block: it is z^2 sigma^2 D D^T for D the derivative
    of the pixel's ray (finite differences), and it covers 68 % in 2 degrees of freedom where fx
    covers 56 % (the reach pixel's scale is 520.5 x 442.0 px, not 567)."""
    uv0, z, sig_px = np.array([899.0, 296.0]), 0.47, 1.0
    ray0 = og.pixel_ray([uv0], K, OAK14)[0]
    C = og.cov_cam(ray0[:2], z, 0.0, sig_px, og.local_jacobian([uv0], K, OAK14)[0])
    assert not C[2].any() and not C[:, 2].any()  # no depth error: nothing along z
    D = np.zeros((2, 2))
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1e-3
        D[:, i] = (
            og.pixel_ray([uv0 + e], K, OAK14)[0][:2] - og.pixel_ray([uv0 - e], K, OAK14)[0][:2]
        ) / 2e-3
    want = z**2 * sig_px**2 * D @ D.T
    assert np.abs(C[:2, :2] - want).max() < 1e-6 * np.abs(want).max()  # measured 8.9e-11
    C_fx = og.cov_cam(ray0[:2], z, 0.0, sig_px, np.diag([K[0, 0], K[1, 1]]))
    rng = np.random.default_rng(0)
    e = z * og.pixel_ray(uv0 + rng.normal(0.0, sig_px, (2000, 2)), K, OAK14)[:, :2] - z * ray0[:2]
    chi2_2dof = -2.0 * math.log(1.0 - 0.6827)  # 2.296

    def cover(cov) -> float:
        return float(
            np.mean(np.einsum("ni,ij,nj->n", e, np.linalg.inv(cov[:2, :2]), e) <= chi2_2dof)
        )

    assert 0.65 <= cover(C) <= 0.72, cover(C)  # measured 0.683 (seeds 0-5: 0.678-0.691)
    assert cover(C_fx) < 0.60, cover(C_fx)  # measured 0.556: fx claims too small a sigma here


# ---- the import rule


@pytest.mark.parametrize("module", ["capra.sensors.oak_geometry", "capra.sensors.head_oak_calib"])
def test_numpy_only(module):
    """The jailed agent imports these through PYTHONPATH alone (scripts/coding_agent/harness.py:197):
    importing them must need none of cv2, scipy, PIL or mujoco."""
    if not (REPO / (module.replace(".", "/") + ".py")).exists():
        pytest.skip(f"{module} is not written yet")
    code = (
        "import sys\n"
        "for m in ('cv2', 'scipy', 'PIL', 'mujoco'):\n"
        "    sys.modules[m] = None\n"
        f"import {module}\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
