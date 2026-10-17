"""backends/g1_real/grasp/points.py: mask -> 3D points, footprint, pose and cloud in torso_link.

Pure geometry, no torch: a desk plane with a flat bar and a tall box on it is ray-cast into a
depth image through three lenses — a pinhole, the OAK-D-W's radial model (asena.sensors.oak), and
the recorded look's own K and 14 coefficients when data/grasp/recorded/ is on this machine — and
the module has to give back what was put in. The recorded looks, when present, also pin the desk
plane to the numbers of the first grasp heuristic."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from asena.sensors.oak import OAK_DIST  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/grasp"))
import points as pt  # noqa: E402

LOOKS = REPO / "data/grasp/recorded"
HAVE_LOOKS = (LOOKS / "viz_calib.json").exists() and (LOOKS / "looks/t3_depth.zip").exists()
needs_looks = pytest.mark.skipif(not HAVE_LOOKS, reason="data/grasp/recorded is git-excluded")

W, H = 1280, 800
ROI = (300, 1000, 250, 700)  # u0, u1, v0, v1: where the scene is rendered (0 = no depth elsewhere)
K_PIN = np.array([[563.4, 0.0, 643.6], [0.0, 563.2, 390.5], [0.0, 0.0, 1.0]])
# the head OAK as installed, rounded: 47 degrees down, 0.42 m above the torso origin
T_CAM = np.array(
    [
        [0.0, -0.68, 0.7332, 0.074],
        [-1.0, 0.0, 0.0, -0.001],
        [0.0, -0.7332, -0.68, 0.42],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
T_CAM[:3, :3] = np.linalg.qr(T_CAM[:3, :3])[0] * np.sign(np.diag(np.linalg.qr(T_CAM[:3, :3])[1]))
WAIST = (0.011, 0.032, 0.137)  # yaw, roll, pitch: what the waist held in the looks
RPY = (0.009, -0.045, 0.14)
BAR = {"centre": (0.36, -0.03), "yaw_deg": 168.0, "size": (0.113, 0.037, 0.020)}
CUP = {"centre": (0.43, 0.14), "yaw_deg": 30.0, "size": (0.08, 0.07, 0.12)}


def lenses():
    out = {"pinhole": (K_PIN, np.zeros(14)), "oak": (K_PIN, np.r_[OAK_DIST, np.zeros(6)])}
    if HAVE_LOOKS:
        look = pt.load_look(LOOKS / "looks/t3")
        out["look"] = (look["K"], look["dist"])
    return out


def true_plane():
    n = pt.gravity_up(WAIST, RPY) + np.array(pt.TILT_OFFSET)
    return n / np.linalg.norm(n), np.array([0.40, 0.0, 0.005])


def box_frame(spec, n, c):
    """(base centre, long axis, short axis) of a box standing on the plane; its centre is given
    as torso x and y."""
    e1, e2 = pt._basis(n)
    x, y = spec["centre"]
    base = np.array([x, y, c[2] - (n[0] * (x - c[0]) + n[1] * (y - c[1])) / n[2]])
    yaw = math.radians(spec["yaw_deg"])
    a1 = math.cos(yaw) * e1 + math.sin(yaw) * e2
    return base, a1, np.cross(n, a1)


def render(K, dist, T, n, c, boxes, roi=ROI):
    """Ray-cast the plane and the boxes: (depth_m (H, W) in whole millimetres like the sensor,
    label (H, W): 0 nothing, 1 the plane, 2.. the boxes)."""
    u0, u1, v0, v1 = roi
    vv, uu = np.mgrid[v0:v1, u0:u1]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(float)
    rays, o = pt.rays_torso(uv, K, dist, T)
    z = ((c - o) @ n) / (rays @ n)
    label = np.where(np.isfinite(z) & (z > 0), 1, 0)
    z = np.where(label == 1, z, np.inf)
    for k, spec in enumerate(boxes):
        base, a1, a2 = box_frame(spec, n, c)
        L, Wd, hgt = spec["size"]
        A = np.stack([a1, a2, n])
        o_b, r_b = A @ (o - base), rays @ A.T
        lo, hi = np.array([-L / 2, -Wd / 2, 0.0]), np.array([L / 2, Wd / 2, hgt])
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (lo - o_b) / r_b, (hi - o_b) / r_b
        enter = np.minimum(t0, t1).max(axis=1)
        leave = np.maximum(t0, t1).min(axis=1)
        hit = (enter <= leave) & (enter > 0) & (enter < z)
        z = np.where(hit, enter, z)
        label = np.where(hit, k + 2, label)
    depth = np.zeros((H, W))
    lab = np.zeros((H, W), dtype=np.uint8)
    depth[v0:v1, u0:u1] = np.where(np.isfinite(z), np.round(z * 1000.0) / 1000.0, 0.0).reshape(
        v1 - v0, u1 - u0
    )
    lab[v0:v1, u0:u1] = label.reshape(v1 - v0, u1 - u0)
    return depth, lab


@pytest.fixture(scope="module", params=sorted(lenses()))
def scene(request):
    K, dist = lenses()[request.param]
    n, c = true_plane()
    depth, lab = render(K, dist, T_CAM, n, c, [BAR, CUP])
    return {
        "K": K,
        "dist": dist,
        "n": n,
        "c": c,
        "depth": depth,
        "bar": lab == 2,
        "cup": lab == 3,
        "cam": (depth, K, dist, T_CAM),
        "lens": request.param,
    }


def truth(spec, n, c):
    base, a1, a2 = box_frame(spec, n, c)
    return {
        "base": base,
        "a1": a1,
        "top": base + n * spec["size"][2],
        "centroid": base + n * spec["size"][2] / 2,
    }


def angle_deg(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


# ---- frames ---------------------------------------------------------------------------------


def test_waist_rotation_is_yaw_roll_pitch_and_gravity_follows_the_imu():
    assert pt.waist_R((0, 0, 0)) == pytest.approx(np.eye(3))
    R = pt.waist_R((0.3, -0.1, 0.2))
    assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12) and np.linalg.det(R) == pytest.approx(1)
    # pitch alone leans the chest forward: the world's up tips back (-x) in the torso frame
    up = pt.gravity_up((0.0, 0.0, 0.2))
    assert up == pytest.approx([-math.sin(0.2), 0.0, math.cos(0.2)])
    # a pelvis pitched forward adds to it; its yaw changes nothing
    assert pt.gravity_up((0, 0, 0.2), (0, 0.1, 0)) == pytest.approx(
        [-math.sin(0.3), 0, math.cos(0.3)]
    )
    assert pt.gravity_up(WAIST, RPY) == pytest.approx(pt.gravity_up(WAIST, (RPY[0], RPY[1], 2.5)))
    # roll: a pelvis rolled to its right (+roll about x) sees up toward its left (+y)
    assert pt.gravity_up((0, 0, 0), (0.1, 0, 0)) == pytest.approx([0, math.sin(0.1), math.cos(0.1)])


def test_waist_rotation_matches_the_platform_model():
    pytest.importorskip("mujoco")
    from asena.device import upper_body as ub

    q17 = list(ub.NEUTRAL)
    q17[:3] = [0.21, -0.07, 0.15]
    try:
        R = np.array(ub.torso_frame(q17)["R"])
    except Exception as exc:  # noqa: BLE001 — Menagerie's model is not on this machine
        pytest.skip(f"the platform model is not available: {exc}")
    assert pt.waist_R(q17[:3]) == pytest.approx(R, abs=2e-6)


def test_pixels_meet_the_plane_where_the_points_were(scene):
    n, c = scene["n"], scene["c"]
    e1, e2 = pt._basis(n)
    P = np.array(
        [c + a * e1 + b * e2 + 0.02 * n for a in (-0.08, 0.0, 0.1) for b in (-0.2, 0.0, 0.15)]
    )
    uv = pt.project(P, scene["K"], scene["dist"], T_CAM)
    back = pt.on_plane(uv, scene["K"], scene["dist"], T_CAM, (n, c), lift=0.02)
    assert back == pytest.approx(P, abs=1e-6)
    # the same pixels on the desk itself land further from the camera, by the ray's run
    desk = pt.on_plane(uv, scene["K"], scene["dist"], T_CAM, {"n": n, "d": -float(n @ c)})
    assert ((desk - c) @ n) == pytest.approx(0.0, abs=1e-9)
    assert (
        np.linalg.norm(desk - T_CAM[:3, 3], axis=1) > np.linalg.norm(P - T_CAM[:3, 3], axis=1)
    ).all()


# ---- the desk plane -------------------------------------------------------------------------


def test_desk_plane_tilt_is_gravity_plus_the_offset_and_height_is_the_stereo(scene):
    n, c = scene["n"], scene["c"]
    plane = pt.desk_plane(*scene["cam"], WAIST, RPY, near=scene["bar"])
    assert plane["n"] == pytest.approx(n, abs=1e-12)  # no stereo in the tilt
    assert plane["up"] == pytest.approx(pt.gravity_up(WAIST, RPY))
    at = truth(BAR, n, c)["base"]
    assert float((at - plane["c"]) @ plane["n"]) == pytest.approx(0.0, abs=0.0007)  # mm-quantised
    assert plane["n_near"] >= pt.NEAR_MIN_POINTS and plane["stereo"]["rms_mm"] < 0.5
    assert angle_deg(plane["stereo"]["n"], n) < 0.1 and plane["tilt_vs_stereo_deg"] < 0.1
    assert plane["local_mm"] == pytest.approx(0.0, abs=0.7) and plane["warn"] is None
    assert plane["anchor"] == pytest.approx(at + n * 0.0, abs=0.03)
    # a pixel and a torso point name the same spot
    by_px = pt.desk_plane(
        *scene["cam"], WAIST, RPY, near=pt.project(at, scene["K"], scene["dist"], T_CAM)[0]
    )
    by_pt = pt.desk_plane(*scene["cam"], WAIST, RPY, near=at)
    assert by_px["c"] == pytest.approx(by_pt["c"], abs=1e-6)
    # deterministic
    again = pt.desk_plane(*scene["cam"], WAIST, RPY, near=scene["bar"])
    assert again["c"] == pytest.approx(plane["c"], abs=0) and again["n_near"] == plane["n_near"]


def test_desk_plane_keeps_the_numbers_of_2026_10_02():
    assert pt.TILT_OFFSET == (-0.019, -0.007, 0.0)
    assert (pt.NEAR_RADIUS_M, pt.NEAR_MIN_POINTS) == (0.25, 150)
    assert (pt.STEREO_STEP, pt.STEREO_ITERS, pt.STEREO_MIN_POINTS) == (4, 600, 500)
    assert pt.STEREO_THRESH_M == (0.005, 0.004) and pt.STEREO_COS_MIN == 0.94
    assert pt.STEREO_X_M == (0.20, 0.70) and pt.STEREO_Y_M == 0.45 and pt.STEREO_Z_M == (0.25, 1.5)


def test_desk_plane_local_surface_is_reported_and_can_be_chosen(scene):
    # the stereo around the bar reads the desk 11 mm higher than the rest of it
    n, c = scene["n"], scene["c"]
    at = truth(BAR, n, c)["base"]
    depth = scene["depth"].copy()
    vv, uu = np.mgrid[ROI[2] : ROI[3] : 2, ROI[0] : ROI[1] : 2]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    P, keep = pt.depth_points(uv, *scene["cam"])
    close = np.linalg.norm((P - at)[:, :2], axis=1) < 0.16
    rows, cols = uv[keep][close][:, 1], uv[keep][close][:, 0]
    for dv in (0, 1):
        for du in (0, 1):
            depth[rows + dv, cols + du] -= 0.016 * np.sign(depth[rows + dv, cols + du])
    cam = (depth, scene["K"], scene["dist"], T_CAM)
    plane = pt.desk_plane(*cam, WAIST, RPY, near=scene["bar"])
    assert float((at - plane["c"]) @ plane["n"]) == pytest.approx(0.0, abs=0.002)  # the inliers
    assert 8.5 < plane["local_mm"] < 17.0 and "uncertain" in plane["warn"]
    local = pt.desk_plane(*cam, WAIST, RPY, near=scene["bar"], height="local")
    assert local["local_mm"] == 0.0 and local["inliers_mm"] == pytest.approx(-plane["local_mm"])
    assert float((local["c"] - plane["c"]) @ n) * 1000 == pytest.approx(plane["local_mm"], abs=1e-6)
    assert "within 12 cm" in local["source"]
    with pytest.raises(ValueError):
        pt.desk_plane(*cam, WAIST, RPY, near=scene["bar"], height="board")


def test_desk_plane_refuses_when_there_is_no_desk(scene):
    with pytest.raises(pt.PlaneError, match="no desk"):
        pt.desk_plane(np.zeros((H, W)), scene["K"], scene["dist"], T_CAM, WAIST, RPY)
    far = truth(BAR, scene["n"], scene["c"])["base"] + np.array([0.0, 3.0, 0.0])
    with pytest.raises(pt.PlaneError, match="within 25 cm"):
        pt.desk_plane(*scene["cam"], WAIST, RPY, near=far)
    with pytest.raises(ValueError):
        pt.desk_plane(*scene["cam"], WAIST, RPY, near=np.zeros((H, W), bool))


# ---- the object -----------------------------------------------------------------------------


def test_flat_object_is_positioned_from_its_outline_on_the_plane(scene):
    n, c = scene["n"], scene["c"]
    t = truth(BAR, n, c)
    L, Wd, hgt = BAR["size"]
    obj = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=hgt)
    assert obj["method"] == "plane" and obj["height_source"] == "given" and obj["depth_ok"]
    assert obj["height_depth_m"] == pytest.approx(hgt, abs=0.0015)  # noise-free stereo sees it
    assert np.linalg.norm(obj["centroid"] - t["centroid"]) < 0.0015
    assert np.linalg.norm(obj["top_centre"] - t["top"]) < 0.0015
    assert obj["extents"] == pytest.approx([L, Wd, hgt], abs=0.0025)
    assert angle_deg(obj["axes"][0], t["a1"]) < 1.0 and obj["axes"][0][0] <= 0
    assert obj["axes"][2] == pytest.approx(n) and np.linalg.det(obj["axes"]) == pytest.approx(1.0)
    assert np.linalg.norm(obj["near_end"] - (t["top"] + obj["axes"][0] * L / 2)) < 0.002
    assert obj["near_end"][0] < obj["far_end"][0]  # the near end is the one nearer the robot
    fp = obj["footprint"]
    assert np.abs((fp - c) @ n).max() < 1e-9  # on the plane
    assert obj["by_plane"]["area_m2"] == pytest.approx(L * Wd, rel=0.05)
    assert not any("not to be trusted" in s for s in obj["notes"])
    # every filtered depth point lies on the box
    A = np.stack([t["a1"], np.cross(n, t["a1"]), n])
    local = (obj["points"] - t["base"]) @ A.T
    assert (np.abs(local[:, 0]) < L / 2 + 0.002).all() and (
        np.abs(local[:, 1]) < Wd / 2 + 0.002
    ).all()
    assert (local[:, 2] > -0.002).all() and (local[:, 2] < hgt + 0.002).all()
    assert len(obj["points"]) == len(obj["points_uv"]) == obj["n_depth"]


def test_footprint_is_the_intersection_not_the_mask_on_one_plane(scene):
    """What the heuristic did (every mask pixel on the plane lifted to the top)
    stretches the object toward the camera by height x k; the mask on the desk stretches it away
    by the same. The intersection is the box."""
    n, c = scene["n"], scene["c"]
    L, Wd, hgt = BAR["size"]
    base = truth(BAR, n, c)["base"]
    right = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=hgt)["by_plane"]
    k = right["shift_per_height"]
    assert 0.3 < k < 0.9 and right["lifted"]
    on_desk = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=0.0)["by_plane"]
    assert on_desk["extents"][0] > right["extents"][0] + 0.5 * hgt * k * abs(right["axes"][0][0])
    away = (on_desk["base_centre"] - base)[0]
    assert away > 0.25 * hgt * k  # smeared AWAY from the camera (+x)
    vs, us = np.nonzero(scene["bar"])
    lifted = pt.on_plane(np.stack([us, vs], axis=1), scene["K"], scene["dist"], T_CAM, (n, c), hgt)
    toward = lifted[:, 0].min() - (base + n * hgt)[0] + L / 2 * abs(right["axes"][0][0])
    assert toward < -0.5 * hgt * k  # the heuristic's near end: too near by about height x k
    assert np.linalg.norm(right["base_centre"] - base) < 0.0015


def test_flat_object_without_a_height_says_how_far_off_it_can_be(scene):
    n, c = scene["n"], scene["c"]
    depth = scene["depth"].copy()
    depth[scene["bar"]] = 0.0  # the stereo found nothing on the wrapper
    cam = (depth, scene["K"], scene["dist"], T_CAM)
    obj = pt.mask_to_points(scene["bar"], *cam, (n, c))
    assert obj["method"] == "plane" and not obj["depth_ok"] and obj["n_depth"] == 0
    assert obj["height_m"] is None and obj["height_source"] is None
    assert obj["extents"][2] == 0.0 and "not enough valid depth" in obj["reason"]
    assert any("height unknown" in s for s in obj["notes"])
    known = pt.mask_to_points(scene["bar"], *cam, (n, c), height_m=BAR["size"][2])
    assert np.linalg.norm(known["centroid"] - truth(BAR, n, c)["centroid"]) < 0.0015
    with pytest.raises(ValueError, match="nothing positions"):
        pt.mask_to_points(scene["bar"], *cam, None)


def test_flat_object_height_from_depth_carries_its_warning(scene):
    n, c = scene["n"], scene["c"]
    obj = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c))
    assert obj["method"] == "plane" and obj["height_source"] == "depth"
    assert obj["height_m"] == pytest.approx(BAR["size"][2], abs=0.0015)
    assert any("not to be trusted" in s for s in obj["notes"])
    assert "flat" in obj["reason"]
    # a known height the stereo contradicts is said, not swallowed
    off = pt.mask_to_points(
        scene["bar"], *scene["cam"], (n, c - 0.012 * n), height_m=BAR["size"][2]
    )
    assert any("you gave a height" in s for s in off["notes"])


def test_tall_object_is_positioned_from_its_depth(scene):
    n, c = scene["n"], scene["c"]
    t = truth(CUP, n, c)
    L, Wd, hgt = CUP["size"]
    obj = pt.mask_to_points(scene["cup"], *scene["cam"], (n, c))
    assert obj["method"] == "depth" and "tall" in obj["reason"] and obj["height_source"] == "depth"
    assert obj["height_m"] == pytest.approx(hgt, abs=0.002)
    assert obj["valid_frac"] > 0.99 and obj["n_depth"] > 2000
    # its top is in view, so the points' shadow is the whole footprint — less the ERODE_PX rim
    # the depth is not read in and the 1 % trimmed at each end
    assert np.linalg.norm(obj["centroid"] - t["centroid"]) < 0.004
    assert (
        obj["extents"][:2] == pytest.approx([L, Wd], abs=0.008)
        and (obj["extents"][:2] < [L, Wd]).all()
    )
    assert obj["extents"][2] == pytest.approx(hgt, abs=0.002)
    assert any("VISIBLE surface" in s for s in obj["notes"])
    # the outline's fit, with the depth's height, agrees and is there to compare
    assert np.linalg.norm(obj["by_plane"]["centroid"] - t["centroid"]) < 0.003
    assert obj["by_plane"]["extents"] == pytest.approx([L, Wd, hgt], abs=0.004)
    forced = pt.mask_to_points(scene["cup"], *scene["cam"], (n, c), prefer="plane")
    assert forced["method"] == "plane" and forced["centroid"] == pytest.approx(
        obj["by_plane"]["centroid"]
    )
    with pytest.raises(ValueError):
        pt.mask_to_points(scene["cup"], *scene["cam"], (n, c), prefer="stereo")


def test_without_a_plane_the_points_speak_for_themselves(scene):
    obj = pt.mask_to_points(scene["cup"], *scene["cam"], None)
    assert obj["method"] == "depth" and obj["plane"] is None and obj["footprint"] is None
    assert obj["height_m"] is None and obj["by_plane"] is None
    t = truth(CUP, scene["n"], scene["c"])
    assert np.linalg.norm(obj["centroid"] - t["centroid"]) < 0.05  # on the object, not in the room
    assert np.linalg.det(obj["axes"]) == pytest.approx(1.0) and (obj["extents"] > 0.03).all()


def test_depth_points_drop_what_the_mask_drags_in(scene):
    n, c = scene["n"], scene["c"]
    grown = cv2.dilate(scene["bar"].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    depth = scene["depth"].copy()
    vs, us = np.nonzero(scene["bar"])
    stray = slice(0, len(us), 9)
    depth[vs[stray], us[stray]] += 0.25  # carpet seen past the desk's edge, through the mask
    obj = pt.mask_to_points(
        grown.astype(bool), depth, scene["K"], scene["dist"], T_CAM, (n, c), height_m=BAR["size"][2]
    )
    h = (obj["points"] - c) @ n
    assert h.min() > -pt.BELOW_M and h.max() < BAR["size"][2] + 0.002
    assert obj["n_depth"] > 1000


def test_largest_cluster_keeps_the_object():
    rng = np.random.default_rng(0)
    obj = rng.uniform(0, 0.05, size=(500, 3))
    stray = rng.uniform(0, 0.02, size=(40, 3)) + [0.3, 0, 0]
    keep = pt._largest_cluster(np.vstack([obj, stray]), 0.01)
    assert keep[:500].all() and not keep[500:].any()
    assert pt._largest_cluster(np.zeros((0, 3)), 0.01).shape == (0,)


def test_mask_errors_are_plain(scene):
    n, c = scene["n"], scene["c"]
    with pytest.raises(ValueError, match="empty"):
        pt.mask_to_points(np.zeros((H, W), bool), *scene["cam"], (n, c))
    with pytest.raises(ValueError, match="same image size"):
        pt.mask_to_points(np.ones((10, 10), bool), *scene["cam"], (n, c))
    with pytest.raises(ValueError, match="height_m"):
        pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=-0.01)


def test_a_depth_image_with_its_own_lens_is_read_through_it(scene):
    """The device says the depth's pixels need not be the colour frame's: a depth image rendered
    through a pinhole, with the mask from the colour lens, gives the same object."""
    if scene["lens"] == "pinhole":
        pytest.skip("the colour lens is the pinhole already")
    n, c = scene["n"], scene["c"]
    K_d, dist_d = K_PIN * [[0.98], [0.98], [1.0]], np.zeros(14)
    depth_d, _ = render(K_d, dist_d, T_CAM, n, c, [BAR, CUP])
    obj = pt.mask_to_points(
        scene["cup"],
        depth_d,
        scene["K"],
        scene["dist"],
        T_CAM,
        (n, c),
        K_depth=K_d,
        dist_depth=dist_d,
    )
    t = truth(CUP, n, c)
    assert obj["method"] == "depth" and obj["valid_frac"] > 0.97
    assert np.linalg.norm(obj["centroid"] - t["centroid"]) < 0.005
    # read as if aligned, the same depth image puts the object somewhere else
    wrong = pt.mask_to_points(scene["cup"], depth_d, scene["K"], scene["dist"], T_CAM, (n, c))
    assert np.linalg.norm(wrong["by_depth"]["centroid"] - t["centroid"]) > 0.005


# ---- clouds ---------------------------------------------------------------------------------


def test_flat_object_cloud_is_a_synthetic_prism_and_says_so(scene, tmp_path):
    n, c = scene["n"], scene["c"]
    t = truth(BAR, n, c)
    L, Wd, hgt = BAR["size"]
    obj = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=hgt)
    image = np.full((H, W, 3), 90, np.uint8)
    image[scene["bar"]] = (40, 200, 60)  # BGR
    cloud = pt.object_cloud(obj, 1500, image)
    assert cloud["synthetic"] and not cloud["partial"] and "SYNTHETIC" in cloud["source"]
    assert cloud["pc"].shape == (1500, 3) and cloud["pc"].dtype == np.float32
    assert cloud["pc_color"].shape == (1500, 3) and cloud["pc_color"].dtype == np.uint8
    assert sum(cloud["faces"].values()) == 1500 and set(cloud["faces"]) == {
        "top",
        "sides",
        "bottom",
    }
    A = np.stack([t["a1"], np.cross(n, t["a1"]), n])
    local = (cloud["pc"] - t["base"]) @ A.T
    assert (np.abs(local[:, 0]) < L / 2 + 0.003).all() and (
        np.abs(local[:, 1]) < Wd / 2 + 0.003
    ).all()
    assert local[:, 2].min() == pytest.approx(0.0, abs=1e-4) and local[:, 2].max() == pytest.approx(
        hgt, abs=1e-4
    )
    n_top = cloud["faces"]["top"]  # the faces come in order: top, sides, bottom
    assert local[:n_top, 2] == pytest.approx(hgt, abs=1e-4)
    assert local[-cloud["faces"]["bottom"] :, 2] == pytest.approx(0.0, abs=1e-4)
    # by area: the two faces alike, the sides as perimeter x height
    assert abs(cloud["faces"]["top"] - cloud["faces"]["bottom"]) <= 1
    assert cloud["faces"]["sides"] / cloud["faces"]["top"] == pytest.approx(
        2 * (L + Wd) * hgt / (L * Wd), rel=0.1
    )
    assert (
        cloud["pc_color"][: cloud["faces"]["top"]] == (60, 200, 40)
    ).mean() > 0.95  # RGB, as seen
    only_top = pt.object_cloud(obj, 300, faces=("top",))
    assert set(only_top["faces"]) == {"top"} and (only_top["pc_color"] == 128).all()
    # GraspGenX's per-object JSON: top-level pc and pc_color
    path = pt.save_cloud(tmp_path / "bar.json", cloud)
    doc = json.loads(path.read_text())
    assert np.array(doc["pc"]).shape == (1500, 3) and np.array(doc["pc_color"]).shape == (1500, 3)
    assert doc["synthetic"] is True and doc["frame"] == "torso_link"
    assert pt.save_cloud(tmp_path / "bar.ply", cloud).read_text().startswith("ply\n")
    # the npz is what graspgenx_tools/ggx_infer_npz.py takes: points, and the scene around it
    around = pt.scene_cloud(
        *scene["cam"], exclude=scene["bar"], centre=obj["centroid"], radius_m=0.2
    )
    z = np.load(pt.save_cloud(tmp_path / "bar.npz", cloud, scene=around))
    assert z["points"].shape == (1500, 3) and z["points"].dtype == np.float32
    assert (z["points"] == z["pc"]).all() and z["scene"].shape == around["pc"].shape
    assert json.loads(str(z["meta"]))["synthetic"] is True
    assert "scene" not in np.load(pt.save_cloud(tmp_path / "alone.npz", cloud)).files
    with pytest.raises(ValueError):
        pt.save_cloud(tmp_path / "bar.txt", cloud)


def test_cloud_of_a_flat_object_with_no_height_is_a_thin_slab_and_says_assumed(scene):
    n, c = scene["n"], scene["c"]
    depth = scene["depth"].copy()
    depth[scene["bar"]] = 0.0
    obj = pt.mask_to_points(scene["bar"], depth, scene["K"], scene["dist"], T_CAM, (n, c))
    cloud = pt.object_cloud(obj, 400)
    assert cloud["synthetic"] and "ASSUMED" in cloud["source"] and cloud["height_m"] == 0.005
    assert ((cloud["pc"] - c) @ n).max() == pytest.approx(0.005, abs=1e-4)


def test_tall_object_cloud_is_its_depth_points(scene):
    n, c = scene["n"], scene["c"]
    obj = pt.mask_to_points(scene["cup"], *scene["cam"], (n, c))
    cloud = pt.object_cloud(obj, 800)
    assert not cloud["synthetic"] and cloud["partial"] and len(cloud["pc"]) == 800
    have = {tuple(np.round(p, 5)) for p in obj["points"].astype(np.float32)}
    assert all(tuple(np.round(p, 5)) in have for p in cloud["pc"][::40])
    everything = pt.object_cloud(obj, 10**6)
    assert len(everything["pc"]) == obj["n_depth"]
    prism = pt.object_cloud(obj, 800, synthesize=True)
    assert prism["synthetic"] and prism["height_m"] == pytest.approx(CUP["size"][2], abs=0.002)


def test_scene_cloud_leaves_the_object_out(scene):
    n, c = scene["n"], scene["c"]
    at = truth(BAR, n, c)["base"]
    around = pt.scene_cloud(*scene["cam"], exclude=scene["bar"], centre=at, radius_m=0.08)
    h = (around["pc"] - c) @ n
    assert len(around["pc"]) > 500 and np.abs(h).max() < 0.001  # the desk only
    assert np.linalg.norm(around["pc"] - at, axis=1).max() < 0.08
    with_bar = pt.scene_cloud(*scene["cam"], centre=at, radius_m=0.08)
    assert ((with_bar["pc"] - c) @ n).max() > 0.015
    snapped = pt.scene_cloud(
        *scene["cam"], exclude=scene["bar"], centre=at, radius_m=0.08, plane=(n, c), snap_m=0.01
    )
    assert np.abs((snapped["pc"].astype(np.float64) - c) @ n).max() < 1e-6


def test_scene_cloud_puts_back_the_desk_the_object_hides_but_not_past_the_edge(scene):
    n, c = scene["n"], scene["c"]
    t = truth(BAR, n, c)
    L, Wd, hgt = BAR["size"]
    obj = pt.mask_to_points(scene["bar"], *scene["cam"], (n, c), height_m=hgt)
    kw = {
        "exclude": scene["bar"],
        "centre": obj["centroid"],
        "radius_m": 0.25,
        "plane": (n, c),
        "snap_m": 0.01,
    }
    bare = pt.scene_cloud(*scene["cam"], **kw)
    assert bare["n_under"] == 0 and bare["n_seen"] == len(bare["pc"])
    A = np.stack([t["a1"], np.cross(n, t["a1"])])
    inside = lambda P: (np.abs((P - t["base"]) @ A.T) < [L / 2 - 0.004, Wd / 2 - 0.004]).all(axis=1)  # noqa: E731
    assert not inside(bare["pc"]).any()  # nothing is seen under the bar
    full = pt.scene_cloud(*scene["cam"], under=obj, **kw)
    under = full["pc"][full["n_seen"] :].astype(np.float64)
    assert full["n_seen"] == bare["n_seen"] and full["n_under"] == len(under) > 150
    assert np.abs((under - c) @ n).max() < 1e-6 and inside(under).sum() > 100
    assert (np.abs((under - t["base"]) @ A.T) < [L / 2 + 0.016, Wd / 2 + 0.016]).all()
    # the desk ends under the bar: nearer the robot than x_edge is carpet, half a metre down
    x_edge = t["base"][0] - 0.02
    depth = scene["depth"].copy()
    vs, us = np.nonzero((depth > 0) & ~scene["bar"] & ~scene["cup"])
    on_desk = pt.on_plane(np.stack([us, vs], axis=1), scene["K"], scene["dist"], T_CAM, (n, c))
    gone = on_desk[:, 0] < x_edge
    depth[vs[gone], us[gone]] += 0.5
    cam = (depth, scene["K"], scene["dist"], T_CAM)
    edge = pt.scene_cloud(*cam, under=obj, **kw)
    under = edge["pc"][edge["n_seen"] :]
    assert len(under) > 50 and under[:, 0].min() > x_edge - 0.008  # air under the overhang
    assert under[:, 0].max() > t["base"][0] + 0.03  # and desk under the rest of the bar


# ---- the recorded looks (git-excluded: these run only where the data is) ----------------------


@needs_looks
def test_load_look_reads_the_device_files():
    look = pt.load_look(LOOKS / "looks/t3")
    assert look["image_bgr"].shape == (H, W, 3) and look["depth_m"].shape == (H, W)
    assert look["K"].shape == (3, 3) and look["dist"].shape == (14,) and look["geometry"] == "raw"
    assert len(look["waist"]) == 3 and len(look["rpy"]) == 3 and look["obs"] is not None
    assert 0.2 < np.median(look["depth_m"][look["depth_m"] > 0]) < 3.0
    assert pt.load_calib(LOOKS / "viz_calib.json").shape == (4, 4)
    # no _frame.json in the recorded looks: the body sample's time against the depth
    # frame's own capture time
    assert look["frame"] is None and look["body_gap_s"] == pytest.approx(0.335, abs=0.001)


@needs_looks
def test_every_recorded_look_pairs_its_body_sample_with_its_frame():
    """The looks were pinned frames with the body read right after: 0.34-0.57 s
    apart, inside the second grasp_plan.py allows."""
    gaps = {}
    for body in sorted((LOOKS / "looks").glob("*_body.json")):
        prefix = str(body)[: -len("_body.json")]
        gaps[Path(prefix).name] = pt.load_look(prefix)["body_gap_s"]
    assert len(gaps) >= 7 and all(0.3 < g < 0.6 for g in gaps.values()), gaps


@needs_looks
@pytest.mark.parametrize("prefix", ["t3", "s4", "s9", "t2"])
def test_desk_plane_reproduces_the_first_heuristic(prefix):
    """The first grasp heuristic wrote n_t and c_t into <prefix>_obs.json; the port gives the same
    plane."""
    look = pt.load_look(LOOKS / "looks" / prefix)
    T = pt.load_calib(LOOKS / "viz_calib.json")
    obs = look["obs"]
    at = np.array(obs["bar_centre"])
    plane = pt.desk_plane(
        look["depth_m"], look["K"], look["dist"], T, look["waist"], look["rpy"], near=at
    )
    n_o, c_o = np.array(obs["n_t"]), np.array(obs["c_t"])
    assert math.degrees(math.acos(min(1.0, float(plane["n"] @ n_o)))) < 0.01
    assert abs(float((at - plane["c"]) @ plane["n"] - (at - c_o) @ n_o)) < 0.002
