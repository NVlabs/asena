""": point_to_3d, where a pixel of a pinned head-camera frame is in torso_link.

A synthetic scene stands in for the robot: a bag standing on a counter, built in torso_link, seen
through the OAK-D-W's own 14-coefficient lens from the calibration's pose (the stock slot, in a
calibration file written to tmp), its depth rendered through the depth frame's OWN lens (K_D, raw;
or a pinhole grid), with the body at SONIC_IDLE and the pelvis level. Every answer is checked
against the scene's true point: the stereo point, the counter plane from the stereo depth when the
bag's own depth is holed, and the counter at a height the caller gives. A box answers the middle
of the object's front face by every method.

The refusals come in a fixed order, each named: no calibration, a frame not pinned (unknown,
expired, from before a restart), a calibration not solved in this frame's image, no body sample
at the frame, no fresh body sample now, a body that moved, and no depth without a counter height.
An unknown depth lens is refused by name, never guessed, and an IMU quaternion that is no rotation
refuses the plane methods instead of crashing them. Freshness is by capture time alone: a newest
body sample without one, or stamped in the future, is refused by name.

The budget verdict is never "within" for a MIXED window (two surfaces in it, the gap in its sigma)
and never "within" when the depth frame did not carry its stereo noise figures (unknown then).

The sigma is checked the only way that means anything: over 1000 seeded trials of pointing,
stereo and calibration error, about 68 % of the errors fall inside the 1-sigma ellipsoid; and the
pointing term alone is the lens's local Jacobian at the pixel, not fx.

MuJoCo is needed only where the up or the body frame is (upper_body.torso_frame): the plane
methods, a stereo box's height and the body-frame copy. The stereo point and every refusal run
without it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import head_view as hv  # noqa: E402
from capra.device import tools as tl  # noqa: E402
from capra.device.upper_body import SONIC_IDLE, UB_FROM_BODY  # noqa: E402
from capra.sensors import head_oak_calib as hoc  # noqa: E402
from capra.sensors import oak_geometry as og  # noqa: E402
from capra.sensors.oak import OAK_DIST  # noqa: E402

needs_model = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="the up and the body frame need upper_body.torso_frame (run with --with mujoco)",
)

W, H = 1280, 800
K = np.array([[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]])
OAK14 = og.pad_dist(OAK_DIST)
#: the depth's own lens (WIRE.md: the depth meta carries its K and dist): never assumed the colour's
K_D = np.array([[566.9, 0.0, 640.1], [0.0, 566.8, 388.0], [0.0, 0.0, 1.0]])
DEVICE = "1844301011D5F12E00"
RUN, RUN2 = "3fa9c2d1", "77aa0b12"
#: the stock D435 slot as T_torso<-optical (tests/test_head_oak_calib.py)
T_STOCK = np.array(
    [
        [0.0, -0.738455, 0.674302, 0.057624],
        [-1.0, 0.0, 0.0, 0.01753],
        [0.0, -0.674302, -0.738455, 0.42987],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
R_TC, T_CAM = T_STOCK[:3, :3], T_STOCK[:3, 3]
#: upper_body.torso_frame(SONIC_IDLE) (tests/test_oak_geometry.py): 7.9° of lean at idle
R_IDLE = np.array(
    [
        [0.990804, 0.017993, 0.134105],
        [-0.014337, 0.9995, -0.028179],
        [-0.134545, 0.025997, 0.990566],
    ]
)
POS_IDLE = np.array([-0.004, 0.0001, 0.8359])
#: the stereo unit as the depth meta describes it (fake unit's numbers, WIRE.md)
FX_MONO, BASELINE = 283.5, 0.0751

# ---- the scene, in torso_link: a counter 0.85 m above the soles, a bag standing on it

UP_T = og.up_in_torso(R_IDLE, [1.0, 0.0, 0.0, 0.0])  # the world's up, the pelvis level
FWD_T = np.array([1.0, 0.0, 0.0]) - UP_T[0] * UP_T  # level forward
FWD_T /= np.linalg.norm(FWD_T)
LEFT_T = np.cross(UP_T, FWD_T)
COUNTER_H = 0.85
H_T0 = float(POS_IDLE[2])  # the torso origin above the soles, the pelvis level
CAM_ABOVE = H_T0 + float(UP_T @ T_CAM) - COUNTER_H  # the camera above the counter: 0.404 m
N0 = T_CAM - CAM_ABOVE * UP_T  # the counter straight under the camera
# the bag's front face 0.30 m ahead, 0.12 m to the right: 0.18 wide, 0.25 tall, 0.03 deep
AHEAD, SIDE, BAG_W, BAG_H, BAG_T = 0.30, -0.12, 0.18, 0.25, 0.03
FB = N0 + AHEAD * FWD_T + SIDE * LEFT_T  # the front face's bottom centre
FT = FB + BAG_H * UP_T
FC = FB + BAG_H / 2.0 * UP_T  # the middle of the front face: the grasp target
ON_COUNTER = N0 + 0.22 * FWD_T + SIDE * LEFT_T  # a spot on the counter in front of the bag


def _pix(p_t) -> np.ndarray:
    """A torso point's pixel through the calibration's pose and the lens."""
    return og.project((np.asarray(p_t) - T_CAM) @ R_TC, K, OAK14)[0][0]


def _cast(rays_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera depth (z) along z-normalised camera rays, and whether the bag is hit first: the bag a
    box (slabs), the counter a plane, both in (forward, left, up) about N0."""
    d = rays_c @ R_TC.T
    comp = np.stack([d @ FWD_T, d @ LEFT_T, d @ UP_T], axis=-1)
    o = np.array([0.0, 0.0, CAM_ABOVE])
    lo = np.array([AHEAD, SIDE - BAG_W / 2, 0.0]) - o
    hi = np.array([AHEAD + BAG_T, SIDE + BAG_W / 2, BAG_H]) - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = lo / comp, hi / comp
        t_in = np.nanmax(np.minimum(t1, t2), axis=-1)
        t_out = np.nanmin(np.maximum(t1, t2), axis=-1)
        t_counter = np.where(comp[:, 2] < 0, -CAM_ABOVE / comp[:, 2], np.inf)
    hit = np.isfinite(t_in) & (t_in <= t_out) & (t_out > 0)
    t_bag = np.where(hit, t_in, np.inf)
    return np.minimum(t_bag, t_counter), hit & (t_bag <= t_counter)


def _depth_mm(z: np.ndarray, noise_m: float = 0.0, seed: int = 0) -> np.ndarray:
    zn = z + np.random.default_rng(seed).normal(0.0, noise_m, z.shape) if noise_m else z
    return np.where(np.isfinite(zn) & (zn < 5.0), np.round(zn * 1000.0), 0).astype("<u2")


#: a depth aligned to an undistorted (pinhole) grid instead, the other geometry the unit may send
#: (WIRE.md): the colour pixel's depth pixel is then far from the same (u, v) near the edges
K_P = np.array([[500.0, 0.0, 640.0], [0.0, 500.0, 400.0], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def scene():
    """The depth the stereo unit would send (through K_D, raw; and through K_P, pinhole), the
    bag's depth pixels, and a JPEG of the scene for head_look."""
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    z, bag = _cast(og.pixel_ray(uv, K_D, OAK14))
    z, bag = z.reshape(H, W), bag.reshape(H, W)
    rays_p = np.column_stack([(uv - K_P[:2, 2]) / np.diag(K_P)[:2], np.ones(len(uv))])
    z_p, _ = _cast(rays_p)
    from PIL import Image

    g = np.clip(np.where(np.isfinite(z), 255.0 - 300.0 * z, 0.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.stack([g, g, g], -1)).save(buf, "JPEG", quality=90)
    return {
        "z": z,
        "bag": bag,
        "depth": _depth_mm(z),
        "depth_pinhole": _depth_mm(z_p.reshape(H, W)),
        "jpeg": buf.getvalue(),
    }


def _front_box() -> list[float]:
    """The bag's front face as the tool asks for it: u0 and u1 where its bottom edge ends, v1 the
    row of that edge, v0 the row of its top front edge (read off the rulers)."""
    bl = _pix(FB + BAG_W / 2 * LEFT_T)
    br = _pix(FB - BAG_W / 2 * LEFT_T)
    return [
        float(min(bl[0], br[0])),
        float(_pix(FT)[1]),
        float(max(bl[0], br[0])),
        float(_pix(FB)[1]),
    ]


# ---- the robot's side: a calibration file, the frames, the body


def _install(tmp_path: Path, pos_mm=(1.2, 0.9, 1.6), rot_deg=(0.11, 0.08, 0.14)) -> Path:
    """A calibration file as `just groot-headcalib-install` writes it (the stock slot's pose)."""
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": T_STOCK.tolist(),
        "rms_px": 0.61,
        "trustworthy": True,
        "camera_position_std_mm": list(pos_mm),
        "camera_rotation_std_deg": list(rot_deg),
        "frames_used": 19,
    }
    intr = {
        "K": K.tolist(),
        "dist": OAK14.tolist(),
        "width": W,
        "height": H,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }
    path = tmp_path / "head_oak_calib.json"
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    return path


@pytest.fixture(autouse=True)
def _calib_cache():
    hoc._CACHE.clear()
    yield
    hoc._CACHE.clear()


def _quat(deg: float = 0.0, axis=(0.0, 1.0, 0.0)) -> list[float]:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    h = math.radians(deg) / 2.0
    return [math.cos(h), *(math.sin(h) * a)]


def _body(t: float, quat=None, waist=(0.0, 0.0, 0.0), odom=(0.0, 0.0, 0.0)) -> dict:
    """A body-wire sample at SONIC_IDLE (the waist moved by `waist`), the pelvis level unless
    `quat` says otherwise."""
    q = [0.0] * 29
    for i, j in enumerate(UB_FROM_BODY):
        q[j] = float(SONIC_IDLE[i])
    for k in range(3):
        q[12 + k] += waist[k]
    out = {"t": t, "q": q, "quat_wxyz": _quat() if quat is None else quat}
    if odom is not None:
        out["odom_position"] = list(odom)
    return out


def _meta(seq: int, run: str, t_cap: float, **over) -> dict:
    meta = {
        "seq": seq,
        "run": run,
        "t": t_cap,
        "t_cap": t_cap,
        "t_pub": t_cap + 0.01,
        "w": W,
        "h": H,
        "format": "jpeg",
        "socket": "CAM_A",
        "geometry": "raw",
        "device_id": DEVICE,
        "K": K.tolist(),
        "dist": OAK14.tolist(),
        "model": "CameraModel.Perspective",
        "depth": True,
        "frame_geometry": None,
    }
    meta.update(over)
    return meta


def _dmeta(seq: int, run: str, t_cap: float, **over) -> dict:
    meta = {
        "seq": seq,
        "run": run,
        "t": t_cap,
        "t_cap": t_cap,
        "w": W,
        "h": H,
        "fmt": "u16",
        "units": "mm",
        "aligned_to": "CAM_A",
        "geometry": "raw",
        "K": K_D.tolist(),
        "dist": OAK14.tolist(),
        "baseline_m": BASELINE,
        "fx_mono": FX_MONO,
    }
    meta.update(over)
    return meta


def _box(tmp_path: Path):
    """The raw arm as build_toolbox makes it, with a hand-fed tap (wires configured, never
    started) and the calibration slot in tmp."""
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox
    from capra.device.tap import WireTap

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe, box.main = FakeEndpoint({}), FakeEndpoint({})
    box.events = FakeEvents()
    box.tap = WireTap(None, None, oak_wire="tcp://127.0.0.1:1", oak_depth_wire="tcp://127.0.0.1:2")
    box.head_calib_path = str(tmp_path / "head_oak_calib.json")  # never the real ~/.capra
    return box


def _pin(
    box, scene, depth=True, seq=12, run=RUN, body=True, t_pin_age=0.0, meta_depth=None, **meta_over
):
    """Pin one frame as a look does (its depth partner and the body sample of its capture time),
    and make it the camera's current run. depth: True for the scene's depth, an (H, W) u16 image,
    or a (meta, payload) pair; False for none. body: True (SONIC_IDLE), a dict, or None.
    meta_depth: the colour frame's own "depth" flag (whether its unit sent depth; default True)."""
    t = time.time()
    if meta_depth is not None:
        meta_over["depth"] = meta_depth
    meta = _meta(seq, run, t, **meta_over)
    if depth is True:
        dep = (_dmeta(seq, run, t), scene["depth"].tobytes(), t)
    elif depth is False:
        dep = None
    elif isinstance(depth, tuple):
        dep = (depth[0], depth[1], t)
    else:
        dep = (_dmeta(seq, run, t), np.ascontiguousarray(depth, "<u2").tobytes(), t)
    b = _body(t) if body is True else body
    box.head_pins.put(hv.Pin(run, seq, (meta, scene["jpeg"], t), dep, b, time.time() - t_pin_age))
    box.tap.offer([b"oak_rgb", json.dumps(meta).encode(), scene["jpeg"]], now=time.time())
    return t


def _now(box, sample: dict | None = None) -> None:
    """The newest body sample, captured now (fresh)."""
    sample = _body(time.time()) if sample is None else sample
    box.tap.offer([b"state", json.dumps(sample).encode(), b""], now=time.time())


def _result(box) -> dict:
    return [e for e in box.events.events if e.get("tool") == "point_to_3d"][-1]


async def _point(tb, **kw) -> tuple[str, dict, list]:
    """point_to_3d on the toolbox `tb` (kw may carry box=): its text, its device_result and the
    images it staged."""
    out = await tb.point_to_3d(**kw)
    return out, _result(tb), tb.take_attachments()


# ---- the three methods


@pytest.mark.parametrize("geometry", ["raw", "pinhole"])
async def test_stereo_point_recovered_within_2_mm_noiseless(tmp_path, scene, geometry):
    """A pixel on the bag's face and one on the counter, read through the lens and the depth's own
    lens (raw, or a pinhole grid): the torso_link point within 2 mm of the scene's (mm-rounded
    depth, no noise)."""
    box = _box(tmp_path)
    _install(tmp_path)
    if geometry == "raw":
        _pin(box, scene)
    else:
        dmeta = _dmeta(12, RUN, time.time(), geometry="pinhole", K=K_P.tolist(), dist=[0.0] * 5)
        _pin(box, scene, depth=(dmeta, scene["depth_pinhole"].tobytes()))
    _now(box)
    for true in (FC, ON_COUNTER):
        u, v = _pix(true)
        out, res, imgs = await _point(box, frame=12, u=u, v=v)
        assert out.startswith(f"point_to_3d: frame 12 (run {RUN}), pixel ({u:.1f}, {v:.1f}):")
        assert "method stereo" in out and res["method"] == "stereo" and res["ok"] is True, out
        err = np.linalg.norm(np.asarray(res["torso"]) - true)
        assert err < 0.002, (err, out)  # measured 0.08 mm on the face, 0.2 mm on the counter
        assert res["valid"] == 1.0 and not res["mixed"] and len(imgs) == 1
        assert "depth: 81 window pixels with depth (100%)" in out
        assert "within the 2 cm grasp budget" in out and res["within_budget"] is True
        # the range is the camera's distance to it
        p_c = (np.asarray(true) - T_CAM) @ R_TC
        rng_m = float(out.split("range ")[1].split(" m from the camera")[0])
        assert rng_m == pytest.approx(np.linalg.norm(p_c), abs=0.002)
    # without the robot model the stereo point still answers; the body frame says why it is not
    if importlib.util.find_spec("mujoco") is None:
        assert "body frame: not computed (the robot model cannot be loaded here" in out
        assert res["body"] is None and res["sigma_up"] is None
    else:
        assert "at this frame's joints: for scene boxes only" in out and res["body"] is not None


@needs_model
@pytest.mark.parametrize("geometry", ["raw", "pinhole"])
async def test_stereo_box_answers_the_middle_of_its_front_face(tmp_path, scene, geometry):
    """A box answers the middle of the object's front face, whatever the method: the window's
    depth gives the face, the box's bottom and top rows its extent. The box's centre pixel is not
    that middle (the face leans in the picture, seen 47° down): taken as the point it sat 3.5 cm
    to the side."""
    box = _box(tmp_path)
    _install(tmp_path)
    if geometry == "raw":
        _pin(box, scene)
    else:
        dmeta = _dmeta(12, RUN, time.time(), geometry="pinhole", K=K_P.tolist(), dist=[0.0] * 5)
        _pin(box, scene, depth=(dmeta, scene["depth_pinhole"].tobytes()))
    _now(box)
    fbox = _front_box()
    out, res, _ = await _point(box, frame=12, box=fbox)
    assert res["method"] == "stereo" and not res["mixed"], out
    err = np.linalg.norm(np.asarray(res["torso"]) - FC)
    assert err < 0.005, (err, out)  # measured 3.5 mm: u0-u1's middle is 3.8 px off the face's
    assert "spread about its front face" in out and "the point is the middle of that face" in out
    # the window is the box's rim through the DEPTH frame's lens: its central 40 %, counted
    Kd, dd, img = (
        (K_D, OAK14, scene["depth"])
        if geometry == "raw"
        else (
            K_P,
            np.zeros(5),
            scene["depth_pinhole"],
        )
    )
    u0, v0, u1, v1 = fbox
    um, vm = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    rim = [[u0, v0], [u1, v0], [u0, v1], [u1, v1], [um, v0], [um, v1], [u0, vm], [u1, vm]]
    rd = og.to_depth_pixel(rim, K, OAK14, Kd, dd)
    want = og.depth_window(img, box_d=(*rd.min(axis=0), *rd.max(axis=0)))["n"]
    assert f"depth: {want} window pixels with depth (100%)" in out, (want, out)
    w_txt = out.split("box: ")[1]
    width, height = (
        float(w_txt.split(" m wide")[0]),
        float(w_txt.split(", ")[1].split(" m tall")[0]),
    )
    assert width == pytest.approx(BAG_W, abs=0.003) and height == pytest.approx(BAG_H, abs=0.003)
    # the face's normal points back at the robot: level backward, in torso_link
    n = np.array([float(x) for x in out.split("front face normal [")[1].split("]")[0].split(",")])
    assert n / np.linalg.norm(n) @ -FWD_T > math.cos(math.radians(3.0)), n  # printed at 2 dp
    centre = [(fbox[0] + fbox[2]) / 2.0, (fbox[1] + fbox[3]) / 2.0]
    off_side = np.linalg.norm(
        og.pixel_ray([centre], K, OAK14)[0] * ((FC - T_CAM) @ R_TC)[2] - (FC - T_CAM) @ R_TC
    )
    assert off_side > 0.02  # the centre pixel's ray at the face's depth: what it would have been


@needs_model
async def test_holes_in_the_bag_fall_back_to_the_stereo_plane_within_5_mm(tmp_path, scene):
    """Metallised film gives stereo nothing on the bag: the counter in a band under the box (2 mm
    noise, a third of it missing too), the box's bottom row on it and its top row up the vertical
    still place the middle of the front face."""
    box = _box(tmp_path)
    _install(tmp_path)
    rng = np.random.default_rng(3)
    depth = _depth_mm(scene["z"], 0.002, seed=3)
    depth[scene["bag"]] = 0
    depth[rng.uniform(size=depth.shape) < 0.3] = 0
    _pin(box, scene, depth=depth)
    _now(box)
    out, res, imgs = await _point(box, frame=12, box=_front_box())
    assert res["method"] == "plane:stereo" and "method plane:stereo" in out, out
    err = np.linalg.norm(np.asarray(res["torso"]) - FC)
    assert err < 0.005, (err, out)  # measured 3.6 mm (the box's centring, as for stereo)
    assert out.split("\n")[3].startswith(
        "depth: the depth at this box is too sparse (0% of its window has depth, 40% needed); "
        "the counter plane stands in, fitted to "
    )
    tall = float(out.split("the point is the middle of the front face of an object ")[1][:5])
    assert tall == pytest.approx(BAG_H, abs=0.005), out
    assert "its front face is taken as upright" in out and res["valid"] == 0.0
    assert res["within_budget"] is True and len(imgs) == 1
    # the same box with the bag's depth intact: stereo, and the same point within 2 mm
    _pin(box, scene)
    _, again, _ = await _point(box, frame=12, box=_front_box())
    assert again["method"] == "stereo"
    assert np.linalg.norm(np.asarray(again["torso"]) - res["torso"]) < 0.002
    # a single pixel on the holed bag: its band is bag too, so no plane, and it says what to give
    _pin(box, scene, depth=depth)
    u, v = _pix(FC)
    out, _, _ = await _point(box, frame=12, u=u, v=v)
    assert out.startswith("REFUSED: the depth at this pixel is too sparse (0% of its window")
    assert "give counter_height_m" in out


@needs_model
async def test_given_counter_height_without_depth_has_a_larger_sigma(tmp_path, scene):
    """No stereo unit: the counter at the height the caller gives, known to 2 cm (the stance).
    A spot on the counter comes back within 2 mm of the scene's, its vertical sigma at least
    20 mm; a box's point stands on it, and every sigma is larger than stereo's."""
    box = _box(tmp_path)
    _install(tmp_path)
    _pin(box, scene)
    _now(box)
    _, stereo, _ = await _point(box, frame=12, box=_front_box())
    _pin(box, scene, depth=False)
    u, v = _pix(ON_COUNTER)
    out, res, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=COUNTER_H)
    assert res["method"] == "plane:given" and "method plane:given" in out, out
    assert np.linalg.norm(np.asarray(res["torso"]) - ON_COUNTER) < 0.002
    assert res["sigma_up"] >= 0.020, res  # along gravity: the 2 cm of the given height, at least
    assert f"({res['sigma_up'] * 1000:.1f} mm along gravity)" in out
    assert (
        "depth: frame 12 has no depth; the counter at counter_height_m 0.850 m stands in, known "
        "to about 2 cm (the model's straight-legged stance)"
    ) in out
    assert "the point is where this pixel's ray meets the counter: right only for a pixel ON" in out
    assert res["valid"] is None and res["spread_mm"] is None
    out, res, _ = await _point(box, frame=12, box=_front_box(), counter_height_m=COUNTER_H)
    assert res["method"] == "plane:given"
    assert np.linalg.norm(np.asarray(res["torso"]) - FC) < 0.005
    assert all(g > s for g, s in zip(res["sigma"], stereo["sigma"])), (res, stereo)
    # a counter height at or above the camera is refused, not intersected behind it
    out, _, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=1.4)
    assert out.startswith("REFUSED: counter_height_m 1.400 m is not below the head camera")


async def test_edge_pixel_is_flagged_mixed_depth(tmp_path, scene):
    """A 9x9 window at the bag's right edge sees the bag and the counter behind it: MIXED, and
    still answered; 3 px inside the bag it is clean again."""
    box = _box(tmp_path)
    _install(tmp_path)
    _pin(box, scene)
    _now(box)
    u_fc, v_fc = _pix(FC)
    row = float(round(v_fc))
    us = np.arange(600.0, 1100.0)
    _, on_bag = _cast(og.pixel_ray(np.column_stack([us, np.full_like(us, row)]), K, OAK14))
    edge = float(us[np.nonzero(on_bag)[0].max()])  # the bag's last colour column on that row
    out, res, _ = await _point(box, frame=12, u=edge, v=row)
    assert res["mixed"] is True and res["method"] == "stereo", out
    assert "; MIXED: the window straddles two surfaces (spread above 15 mm)" in out
    assert "point a few pixels inside the object" in out
    assert res["spread_mm"] > 15.0 and not out.startswith("REFUSED")
    assert res["within_budget"] is False
    assert "NOT within the 2 cm grasp budget: the depth window straddles two surfaces" in out
    out, res, _ = await _point(box, frame=12, u=edge - 8.0, v=row)
    assert res["mixed"] is False and "MIXED" not in out, out


# ---- the refusals, in the order they are checked


def _scenario(
    tmp_path,
    scene,
    calib=True,
    t_pin_age=0.0,
    camera_run=RUN,
    device=DEVICE,
    body=True,
    stale=False,
    now_quat=None,
    now_odom=(0.0, 0.0, 0.0),
    now_waist=(0.0, 0.0, 0.0),
    depth=True,
    meta_depth=None,
):
    box = _box(tmp_path)
    if calib:
        _install(tmp_path)
    _pin(
        box,
        scene,
        depth=depth,
        body=body,
        t_pin_age=t_pin_age,
        meta_depth=meta_depth,
        device_id=device,
    )
    if camera_run != RUN:  # the unit restarted: its newest frame is another run's
        box.tap.offer(
            [b"oak_rgb", json.dumps(_meta(3, camera_run, time.time())).encode(), scene["jpeg"]],
            now=time.time(),
        )
    _now(
        box,
        _body(time.time() - (3.0 if stale else 0.0), quat=now_quat, waist=now_waist, odom=now_odom),
    )
    return box


#: each check broken, with every later one broken too wherever that can be (the pin's own
#: reasons, expired and from-before-a-restart, are head_view.PinStore's to order): the earlier
#: check must be the one that answers. The calibration is checked twice: whether one is installed
#: at all (before the pin), and whether it was solved in the pinned frame's image, which only the
#: pin can say (after it)
ORDER = [
    (
        "not_calibrated",
        dict(calib=False, body=None, stale=True, depth=False),
        999,
        "REFUSED: not calibrated: no head-camera calibration is installed on this robot",
    ),
    (
        "unknown_frame",
        dict(body=None, stale=True, depth=False),
        999,
        "REFUSED: frame 999 is not one you looked at; look, then use the frame number that look "
        "reports",
    ),
    (
        "expired",
        dict(t_pin_age=601.0, body=None, stale=True, depth=False),
        12,
        "REFUSED: frame 12 expired (pins last 10 min); look again",
    ),
    (
        "older_run",
        dict(camera_run=RUN2, body=None, stale=True, depth=False),
        12,
        "REFUSED: frame 12 is from before the camera restarted; look again",
    ),
    (
        "other_device",
        dict(device="OTHER", body=None, stale=True, depth=False),
        12,
        "REFUSED: not calibrated for this frame: it comes from camera OTHER, the calibration is "
        f"of camera {DEVICE}",
    ),
    (
        "no_body",
        dict(body=None, stale=True, now_waist=(0.05, 0.0, 0.0), depth=False),
        12,
        "REFUSED: there is no body sample from when this frame was captured",
    ),
    (
        "stale_body",
        dict(stale=True, now_waist=(0.05, 0.0, 0.0), depth=False),
        12,
        "REFUSED: there is no fresh body sample now",
    ),
    (
        "tilt_1_5deg",
        dict(now_quat=_quat(1.5), depth=False),
        12,
        "REFUSED: the body moved since the frame was captured: the pelvis turned 1.50° (limit 1°).",
    ),
    (
        "odom_2cm",
        dict(now_odom=(0.02, 0.0, 0.0), depth=False),
        12,
        "REFUSED: the body moved since the frame was captured: the odometry moved 2.00 cm (limit "
        "1 cm).",
    ),
    (
        "waist_0_02rad",
        dict(now_waist=(0.0, 0.0, 0.02), depth=False),
        12,
        "REFUSED: the body moved since the frame was captured: the waist moved 0.020 rad (limit "
        "0.01 rad).",
    ),
    (
        "no_depth_no_height",
        dict(depth=False, meta_depth=False),  # a colour-only unit: the stereo one is not up
        12,
        "REFUSED: frame 12 has no depth, so point_to_3d needs the stereo unit, or "
        "counter_height_m: ask the person to start the oak_stereo unit, then look again, or give "
        "counter_height_m (the counter's height above the floor you stand on, in metres)",
    ),
    (
        # the stereo unit sent this frame's depth and it was lost: the unit is up, so no person
        # is asked to start it
        "depth_lost",
        dict(depth=False),
        12,
        "REFUSED: frame 12 has no depth, so point_to_3d needs the stereo unit, or "
        "counter_height_m: look again (the stereo unit is running; this frame's depth was lost), "
        "or give counter_height_m (the counter's height above the floor you stand on, in metres)",
    ),
]


@pytest.mark.parametrize("breaks, frame, says", [c[1:] for c in ORDER], ids=[c[0] for c in ORDER])
async def test_refusals_in_order(tmp_path, scene, breaks, frame, says):
    box = _scenario(tmp_path, scene, **breaks)
    u, v = _pix(FC)
    out, res, imgs = await _point(box, frame=frame, u=u, v=v)
    assert out.startswith(says), out
    assert res["ok"] is False and res["refused"] == out[len("REFUSED: ") :][:200]
    assert imgs == []
    # the moved checks say every one that failed; the look again is the way out
    if says.startswith("REFUSED: the body moved"):
        assert out.endswith("look again and point in the new frame")


async def test_the_same_scenario_unbroken_answers(tmp_path, scene):
    box = _scenario(tmp_path, scene)
    u, v = _pix(FC)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["ok"] is True and res["method"] == "stereo", out
    # the waist within its limit, the pelvis within its: still the same torso
    box = _scenario(tmp_path, scene, now_quat=_quat(0.9), now_waist=(0.0, 0.009, 0.0))
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["ok"] is True, out


async def test_a_frame_number_pinned_in_two_camera_runs_is_refused_until_one_lapses(
    tmp_path, scene
):
    """With (old run, 12) pinned, the camera restarted and a
    look pinned (new run, 12), a scene 200 mm farther; point_to_3d(frame=12) measured in the new
    run's frame, although the agent's pixel may have come off the old one's. Refused by name
    (the rule is head_view.PinStore.lookup's: tests/device/test_head_look.py), before anything
    is measured; once the old pin lapses, frame 12 is the new run's, with its own depth."""
    box = _scenario(tmp_path, scene)  # (RUN, 12): the scene's depth, calibrated, the body still
    u, v = _pix(FC)
    out, near, _ = await _point(box, frame=12, u=u, v=v)
    assert near["ok"] is True and near["run"] == RUN, out
    far = np.where(scene["depth"] > 0, scene["depth"] + 200, 0).astype("<u2")
    _pin(box, scene, depth=far, run=RUN2)  # the unit restarted: its frame 12 is its newest
    _now(box)
    out, res, imgs = await _point(box, frame=12, u=u, v=v)
    assert out == (
        "REFUSED: frame 12 names two pictures: the camera restarted between them; look again and "
        "use that look's frame number"
    )
    assert res["ok"] is False and imgs == []
    # the old run's pin lapses: frame 12 is the new run's, measured in its own depth
    old = box.head_pins.get(12, run=RUN)[0]
    box.head_pins.put(dataclasses.replace(old, t_pin=time.time() - 601.0))
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["ok"] is True and res["run"] == RUN2, out
    assert np.linalg.norm(np.subtract(res["torso"], near["torso"])) > 0.15  # 200 mm farther


async def test_odometry_it_could_not_compare_is_said_and_a_malformed_imu_refused(tmp_path, scene):
    """drive_server's body frame leaves odom_position out until the odometry has a pose: the
    answer still comes (the IMU and the waist were compared) and says the odometry was not, so a
    walk that kept the heading does not pass in silence. A quaternion that is not numbers (a
    malformed wire) is refused like the zeros before the IMU's first packet, never raised."""
    u, v = _pix(FC)
    out, res, _ = await _point(_scenario(tmp_path, scene), frame=12, u=u, v=v)
    assert res["ok"] is True and "odometry: not compared" not in out, out
    box = _scenario(tmp_path, scene, now_odom=None)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["ok"] is True, out
    assert (
        "odometry: not compared (the newest body sample carries no odometry position), so a walk "
        "since the frame that kept your heading and waist as they were would not show here; if "
        "you walked since the look, look again and point in the new frame"
    ) in out
    _now(box, {**_body(time.time()), "quat_wxyz": {"w": 1.0}})
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert out.startswith("REFUSED: the body sample carries no IMU orientation yet"), out


def _no_t(sample: dict) -> dict:
    return {k: x for k, x in sample.items() if k != "t"}


@pytest.mark.parametrize(
    "sample, says",
    [
        (
            lambda t: _no_t(_body(t)),
            "REFUSED: the newest body sample carries no capture time, so whether the body moved "
            "since the frame is unknown; look again (if this repeats, the body wire is not "
            "stamping its samples: ask the person)",
        ),
        (lambda t: {**_body(t), "t": None}, "REFUSED: the newest body sample carries no capture"),
        (lambda t: {**_body(t), "t": "now"}, "REFUSED: the newest body sample carries no capture"),
        (lambda t: {**_body(t), "t": math.inf}, "REFUSED: the newest body sample carries no"),
        (
            lambda t: _body(t + 5.0),
            "REFUSED: the newest body sample is stamped 5.0 s in the future, so whether the body "
            "moved since the frame is unknown; look again (if this repeats, the robot's clock has "
            "stepped: ask the person)",
        ),
        (lambda t: _body(t - 2.5), "REFUSED: there is no fresh body sample now"),
    ],
    ids=["no_t", "t_null", "t_text", "t_inf", "t_future_5s", "t_2_5s_old"],
)
async def test_the_newest_body_sample_is_fresh_by_its_capture_time_alone(
    tmp_path, scene, sample, says
):
    """A newest body sample without a capture time was judged by when
    it arrived (the drive republishes its last sample at 20 Hz, so arriving now says nothing about
    when the joints were read), and one stamped in the future passed as fresh. Now "t" must be a
    finite number at most 2 s old and at most 0.5 s ahead; else refused by name."""
    box = _scenario(tmp_path, scene)
    _now(box, sample(time.time()))
    u, v = _pix(FC)
    out, res, imgs = await _point(box, frame=12, u=u, v=v)
    assert out.startswith(says), out
    assert res["ok"] is False and imgs == []
    # 0.3 s ahead is inside the clock tolerance: answered
    _now(box, _body(time.time() + 0.3))
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["ok"] is True, out


async def test_a_pinned_body_sample_without_a_capture_time_is_no_sample_of_the_frame(
    tmp_path, scene
):
    """A look pins only a body sample found by its capture time (WireTap.nearest skips one
    without it), so a pinned sample without a finite "t" was not matched to the frame: refused as
    no body sample, never compared as if it were the frame's."""
    u, v = _pix(FC)
    for then in (_no_t(_body(time.time())), {**_body(time.time()), "t": None}):
        box = _scenario(tmp_path, scene, body=then)
        out, res, _ = await _point(box, frame=12, u=u, v=v)
        assert out.startswith(
            "REFUSED: there is no body sample from when this frame was captured"
        ), out


@pytest.mark.parametrize(
    "kw, says",
    [
        ({}, "give the pixel as u and v, or box=[u0, v0, u1, v1], in full-frame camera pixels"),
        ({"u": 640.0}, "give the pixel as u and v"),
        ({"u": 640.0, "v": 400.0, "box": [1, 2, 30, 40]}, "not both"),
        ({"u": "left", "v": 400.0}, "u and v must be numbers"),
        ({"u": True, "v": 400.0}, "u and v must be numbers"),
        ({"u": float("nan"), "v": 400.0}, "u and v must be numbers"),
        ({"box": [1, 2, 3]}, "box must be [u0, v0, u1, v1]: four camera pixels"),
        ({"box": "the bag"}, "box must be [u0, v0, u1, v1]"),
        ({"box": [10, 10, 11, 60]}, "is not a box: give its corners at least 2 pixels apart"),
        ({"u": 640.0, "v": 400.0, "counter_height_m": -0.1}, "counter_height_m must be the"),
        ({"u": 640.0, "v": 400.0, "counter_height_m": "table"}, "counter_height_m must be the"),
        ({"u": 1400.0, "v": 400.0}, "(1400, 400) is outside the 1280x800 frame"),
        ({"box": [600, -40, 700, 300]}, "(600, -40) is outside the 1280x800 frame"),
    ],
    ids=[
        "nothing",
        "no_v",
        "both",
        "u_text",
        "u_bool",
        "u_nan",
        "box3",
        "box_text",
        "box_thin",
        "height_neg",
        "height_text",
        "outside",
        "box_outside",
    ],
)
async def test_arguments_are_refused_with_what_to_give(tmp_path, scene, kw, says):
    box = _scenario(tmp_path, scene)
    out, res, _ = await _point(box, frame=12, **kw)
    assert out.startswith("REFUSED: ") and says in out and res["ok"] is False, out


async def test_no_camera_tap_is_refused(tmp_path, scene):
    box = _box(tmp_path)
    box.tap = None
    out, _, _ = await _point(box, frame=12, u=640.0, v=400.0)
    assert out == "REFUSED: this device server taps no sensor wires, so it has no head camera"


async def test_a_pixel_with_no_ray_is_refused(tmp_path, scene, monkeypatch):
    """A calibration whose lens folds inside the frame is refused at load (head_oak_calib), so a
    pixel of an installed lens always has a ray on its 8 px check grid; a pixel between grid
    points that still has none is refused here, never answered along a NaN."""
    box = _scenario(tmp_path, scene)
    real = og.pixel_ray

    def folded(uv, K_, dist_):
        out = real(uv, K_, dist_)
        if np.array_equal(np.asarray(K_), K):
            out[:] = np.nan
        return out

    monkeypatch.setattr(og, "pixel_ray", folded)
    out, _, _ = await _point(box, frame=12, u=1270.0, v=790.0)
    assert out.startswith(
        "REFUSED: pixel (1270.0, 790.0) has no ray in this camera's lens model (the model folds "
        "there, near the edge of the frame); point nearer the middle of the frame"
    ), out
    out, _, _ = await _point(box, frame=12, box=[600, 100, 700, 300])
    assert out.startswith("REFUSED: part of this box has no ray in this camera's lens model")


async def test_depth_of_unknown_geometry_is_refused_by_name_never_guessed(tmp_path, scene):
    """The stereo unit's depth meta may not say which lens its depth is aligned to (geometry
    'unknown', K and dist null): the depth is never matched to a pixel by guessing raw or
    pinhole, since a guess puts a pixel on the wrong surface near an edge."""
    box = _box(tmp_path)
    _install(tmp_path)
    t = time.time()
    u, v = _pix(FC)
    for over in (
        {"geometry": "unknown", "K": None, "dist": None},
        {"geometry": "raw", "K": None},
        {"geometry": "pinhole", "dist": []},
        {"geometry": None},
    ):
        _pin(box, scene, depth=(_dmeta(12, RUN, t, **over), scene["depth"].tobytes()))
        _now(box)
        out, res, _ = await _point(box, frame=12, u=u, v=v)
        assert out == (
            "REFUSED: frame 12's depth does not say which lens it is aligned to (geometry "
            "unknown), and a pixel is never matched to depth by a guess, so point_to_3d needs the "
            "stereo unit, or counter_height_m: ask the person to check the oak_stereo unit, or "
            "give counter_height_m (the counter's height above the floor you stand on, in metres)"
        ), (over, out)
    # a truncated depth frame is said as such
    _pin(box, scene, depth=(_dmeta(12, RUN, t), scene["depth"].tobytes()[:-2]))
    out, _, _ = await _point(box, frame=12, u=u, v=v)
    assert out.startswith("REFUSED: frame 12's depth frame is malformed, so point_to_3d needs")
    if importlib.util.find_spec("mujoco") is not None:
        # with a counter height the counter stands in, and the depth line says why
        _pin(box, scene, depth=(_dmeta(12, RUN, t, geometry="unknown"), scene["depth"].tobytes()))
        out, res, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=COUNTER_H + 0.125)
        assert res["method"] == "plane:given", out
        assert "depth: frame 12's depth does not say which lens it is aligned to" in out


@needs_model
async def test_a_bad_imu_quaternion_refuses_the_plane_methods(tmp_path, scene, monkeypatch):
    """The body wire's quaternion is all zeros before the IMU's first packet. body_moved refuses
    such a sample first (it cannot say the torso is still); should that ever let one through,
    the plane methods still refuse by name rather than crash on oak_geometry's ValueError, and
    the stereo point, which needs no up, still answers."""
    box = _box(tmp_path)
    _install(tmp_path)
    zero = _body(time.time(), quat=[0.0, 0.0, 0.0, 0.0])
    _pin(box, scene, depth=False, body=zero)
    _now(box, {**zero, "t": time.time()})
    u, v = _pix(ON_COUNTER)
    out, _, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=COUNTER_H)
    assert out.startswith("REFUSED: the body sample carries no IMU orientation yet"), out

    monkeypatch.setattr(hv, "body_moved", lambda then, now: None)
    out, res, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=COUNTER_H)
    assert out == (
        "REFUSED: frame 12 has no depth; counter_height_m needs the up, and this frame's body "
        "sample carries no IMU orientation, so which way is up is unknown"
    ), out
    holed = scene["depth"].copy()
    holed[scene["bag"]] = 0
    _pin(box, scene, depth=holed, body=zero)
    out, _, _ = await _point(box, frame=12, box=_front_box())
    assert "the counter plane needs the up, and this frame's body sample carries no IMU" in out
    _pin(box, scene, body=zero)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["method"] == "stereo" and res["sigma_up"] is None, out


# ---- how sure the point is


def _rodrigues(w) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = og._skew(np.asarray(w) / th)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * k @ k


def _spy(monkeypatch) -> list[dict]:
    """Every answer point_to_3d computes, as _p3d_compute returned it (its covariance included),
    while the tool runs its whole path."""
    got: list[dict] = []
    real = tl._p3d_compute

    def spy(*a, **k):
        got.append(real(*a, **k))
        return got[-1]

    monkeypatch.setattr(tl, "_p3d_compute", spy)
    return got


async def test_sigma_covers_the_error_in_about_68_percent_of_1000_trials(tmp_path, monkeypatch):
    """1000 seeded trials through the tool at the reach target (899, 296): the camera
    stands off the installed calibration by its own 1-sigma (position and rotation per torso
    axis), the stereo depth off by its disparity noise, the pointing off by POINT_SIGMA_PX. The
    covariance is right when about 68.3 % of the errors land inside d^2 <= 3.53 (chi-square with
    3 degrees of freedom): a sigma too small covers less, too large more. The surface faces the
    camera, so the window's spread is the rounding alone.

    1000, not the plan's 500: the first 500 of this seed cover 0.608, a 3-sigma draw
    (seeds 0-19 at 500: mean 0.678, std 0.023, the binomial's 0.021; 4000 trials: 0.6915). At 1000
    the binomial's sigma is 0.015 and the bounds sit 4 of them from 0.683, whatever the seed."""
    box = _box(tmp_path)
    pos_std, rot_std = np.array([1.2, 0.9, 1.6]) / 1000.0, np.radians([0.11, 0.08, 0.14])
    _install(tmp_path)
    got = _spy(monkeypatch)
    target = np.array([0.3919, -0.1896, 0.1728])
    assert _pix(target) == pytest.approx([899.2, 296.2], abs=0.1)
    rng = np.random.default_rng(0)
    img = np.zeros((H, W), "<u2")
    jpeg = b"\xff\xd8\xff\xd9"
    d2 = []
    for i in range(1000):
        R_true = _rodrigues(rng.normal(0.0, rot_std)) @ R_TC
        t_true = T_CAM + rng.normal(0.0, pos_std)
        p_c = R_true.T @ (target - t_true)
        uv = og.project(p_c, K, OAK14)[0][0]
        z = p_c[2] + rng.normal(0.0, og.stereo_sigma_z(p_c[2], FX_MONO, BASELINE))
        # the true point through the depth's own lens: a patch of that depth, facing the camera
        ud, vd = np.round(og.project(p_c, K_D, OAK14)[0][0]).astype(int)
        img[:] = 0
        img[vd - 10 : vd + 11, ud - 10 : ud + 11] = round(z * 1000.0)
        t = time.time()
        box.head_pins.put(
            hv.Pin(
                RUN,
                12,
                (_meta(12, RUN, t), jpeg, t),
                (_dmeta(12, RUN, t), img.tobytes(), t),
                _body(t),
                t,
            )
        )
        if i == 0:
            box.tap.offer([b"oak_rgb", json.dumps(_meta(12, RUN, t)).encode(), jpeg], now=t)
        _now(box)
        pointed = uv + rng.normal(0.0, hv.POINT_SIGMA_PX, 2)
        out = await box.point_to_3d(frame=12, u=pointed[0], v=pointed[1], picture=False)
        assert "method stereo" in out, out
        e = got[-1]["p_t"] - target
        d2.append(float(e @ np.linalg.solve(got[-1]["cov_t"], e)))
    frac = float(np.mean(np.array(d2) <= 3.53))
    assert 0.62 <= frac <= 0.75, frac  # measured 0.650


@needs_model
async def test_body_copy_is_the_torso_frame_conversion_at_the_pinned_joints(tmp_path, scene):
    """The body-frame copy (for scene boxes) converts at the joints the frame was captured with,
    not the newest ones: a waist 0.008 rad off (inside body_moved's limit) moves it ~3 mm."""
    from capra.device import upper_body as ub

    box = _box(tmp_path)
    _install(tmp_path)
    t = time.time()
    then = _body(t, waist=(0.0, 0.0, 0.008))
    _pin(box, scene, body=then)
    _now(box)  # the waist back at SONIC_IDLE
    u, v = _pix(FC)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    p_t = np.asarray(res["torso"])

    def conv(sample):
        tf = ub.torso_frame([sample["q"][i] for i in UB_FROM_BODY])
        return np.asarray(tf["pos"]) + np.asarray(tf["R"]) @ p_t

    body = np.asarray(res["body"])
    assert np.abs(body - conv(then)).max() <= 1e-4, (body, conv(then))
    assert np.linalg.norm(body - conv(_body(t))) > 0.002  # the newest joints would say otherwise
    assert (
        f"body frame [{body[0]:.4f}, {body[1]:.4f}, {body[2]:.4f}] m, at this frame's joints: for "
        "scene boxes only (a grasp target stays in the torso frame)"
    ) in out


async def test_lateral_sigma_is_the_local_jacobian_at_the_pixel_not_fx(tmp_path, monkeypatch):
    """The coverage above is dominated by the calibration term and cannot tell the local Jacobian
    from fx (measured the same). Here the pointing alone: a calibration with no
    error, a depth frame that carries no stereo noise figures (said in the text) on a surface
    facing the camera. The camera-frame covariance is then z^2 sigma^2 D D^T, D the derivative of
    the pixel's ray by finite differences: 520.5 x 442.0 px per unit at the reach pixel, not 567."""
    box = _box(tmp_path)
    _install(tmp_path, pos_mm=(0.0, 0.0, 0.0), rot_deg=(0.0, 0.0, 0.0))
    got = _spy(monkeypatch)
    uv0, z = np.array([899.0, 296.0]), 0.47
    ud, vd = np.round(og.to_depth_pixel([uv0], K, OAK14, K_D, OAK14)[0]).astype(int)
    img = np.zeros((H, W), "<u2")
    img[vd - 10 : vd + 11, ud - 10 : ud + 11] = round(z * 1000)
    dmeta = {
        k: v for k, v in _dmeta(12, RUN, time.time()).items() if k not in ("fx_mono", "baseline_m")
    }
    _pin(box, {"jpeg": b"\xff\xd8\xff\xd9"}, depth=(dmeta, img.tobytes()))
    _now(box)
    out = await box.point_to_3d(frame=12, u=uv0[0], v=uv0[1], picture=False)
    assert out.split("\n")[1].endswith(", without the stereo noise term (below)"), out
    assert (
        "the stereo noise term is missing: this frame's depth did not carry its stereo baseline "
        "and focal length (baseline_m, fx_mono)"
    ) in out
    C = R_TC.T @ got[-1]["cov_t"] @ R_TC  # back into the camera frame
    D = np.zeros((2, 2))
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1e-3
        D[:, i] = (
            og.pixel_ray([uv0 + e], K, OAK14)[0][:2] - og.pixel_ray([uv0 - e], K, OAK14)[0][:2]
        ) / 2e-3
    want = z**2 * hv.POINT_SIGMA_PX**2 * D @ D.T
    assert np.abs(C[:2, :2] - want).max() < 1e-6 * np.abs(want).max(), (C[:2, :2], want)
    fx_says = z**2 * hv.POINT_SIGMA_PX**2 * np.diag([1 / K[0, 0] ** 2, 1 / K[1, 1] ** 2])
    assert np.abs(C[:2, :2] - fx_says).max() > 0.1 * np.abs(want).max()
    assert np.abs(C[2]).max() < 1e-12 and np.abs(C[:, 2]).max() < 1e-12  # no depth term


#: a box around a surface facing the camera in the middle of the frame: its window (the middle
#: 40 %) is 0.21 x 0.18 m at 0.5 m, wider than two surfaces 60 mm apart are deep
MID_BOX = [340.0, 150.0, 940.0, 650.0]


def _surface(mm) -> np.ndarray:
    """A depth image empty but for a rectangle in the middle of the frame, past MID_BOX's window:
    mm(u, v) millimetres at depth pixel (u, v), a surface (or two) facing the camera."""
    img = np.zeros((H, W), "<u2")
    vv, uu = np.mgrid[200:601, 390:891]
    img[200:601, 390:891] = mm(uu, vv)
    return img


def _sigma_along_the_ray(p) -> float:
    """1-sigma of an answer (as _p3d_compute returned it) along the camera's ray to it."""
    ray = p["p_t"] - T_CAM
    ray /= np.linalg.norm(ray)
    return float(math.sqrt(ray @ p["cov_t"] @ ray))


async def test_a_mixed_window_is_never_within_the_budget_and_its_sigma_spans_the_gap(
    tmp_path, scene, monkeypatch
):
    """A box whose window holds two surfaces, 470 and 530 mm
    away pixel by pixel, answered 500 mm, MIXED, and "within" the budget (11.4 mm at 2-sigma here,
    5.6 mm in Codex's box): the face fit's s_d is the spread / sqrt(N), how well the plane is
    placed, not which surface the object is. Now a MIXED window's spread goes in whole, as depth
    along the ray (as a pixel's window spread always did), a MIXED window is never within, and the
    answer says to draw the box tighter.

    Side by side, 470 mm left and 510 mm right, the least-squares face tilted 16° across the two,
    with 11.3 mm of spread about it: never MIXED, and "within" at 8.8 mm on neither surface. The
    face is now the window's dominant surface, about which the other reads as a second one. A
    clean surface at 500 mm keeps its sigma, its depth and its verdict."""
    box = _box(tmp_path)
    _install(tmp_path)
    got = _spy(monkeypatch)
    rng = np.random.default_rng(5)
    surfaces = {
        "mixed": lambda u, v: rng.choice([470, 530], size=u.shape),
        "side_by_side": lambda u, v: np.where(u < 640, 470, 510),
        "clean": lambda u, v: np.full(u.shape, 500),
    }
    for name, mm in surfaces.items():
        _pin(box, scene, depth=_surface(mm))
        _now(box)
        out, res, _ = await _point(box, frame=12, box=MID_BOX, picture=False)
        assert res["ok"] is True and res["method"] == "stereo", (name, out)
        s_ray = _sigma_along_the_ray(got[-1])
        z = float(R_TC.T @ (got[-1]["p_t"] - T_CAM) @ [0.0, 0.0, 1.0])  # the answer's depth
        if name == "clean":
            assert res["mixed"] is False and res["within_budget"] is True, out
            assert "within the 2 cm grasp budget: 2-sigma" in out and "MIXED" not in out
            assert s_ray < 0.003 and abs(z - 0.5) < 0.001, (s_ray, z)
            continue
        assert res["mixed"] is True and res["within_budget"] is False, (name, out)
        assert (
            "NOT within the 2 cm grasp budget: the depth window straddles two surfaces (MIXED, "
            "below), so which one the point is on is unknown; 2-sigma along its least sure "
            "direction is "
        ) in out
        assert (
            "so the point may lie on either; draw the box tighter, around the object's front "
            "face alone, or point a few pixels inside the object"
        ) in out
        gap = 0.060 if name == "mixed" else 0.040
        assert s_ray >= gap / 2.0, (name, s_ray)  # measured 44.6 mm and 29.8 mm
        assert 0.465 <= z <= 0.535, (name, z)
    # a pixel in the two surfaces: its window spread always went in whole; the verdict says why
    _pin(box, scene, depth=_surface(surfaces["mixed"]))
    _now(box)
    out, res, _ = await _point(box, frame=12, u=640.0, v=400.0, picture=False)
    assert res["mixed"] is True and res["within_budget"] is False, out
    assert "NOT within the 2 cm grasp budget: the depth window straddles two surfaces" in out
    assert _sigma_along_the_ray(got[-1]) >= 0.030


async def test_a_depth_frame_without_its_stereo_noise_figures_gives_no_positive_verdict(
    tmp_path, scene, monkeypatch
):
    """A depth frame without baseline_m and fx_mono (the stereo unit
    could not read its stereo calibration) counted no stereo noise and still said "within": at
    1.1 m, 6.4 mm at 2-sigma here (Codex: 7.5 mm), where the stereo noise alone is 22.7 mm. The
    verdict is now unknown
    (within_budget None), the sigma is said to be without that term, and the text says why and
    what to do; with the figures the same frame is NOT within. A sigma past the budget without the
    term is NOT within all the same (the term only adds)."""
    box = _box(tmp_path)
    _install(tmp_path)
    got = _spy(monkeypatch)
    far = _surface(lambda u, v: np.full(u.shape, 1100))
    bare = {k: x for k, x in _dmeta(12, RUN, time.time()).items() if k != "baseline_m"}
    _pin(box, scene, depth=(bare, far.tobytes()))
    _now(box)
    out, res, _ = await _point(box, frame=12, u=640.0, v=400.0, picture=False)
    assert res["ok"] is True and res["method"] == "stereo", out
    assert res["within_budget"] is None and got[-1]["worst_2s"] < 0.02, out  # measured 6.4 mm
    assert out.split("\n")[1].endswith(", without the stereo noise term (below)"), out
    assert (
        "whether it is within the 2 cm grasp budget is unknown: 2-sigma along its least sure "
        "direction is "
    ) in out and " mm without the stereo noise term, which would add to it" in out
    assert (
        "the stereo noise term is missing: this frame's depth did not carry its stereo baseline "
        "and focal length (baseline_m, fx_mono), so the sigma above is without the depth noise of "
        "the stereo unit, which grows with the square of the range; ask the person to restart the "
        "oak_stereo unit (it could not read its stereo calibration), then look again"
    ) in out
    for over in ({"baseline_m": None}, {"fx_mono": 0.0}, {"fx_mono": ""}):
        _pin(box, scene, depth=(_dmeta(12, RUN, time.time(), **over), far.tobytes()))
        _now(box)
        _, res, _ = await _point(box, frame=12, u=640.0, v=400.0, picture=False)
        assert res["within_budget"] is None, over
    # with the figures: the stereo noise at 1.1 m alone is past the budget
    _pin(box, scene, depth=far)
    _now(box)
    out, res, _ = await _point(box, frame=12, u=640.0, v=400.0, picture=False)
    assert res["within_budget"] is False and "stereo noise term" not in out, out
    assert "NOT within the 2 cm grasp budget: 2-sigma" in out
    # the bag's face at 0.5 m: within with the figures, unknown without them
    u, v = _pix(FC)
    _pin(box, scene)
    _now(box)
    _, res, _ = await _point(box, frame=12, u=u, v=v, picture=False)
    assert res["within_budget"] is True
    _pin(box, scene, depth=(bare, scene["depth"].tobytes()))
    _now(box)
    _, res, _ = await _point(box, frame=12, u=u, v=v, picture=False)
    assert res["within_budget"] is None
    # a calibration ten times less sure: past the budget even without the term
    hoc._CACHE.clear()
    _install(tmp_path, pos_mm=(12.0, 9.0, 16.0), rot_deg=(1.1, 0.8, 1.4))
    out, res, _ = await _point(box, frame=12, u=u, v=v, picture=False)
    assert res["within_budget"] is False, out
    assert "NOT within the 2 cm grasp budget: 2-sigma" in out
    assert " mm even without the stereo noise term" in out
    if importlib.util.find_spec("mujoco") is None:
        return
    hoc._CACHE.clear()
    _install(tmp_path)
    # the counter plane from the stereo depth counts it too: unknown without the figures
    holed = scene["depth"].copy()
    holed[scene["bag"]] = 0
    _pin(box, scene, depth=(bare, holed.tobytes()))
    _now(box)
    out, res, _ = await _point(box, frame=12, box=_front_box(), picture=False)
    assert res["method"] == "plane:stereo" and res["within_budget"] is None, out
    assert "the stereo noise term is missing" in out
    # plane:given reads no depth: its verdict stands
    _pin(box, scene, depth=False)
    _now(box)
    u, v = _pix(ON_COUNTER)
    out, res, _ = await _point(box, frame=12, u=u, v=v, counter_height_m=COUNTER_H, picture=False)
    assert res["method"] == "plane:given" and res["within_budget"] is False, out
    assert "stereo noise term" not in out


async def test_depth_that_arrived_after_the_look_is_used(tmp_path, scene):
    """The look pinned the frame before its depth arrived (the two ride separate wires): the depth
    that reached the tap since, of the same run and seq, is the frame's; another run's is not."""
    box = _box(tmp_path)
    _install(tmp_path)
    t = _pin(box, scene, depth=False)
    _now(box)
    u, v = _pix(FC)
    box.tap.offer(
        [b"oak_depth", json.dumps(_dmeta(12, RUN2, t)).encode(), scene["depth"].tobytes()],
        now=time.time(),
    )
    out, _, _ = await _point(box, frame=12, u=u, v=v)
    assert out.startswith("REFUSED: frame 12 has no depth, so point_to_3d needs"), out
    box.tap.offer(
        [b"oak_depth", json.dumps(_dmeta(12, RUN, t)).encode(), scene["depth"].tobytes()],
        now=time.time(),
    )
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["method"] == "stereo" and np.linalg.norm(np.asarray(res["torso"]) - FC) < 0.002


async def test_budget_verdict_is_reported_not_refused(tmp_path, scene):
    """Within the 2 cm budget when 2-sigma along the least sure direction is at most 2 cm; a
    point past it is still answered, with its verdict. A pixel 66° off the lens axis, where the
    factory model extrapolates, says so."""
    box = _box(tmp_path)
    _install(tmp_path, pos_mm=(1.2, 0.9, 1.6), rot_deg=(0.11, 0.08, 0.14))
    _pin(box, scene)
    _now(box)
    u, v = _pix(FC)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert res["within_budget"] is True and "within the 2 cm grasp budget" in out
    # the same frame under a calibration ten times less sure: answered, NOT within
    hoc._CACHE.clear()
    _install(tmp_path, pos_mm=(12.0, 9.0, 16.0), rot_deg=(1.1, 0.8, 1.4))
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    assert not out.startswith("REFUSED") and res["ok"] is True
    assert res["within_budget"] is False and "NOT within the 2 cm grasp budget: 2-sigma" in out
    worst = float(out.split("least sure direction is ")[1].split(" mm")[0])
    assert worst > 20.0 and max(res["sigma"]) * 2000 <= worst + 0.1
    out, res, _ = await _point(box, frame=12, u=60.0, v=700.0)
    assert res["ok"] is True, out
    assert (
        "66.2° off the lens axis; at the edge of the lens, where the camera model extrapolates"
        in out
    )


async def test_emits_device_result_with_method_and_sigma(tmp_path, scene):
    box = _box(tmp_path)
    _install(tmp_path)
    _pin(box, scene)
    _now(box)
    u, v = _pix(FC)
    out, res, _ = await _point(box, frame=12, u=u, v=v)
    keys = {"tool", "ok", "frame", "run", "method", "torso", "sigma", "sigma_up", "valid"}
    keys |= {"spread_mm", "mixed", "within_budget", "body"}
    assert keys <= set(res) and (res["frame"], res["run"], res["method"]) == (12, RUN, "stereo")
    assert len(res["torso"]) == 3 and len(res["sigma"]) == 3 and all(s > 0 for s in res["sigma"])
    sig_txt = out.split("1-sigma [")[1].split("]")[0]
    assert [float(x) for x in sig_txt.split(",")] == pytest.approx(
        [s * 1000 for s in res["sigma"]], abs=0.06
    )
    assert "frame" in res and "seq" not in res  # the events lane stamps its own seq
    refused = await box.point_to_3d(frame=77, u=u, v=v)
    ev = _result(box)
    assert ev == {**ev, "tool": "point_to_3d", "ok": False, "refused": refused[9:][:200]}


# ---- through the look, and the picture


async def test_look_then_point_in_the_frame_it_pinned(tmp_path, scene):
    """head_look pins the frame with its depth and body sample; point_to_3d measures in exactly
    that frame, attaches its picture (or says why not), and needs no new look while the camera
    moves on."""
    box = _box(tmp_path)
    _install(tmp_path)
    t = time.time() - 0.2  # fresh, captured before the call: the look falls back to it
    box.tap.offer(
        [b"oak_depth", json.dumps(_dmeta(30, RUN, t)).encode(), scene["depth"].tobytes()],
        now=time.time(),
    )
    box.tap.offer(
        [b"oak_rgb", json.dumps(_meta(30, RUN, t)).encode(), scene["jpeg"]], now=time.time()
    )
    box.tap.offer([b"state", json.dumps(_body(t)).encode(), b""], now=time.time())
    look = await box.head_look()
    assert look.startswith(f"head camera: frame 30 (run {RUN})") and "depth: yes" in look, look
    assert "calibration: ok" in look
    box.take_attachments()
    for seq in range(31, 45):  # the camera moves on: frame 30 leaves the tap's ring
        box.tap.offer(
            [b"oak_rgb", json.dumps(_meta(seq, RUN, time.time())).encode(), scene["jpeg"]],
            now=time.time(),
        )
    assert box.tap.by_seq("oak_rgb", 30, run=RUN) is None
    _now(box)
    u, v = _pix(FC)
    out, res, imgs = await _point(box, frame=30, u=u, v=v)
    assert res["method"] == "stereo" and res["frame"] == 30, out
    assert np.linalg.norm(np.asarray(res["torso"]) - FC) < 0.002
    assert len(imgs) == 1 and imgs[0]["label"] == "point_to_3d:30"
    from PIL import Image

    assert Image.open(io.BytesIO(imgs[0]["data"])).size == (hv.DISPLAY_W, hv.DISPLAY_H)
    assert (
        "picture attached (768x480): frame 30 at zoom 2, your point (P or box), what was sampled "
        "(depth window or counter band) and the point projected back (3D)"
    ) in out
    out, _, imgs = await _point(box, frame=30, u=u, v=v, picture=False)
    assert imgs == [] and "picture" not in out
    box._images_sent = box.IMAGE_BUDGET
    out, res, imgs = await _point(box, frame=30, u=u, v=v)
    assert imgs == [] and res["ok"] is True
    assert (
        "picture NOT attached: this device server's image budget is spent (120/120); the answer "
        "above stands without it"
    ) in out


async def test_picture_marks_the_window_and_the_point_projected_back(tmp_path, scene, monkeypatch):
    box = _box(tmp_path)
    _install(tmp_path)
    _pin(box, scene)
    _now(box)
    drawn = []
    real = hv.render

    def render(jpeg, win, marks=(), title=""):
        drawn.append((win, list(marks), title))
        return real(jpeg, win, marks, title)

    monkeypatch.setattr(hv, "render", render)
    u, v = _pix(FC)
    await _point(box, frame=12, u=u, v=v)
    ((win, marks, title),) = drawn
    assert (
        win == hv.window((u, v), 2.0)
        and title == "frame 12 · point_to_3d stereo · rulers: camera pixels"
    )
    by = {m["label"]: m for m in marks}
    assert (by["P"]["u"], by["P"]["v"]) == (u, v)
    assert (by["3D"]["u"], by["3D"]["v"]) == pytest.approx((u, v), abs=0.05)  # it projects back
    x0, y0, x1, y1 = by["depth window"]["box"]  # the 9x9 depth window, in colour pixels
    assert x0 < u < x1 and y0 < v < y1 and 8.0 < x1 - x0 < 11.0 and 8.0 < y1 - y0 < 11.0


def test_mcp_point_to_3d_returns_its_text_and_one_image(tmp_path, scene):
    """Over the REAL mounted MCP surface: the schema FastMCP builds from the signature takes a
    pixel and a box, and a call returns the text and exactly one image block."""
    pytest.importorskip("mcp")
    from starlette.testclient import TestClient

    from capra.device.server import build_app

    box = _box(tmp_path)
    _install(tmp_path)
    _pin(box, scene)
    _now(box)
    u, v = _pix(FC)
    with TestClient(build_app(box)) as c:

        def rpc(method, params, id=1):
            r = c.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": id, "method": method, "params": params},
                headers={"Accept": "application/json, text/event-stream"},
                follow_redirects=True,
            )
            assert r.status_code in (200, 202), r.text[:200]
            return r.text.replace(" ", "")

        rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        )
        listing = rpc("tools/list", {}, id=2)
        assert '"name":"point_to_3d"' in listing and '"counter_height_m"' in listing
        body = rpc(
            "tools/call", {"name": "point_to_3d", "arguments": {"frame": 12, "u": u, "v": v}}, id=3
        )
        assert body.count('"type":"image"') == 1, body[:400]
        assert "point_to_3d:frame12" in body and "methodstereo" in body
        body = rpc(
            "tools/call",
            {
                "name": "point_to_3d",
                "arguments": {"frame": 12, "box": _front_box(), "picture": False},
            },
            id=4,
        )
        assert body.count('"type":"image"') == 0 and "methodstereo" in body, body[:400]
