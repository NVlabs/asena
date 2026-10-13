"""The head OAK's installed calibration: the consumer file and its loader.

Without a calibration that loads, pointing and overlays refuse and the image still works,
so every way a file can be wrong must come back as its own sentence, word for word — the tools
hand it to the agent. The loader is cached per file identity: a reinstall is picked up on the
next call, and the invertibility check runs once per file, not once per call.
"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from capra.sensors import head_oak_calib as hoc
from capra.sensors import oak_geometry as og
from capra.sensors.oak import OAK_DIST

W, H = 1280, 800
K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
#: OAK_DIST is the first 8 of what depthai returned; zero-padded it is a test lens only
OAK14 = og.pad_dist(OAK_DIST).tolist()
MILD14 = list(OAK14)  # prism and tilt that stay invertible over the frame (first fold 81 deg)
MILD14[8:14] = [2e-4, -5e-5, -1.5e-4, 3e-5, 0.01, -0.008]
STRONG14 = list(OAK14)  # ten times the prism: folds at 73.7 deg, inside the frame
STRONG14[8:14] = [2e-3, -5e-4, -1.5e-3, 3e-4, 0.02, -0.015]
#: the stock D435 slot as T_torso<-optical (ArmFK().d435_prior() @ D435_BODY_TO_OPTICAL, 6 dp):
#: 47.6 deg down at (0.058, 0.018, 0.430)
T_STOCK = [
    [0.0, -0.738455, 0.674302, 0.057624],
    [-1.0, 0.0, 0.0, 0.01753],
    [0.0, -0.674302, -0.738455, 0.42987],
    [0.0, 0.0, 0.0, 1.0],
]
DEVICE = "1844301011D5F12E00"


def _result() -> dict:
    """result.json as solve.py writes it, with the rotation fields."""
    return {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": copy.deepcopy(T_STOCK),
        "camera": {"xyz_m": [0.0576, 0.0175, 0.4299], "view_pitch_down_deg": 47.6},
        "rms_px": 0.61,
        "trustworthy": True,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "jacobian_condition": 812.5,
        "leave_one_out_failed": 0,
        "consistency": {"median_rot_mismatch_deg": 0.21, "rotation_axis_spread": 0.47},
        "frames_used": 19,
        "leave_one_out_translation_spread_mm": 2.4,
        "leave_one_out_rotation_spread_deg": 0.19,
    }


def _intr() -> dict:
    """intrinsics.json as capture.py writes it (cam_a.intrinsics)."""
    return {
        "K": copy.deepcopy(K),
        "dist": list(OAK14),
        "width": W,
        "height": H,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }


PROVENANCE = {
    "sessions": [
        {"name": "20260930-101500_right", "side": "right", "solved_at": "2026-09-30T10:40:00"}
    ],
    "chosen": "20260930-101500_right",
    "installed_at": "2026-09-30T10:45:00",
    "git_sha": "8bbe2705",
    "git_dirty": False,
    "fk_source": "urdf",
}


def _doc() -> dict:
    return hoc.make_doc(_result(), _intr(), copy.deepcopy(PROVENANCE))


def _write(path: Path, doc) -> Path:
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc, indent=2))
    return path


@pytest.fixture(autouse=True)
def _fresh_cache():
    hoc._CACHE.clear()
    yield
    hoc._CACHE.clear()


# ---- the refusals


def _set(*keys, value):
    def edit(doc):
        d = doc
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value

    return edit


def _nan_in_T(doc):
    doc["T_torso_cam_optical"][0][3] = float("nan")  # json writes NaN, which json reads back


def _stretched_T(doc):
    for r in doc["T_torso_cam_optical"][:3]:
        r[:3] = [1.01 * v for v in r[:3]]


REFUSALS = {
    "missing": (None, "not calibrated: no head-camera calibration is installed on this robot"),
    "not_json": ("{not json", "not calibrated: the installed file is not valid JSON"),
    "schema": (
        _set("schema", value="capra.head_oak_calib/0"),
        "not calibrated: unknown calibration schema capra.head_oak_calib/0",
    ),
    "untrustworthy": (
        _set("quality", "trustworthy", value=False),
        "not calibrated: the installed calibration is not trustworthy",
    ),
    "model": (
        _set("camera", "model", value="CameraModel.Fisheye"),
        "not calibrated: distortion model CameraModel.Fisheye is not Perspective",
    ),
    "dist_len": (
        _set("camera", "dist", value=list(OAK_DIST)),
        "not calibrated: 8 distortion coefficients (14 expected)",
    ),
    "nonfinite": (_nan_in_T, "not calibrated: K, dist or T is not finite"),
    "not_rigid": (_stretched_T, "not calibrated: T is not a rigid transform"),
    # 51 of the 16,261 pixels of the 8 px grid, all in columns 1232-1279
    "not_invertible": (
        _set("camera", "dist", value=STRONG14),
        "not calibrated: the lens model cannot be inverted at 51 pixels",
    ),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_each_refusal_has_its_reason(tmp_path, case):
    edit, reason = REFUSALS[case]
    path = tmp_path / "head_oak_calib.json"
    if isinstance(edit, str):
        _write(path, edit)
    elif edit is not None:
        doc = _doc()
        edit(doc)
        _write(path, doc)
    calib, why = hoc.load_head_calib(path)
    assert calib is None and why == reason
    # the same file again: the same sentence (from the cache)
    assert hoc.load_head_calib(path) == (None, reason)


def test_a_good_file_loads_with_its_numbers(tmp_path):
    path = _write(tmp_path / "head_oak_calib.json", _doc())
    calib, why = hoc.load_head_calib(path)
    assert why == "" and isinstance(calib, hoc.HeadCalib)
    assert calib.calib_id == hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    assert calib.sha256.startswith(calib.calib_id) and calib.path == str(path)
    assert calib.mtime == path.stat().st_mtime
    assert (calib.width, calib.height, calib.device_id) == (W, H, DEVICE)
    assert calib.dist.shape == (14,) and calib.dist.tolist() == OAK14
    assert calib.pos_std_m == pytest.approx([0.0012, 0.0009, 0.0016])
    assert calib.rot_std_rad == pytest.approx(np.radians([0.11, 0.08, 0.14]))
    assert calib.quality["frames_used"] == 19 and calib.provenance["fk_source"] == "urdf"
    assert calib.doc["depth"] is None and calib.doc["tcp"] is None
    # the file's 6 dp rotation, made exactly orthonormal; T_cam_torso is its exact inverse
    assert np.abs(calib.T_torso_cam - np.array(T_STOCK)).max() < 1e-5
    R = calib.T_torso_cam[:3, :3]
    assert np.abs(R.T @ R - np.eye(3)).max() < 1e-12
    assert np.abs(calib.T_cam_torso @ calib.T_torso_cam - np.eye(4)).max() < 1e-12
    # depthai's str of the enum and a bare name are the same model
    doc = _doc()
    doc["camera"]["model"] = "Perspective"
    assert hoc.load_head_calib(_write(tmp_path / "bare.json", doc))[1] == ""
    # the loaded calibration is shared through the cache: nobody can edit it in place
    with pytest.raises(ValueError):
        calib.K[0, 0] = 500.0
    with pytest.raises(ValueError):
        calib.T_torso_cam[0, 3] = 0.0


def test_a_malformed_file_names_the_field(tmp_path):
    """Refusals past the plan's list: a result solved before the rotation sigma existed, a
    mirrored T, a transform in the other direction, a blank device, no path configured."""
    doc = _doc()
    doc["quality"]["camera_rotation_std_deg"] = None
    assert hoc.load_head_calib(_write(tmp_path / "a.json", doc)) == (
        None,
        "not calibrated: the installed calibration has no valid quality.camera_rotation_std_deg",
    )
    doc = _doc()
    for r in doc["T_torso_cam_optical"][:3]:
        r[0] = -r[0]  # det -1: a mirror, orthonormal and still not a pose
    assert hoc.load_head_calib(_write(tmp_path / "b.json", doc))[1] == (
        "not calibrated: T is not a rigid transform"
    )
    doc = _doc()
    doc["frame"] = "T_oak_cam_a_optical<-torso_link"
    assert hoc.load_head_calib(_write(tmp_path / "c.json", doc))[1] == (
        "not calibrated: the installed calibration has no valid frame"
    )
    doc = _doc()
    doc["camera"]["device_id"] = ""
    assert hoc.load_head_calib(_write(tmp_path / "d.json", doc))[1] == (
        "not calibrated: the installed calibration has no valid camera.device_id"
    )
    doc = _doc()
    doc["camera"]["K"] = [[567.18, 0.0], [0.0, 567.06]]
    assert hoc.load_head_calib(_write(tmp_path / "e.json", doc))[1] == (
        "not calibrated: the installed calibration has no valid camera.K"
    )
    assert hoc.load_head_calib(_write(tmp_path / "f.json", [1, 2]))[1] == (
        "not calibrated: unknown calibration schema None"
    )
    for nothing in ("", None):
        assert hoc.load_head_calib(nothing) == (
            None,
            "not calibrated: no head-camera calibration is installed on this robot",
        )
    # there, and not readable: said as such, never 'not installed'
    (tmp_path / "dir.json").mkdir()
    assert hoc.load_head_calib(tmp_path / "dir.json")[1].startswith(
        "not calibrated: the installed file cannot be read ("
    )
    if os.geteuid() != 0:  # root reads a mode-000 file anyway
        locked = _write(tmp_path / "locked.json", _doc())
        locked.chmod(0)
        try:
            assert hoc.load_head_calib(locked) == (
                None,
                "not calibrated: the installed file cannot be read (Permission denied)",
            )
        finally:
            locked.chmod(0o600)
    # make_doc copies what the capture recorded: an 8-coefficient dist stays 8 (and is refused)
    intr = _intr()
    intr["dist"] = list(OAK_DIST)
    assert hoc.make_doc(_result(), intr, {})["camera"]["dist"] == list(OAK_DIST)


def test_loads_and_caches_by_mtime(tmp_path, monkeypatch):
    calls = []
    real = og.invertibility

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(og, "invertibility", counted)
    path = _write(tmp_path / "head_oak_calib.json", _doc())
    first, _ = hoc.load_head_calib(path)
    assert hoc.load_head_calib(str(path))[0] is first  # the same file: the same object
    assert len(calls) == 1  # and the ~30 ms check ran once

    # rewritten in place with other numbers and a new mtime: read and checked again
    doc = _doc()
    doc["quality"]["camera_position_std_mm"] = [2.0, 2.0, 2.0]
    _write(path, doc)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    second, _ = hoc.load_head_calib(path)
    assert second is not first and second.calib_id != first.calib_id
    assert second.pos_std_m == pytest.approx([0.002] * 3) and len(calls) == 2

    # the same bytes touched: a new object, the same calib_id (it names the content)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    touched, _ = hoc.load_head_calib(path)
    assert touched is not second and touched.calib_id == second.calib_id

    # the installer's way: a new file moved over the old one
    tmp = _write(tmp_path / "head_oak_calib.json.tmp", _doc())
    os.replace(tmp, path)
    replaced, _ = hoc.load_head_calib(path)
    assert replaced.calib_id == first.calib_id and replaced.pos_std_m == pytest.approx(
        [0.0012, 0.0009, 0.0016]
    )

    # a refusal is cached too: the folding lens is inverted once, not on every call
    doc = _doc()
    doc["camera"]["dist"] = STRONG14
    _write(path, doc)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    n = len(calls)
    assert hoc.load_head_calib(path)[0] is None
    assert hoc.load_head_calib(path)[0] is None and len(calls) == n + 1

    # revoked (moved away): not installed at once, never the cached calibration
    path.unlink()
    assert hoc.load_head_calib(path) == (
        None,
        "not calibrated: no head-camera calibration is installed on this robot",
    )
    assert str(path) not in hoc._CACHE


# ---- the frame against the calibration


def _meta(calib) -> dict:
    """oak_rgb's wire meta from the head OAK unit, for the calibrated camera."""
    return {
        "seq": 41,
        "run": "9f2c01aa",
        "w": W,
        "h": H,
        "format": "jpeg",
        "socket": "CAM_A",
        "geometry": "raw",
        "device_id": DEVICE,
        "K": calib.K.tolist(),
        "dist": calib.dist.tolist(),
        "model": "CameraModel.Perspective",
    }


def test_calib_matches_refuses_another_device_resolution_or_intrinsics(tmp_path):
    calib, _ = hoc.load_head_calib(_write(tmp_path / "head_oak_calib.json", _doc()))
    assert hoc.calib_matches(calib, _meta(calib)) is None

    def with_(**kw):
        return {**_meta(calib), **kw}

    assert hoc.calib_matches(calib, with_(device_id="19443010A1B2C3D400")) == (
        "not calibrated for this frame: it comes from camera 19443010A1B2C3D400, "
        f"the calibration is of camera {DEVICE}"
    )
    assert hoc.calib_matches(calib, with_(w=640, h=400)) == (
        "not calibrated for this frame: it is 640x400, the calibration is for 1280x800"
    )
    assert hoc.calib_matches(calib, with_(geometry="pinhole")) == (
        "not calibrated for this frame: it is the pinhole image, not the raw one the "
        "calibration was solved in"
    )
    assert hoc.calib_matches(calib, with_(geometry=None)).startswith(
        "not calibrated for this frame: it is the None image"
    )
    k_why = "not calibrated for this frame: its intrinsics (K) differ from the calibration's"
    d_why = (
        "not calibrated for this frame: its distortion coefficients differ from the calibration's"
    )
    K2 = calib.K.copy()
    K2[0, 0] *= 1 + 2e-6  # 1.1e-3 px of focal length: past 1e-6 relative
    assert hoc.calib_matches(calib, with_(K=K2.tolist())) == k_why
    K2 = calib.K.copy()
    K2[0, 0] *= 1 + 5e-7
    assert hoc.calib_matches(calib, with_(K=K2.tolist())) is None
    assert hoc.calib_matches(calib, with_(K=None)) == k_why
    d2 = calib.dist.copy()
    d2[4] += 1e-8  # k3, past 1e-9 absolute
    assert hoc.calib_matches(calib, with_(dist=d2.tolist())) == d_why
    d2[4] -= 1e-8 - 5e-10
    assert hoc.calib_matches(calib, with_(dist=d2.tolist())) is None
    # the same lens sent as 8 coefficients (its trailing six are zero here) is the same model;
    # a vector of a length OpenCV does not take is not
    assert hoc.calib_matches(calib, with_(dist=list(OAK_DIST))) is None
    assert hoc.calib_matches(calib, with_(dist=OAK14[:6])) == d_why
    assert hoc.calib_matches(calib, with_(dist=None)) == d_why
    # the unit's fake source is another camera altogether
    assert hoc.calib_matches(calib, with_(device_id="FAKE", geometry="pinhole")).startswith(
        "not calibrated for this frame: it comes from camera FAKE"
    )


def _fg(calib, **kw) -> dict:
    """frame_geometry as cam_a.frame_geometry reads it off a raw frame of this camera."""
    return {
        "K": calib.K.tolist(),
        "dist": calib.dist.tolist(),
        "model": "CameraModel.Perspective",
        "width": W,
        "height": H,
        **kw,
    }


def _K(calib, **scale_or_shift) -> list:
    """calib.K with fx/fy scaled by fx=, fy= and cx/cy shifted (px) by cx=, cy=."""
    K = calib.K.copy()
    K[0, 0] *= scale_or_shift.get("fx", 1.0)
    K[1, 1] *= scale_or_shift.get("fy", 1.0)
    K[0, 2] += scale_or_shift.get("cx", 0.0)
    K[1, 2] += scale_or_shift.get("cy", 0.0)
    return K.tolist()


def test_calib_matches_refuses_what_the_frames_own_transformation_says(tmp_path):
    """ meta's K and dist are the EEPROM's, which the server sends
    whatever depthai did to the image; the frame's own ImgTransformation (frame_geometry) says
    what it did. Positive evidence there of another camera model refuses, by the rule install.py
    gates a capture with (frame_geometry_mismatch). A record that says nothing, and float noise
    between the EEPROM and the transformation, do not."""
    calib, _ = hoc.load_head_calib(_write(tmp_path / "head_oak_calib.json", _doc()))

    def m(fg):
        return hoc.calib_matches(calib, {**_meta(calib), "frame_geometry": fg})

    eye = np.eye(3).tolist()
    for fg in (
        None,  # no record (the fake source, a server that could not read it)
        {},
        _fg(calib),
        # depthai's default transformation: identity K, no coefficients, size 0x0
        {"K": eye, "dist": [], "model": "CameraModel.Perspective", "width": 0, "height": 0},
        {"K": eye, "dist": [], "model": "", "width": 0, "height": 0},
        # the same lens as 8 coefficients (its trailing six are zero): the same model
        _fg(calib, dist=list(OAK_DIST)),
        # float noise: fx 0.2 %, cy +1 px (0.26 %), every coefficient 5e-5 (bounds 0.5 %, 1e-4)
        _fg(calib, K=_K(calib, fx=1.002, cy=1.0), dist=(calib.dist + 5e-5).tolist()),
    ):
        assert m(fg) is None, fg

    says = "not calibrated for this frame: the frame's own transformation says "
    # half fx (the gr00t path's 640-wide fx is 283.6): a scaled image
    assert m(_fg(calib, K=_K(calib, fx=0.5))) == (
        says + "fx 283.6, the calibration 567.2: a scaled or cropped image"
    )
    # a crop moves the principal point; 0.6 % of fy is past the bound too
    assert m(_fg(calib, K=_K(calib, cx=-160.0))) == (
        says + "cx 479.5, the calibration 639.5: a scaled or cropped image"
    )
    assert m(_fg(calib, K=_K(calib, fy=1.006))).startswith(says + "fy 570.5, the calibration 567.1")
    # another lens's non-zero coefficients (the server still labels such a frame 'raw')
    d = calib.dist.copy()
    d[1] += 0.02
    assert m(_fg(calib, dist=d.tolist())) == (
        says + f"k2 {d[1]:.6g}, the calibration {calib.dist[1]:.6g}: another lens model"
    )
    d = calib.dist.copy()
    d[12] = 0.01
    assert (
        m(_fg(calib, dist=d.tolist())) == says + "tauX 0.01, the calibration 0: another lens model"
    )
    d = calib.dist.copy()
    d[4] += 2e-4  # just past 1e-4
    assert m(_fg(calib, dist=d.tolist())).startswith(says + "k3 ")
    d[0] = float("nan")
    assert m(_fg(calib, dist=d.tolist())).startswith(says + "k1 nan")
    # every coefficient zero on this distorted lens: depthai undistorted it (kept behaviour)
    assert m(_fg(calib, dist=[0.0] * 14)) == (
        says + "every distortion coefficient is zero, on a distorted lens: the image was "
        "undistorted by depthai (a pinhole image), not the raw one"
    )
    # another size, another model, a vector OpenCV does not take
    assert m(_fg(calib, width=640, height=400)) == (
        says + "640x400, the calibration 1280x800: an image of another size"
    )
    assert m(_fg(calib, model="CameraModel.Fisheye")) == (
        says + "the CameraModel.Fisheye model, the calibration Perspective"
    )
    assert m(_fg(calib, dist=OAK14[:6])) == (
        "not calibrated for this frame: the frame's own transformation has 6 distortion "
        "coefficients, a vector no OpenCV model takes"
    )


def test_frame_geometry_mismatch_on_its_own():
    """The shared rule, as install.py calls it with intrinsics.json's raw fields."""
    fgm = hoc.frame_geometry_mismatch
    fg = {"K": K, "dist": OAK14, "model": "CameraModel.Perspective", "width": W, "height": H}
    assert fgm(K, OAK14, W, H, fg) is None
    # a lens with no distortion at all (a synthetic camera): raw and pinhole are one image
    flat = [0.0] * 14
    assert fgm(K, flat, W, H, {**fg, "dist": flat}) is None
    # what is not a record, or not a K, says nothing; the calibration's own malformed dist is
    # its own gate's business, not evidence about the frame
    for junk in ("raw", [1, 2], {"K": "junk", "dist": None, "width": None, "height": None}):
        assert fgm(K, OAK14, W, H, junk) is None, junk
    assert fgm(K, OAK14[:6], W, H, fg) is None
    assert fgm(K, OAK14, W, H, {**fg, "K": [[0.0] * 3] * 3}) is None
    # the bounds are the module's constants
    assert (hoc.FG_K_RTOL, hoc.FG_DIST_ATOL) == (5e-3, 1e-4)
    K_in = [[567.18 * (1 + 0.99 * hoc.FG_K_RTOL), 0.0, 639.5], K[1], K[2]]
    K_out = [[567.18 * (1 + 1.01 * hoc.FG_K_RTOL), 0.0, 639.5], K[1], K[2]]
    assert fgm(K, OAK14, W, H, {**fg, "K": K_in}) is None
    assert fgm(K, OAK14, W, H, {**fg, "K": K_out}).startswith(
        "the frame's own transformation says fx"
    )


# ---- torso_link points and pixels


def test_project_torso_and_ray_torso(tmp_path):
    calib, _ = hoc.load_head_calib(_write(tmp_path / "head_oak_calib.json", _doc()))
    # upper_body at SONIC_IDLE: the right grip (full precision), and the reach grip
    grip_idle = [0.13389772083662127, -0.2553459033858687, -0.26210917466204325]
    grip_reach = [0.3919, -0.1896, 0.1728]
    uv, ok = calib.project_torso([grip_idle, grip_reach])
    assert ok.tolist() == [True, True]
    assert uv[0] == pytest.approx([865.1, 727.5], abs=0.1)  # a pinhole would put it off-frame
    assert uv[1] == pytest.approx([899.2, 296.2], abs=0.1)
    # a pixel's torso ray passes through the point at the point's camera depth
    origin, dirs = calib.ray_torso(uv)
    assert origin == pytest.approx(np.array(T_STOCK)[:3, 3], abs=1e-5)
    z = (calib.T_cam_torso @ np.array([grip_idle + [1.0], grip_reach + [1.0]]).T)[2]
    assert np.abs(origin + z[:, None] * dirs - [grip_idle, grip_reach]).max() < 1e-9
    # behind the head: no pixel
    uv, ok = calib.project_torso([-0.3, 0.0, 0.43])
    assert not ok[0] and np.isnan(uv[0]).all()
    # a pixel with no ray has no torso ray either
    assert np.isnan(calib.ray_torso([[np.nan, 5.0]])[1]).all()


def test_a_point_past_the_fold_is_not_ok_even_inside_the_frame(tmp_path):
    """With the mild prism set the model folds at 81 deg, outside the frame, so the calibration
    loads. A point 86 deg off-axis still lands INSIDE the image, at (317, 244) — on a pixel that
    shows another ray. project_torso returns the pixel and says not to believe it."""
    doc = _doc()
    doc["camera"]["dist"] = MILD14
    calib, why = hoc.load_head_calib(_write(tmp_path / "head_oak_calib.json", doc))
    assert why == ""

    def at(off_axis_deg: float) -> list:
        r = math.tan(math.radians(off_axis_deg))
        a = math.radians(315.0)  # up and to the right in the image
        p_cam = np.array([r * math.cos(a), r * math.sin(a), 1.0, 1.0]) * 0.5
        p_cam[3] = 1.0
        return (calib.T_torso_cam @ p_cam)[:3].tolist()

    uv, ok = calib.project_torso([at(60.0), at(86.0)])
    assert ok.tolist() == [True, False]
    assert uv[1] == pytest.approx([317.0, 244.0], abs=1.0)
    assert 0 <= uv[1][0] < W and 0 <= uv[1][1] < H
