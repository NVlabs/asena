"""The head OAK's installed calibration: one file, one loader that refuses with a reason.

The calibration solve (backends/g1_real/head_calib/solve.py) writes result.json on the Mac, next to
the capture's intrinsics.json; nothing on the robot reads either. `just groot-headcalib-install`
gates a result and merges the two into ONE consumer file on the Thor,
~/.asena/head_oak_calib.json (operator-only; the jailed agent reads it only through the device
server's /raw/oak_calib), in this schema:

    schema      "asena.head_oak_calib/1"
    frame       "T_torso_link<-oak_cam_a_optical (OpenCV optical axes: ...)" — solve.py's own words
    T_torso_cam_optical   4x4: p_torso = T @ [p_cam; 1]; column 3 is the camera centre in torso_link
    camera      {socket, device_id, width, height, model, K, dist[14], depthai} — the EEPROM record
                of the image the solve ran in: CAM_A, raw (distorted), native 1280x800
    quality     {trustworthy, rms_px, frames_used, camera_position_std_mm[3],
                 camera_rotation_std_deg[3], leave_one_out_translation_spread_mm,
                 leave_one_out_rotation_spread_deg, leave_one_out_failed, consistency,
                 jacobian_condition} — the stds per torso_link axis
    provenance  {sessions: [{name, side, solved_at, max_std_mm, ...}], chosen, cross_checked,
                 installed_at, git_sha, git_dirty, fk_source, prior, arm_disagreement} — written
                 by the installer; cross_checked is false for a one-arm (--one-arm) install
    depth       null until the stereo depth is checked against the board
    tcp         null until the gripper's grip point is measured

Without a calibration that loads, pointing and overlays REFUSE and the image still works:
every refusal here starts with "not calibrated" and says why, because the tools pass it on to
the agent word for word. There is no "load it anyway": an untrustworthy file is refused like a
missing one.

The loader checks what the installer's gates cannot promise about a file on disk: the schema,
`trustworthy`, a Perspective lens with all 14 coefficients (depthai's full vector; the repo's
8-coefficient OAK_DIST is a truncated print), a finite K and T, a rigid T, and that the lens
model can be inverted over the whole frame (with non-zero prism terms it can fold inside it:
asena.sensors.oak_geometry). The result is cached per file identity (inode, mtime, size), so the
~30 ms invertibility check (on the Mac; the Thor is slower) runs once per install, and a reinstall
is picked up on the next call.

numpy only, like oak_geometry: the jailed agent imports asena through PYTHONPATH alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asena.sensors import oak_geometry as og

__all__ = [
    "DIST_ATOL",
    "FG_DIST_ATOL",
    "FG_K_RTOL",
    "FRAME",
    "K_RTOL",
    "QUALITY_KEYS",
    "RIGID_TOL",
    "SCHEMA",
    "HeadCalib",
    "calib_matches",
    "frame_geometry_mismatch",
    "load_head_calib",
    "make_doc",
]

SCHEMA = "asena.head_oak_calib/1"

#: solve.py's name for T_torso_cam_optical (result.json "frame"); the loader checks the part
#: before the parenthesis, so the direction of the transform can never be read backwards
FRAME = "T_torso_link<-oak_cam_a_optical (OpenCV optical axes: x right, y down, z forward)"
_FRAME_HEAD = FRAME.split(" (")[0]

#: the quality block, copied from result.json as the solve wrote it
QUALITY_KEYS = (
    "trustworthy",
    "rms_px",
    "frames_used",
    "camera_position_std_mm",
    "camera_rotation_std_deg",
    "leave_one_out_translation_spread_mm",
    "leave_one_out_rotation_spread_deg",
    "leave_one_out_failed",
    "consistency",
    "jacobian_condition",
)

#: depthai's Perspective model is OpenCV's full vector (k1..k6, s1..s4, tauX, tauY)
_MODEL = "Perspective"
_N_DIST = 14

#: max |R^T R - I| of a rigid T. solve.py rounds T to 6 dp, which leaves ~1e-6; a transform
#: that is off by 1e-4 was edited or computed wrong, not rounded
RIGID_TOL = 1e-4

#: how closely a frame's K and dist must equal the calibration's (calib_matches). Both come from
#: the same EEPROM read at the same size, so they are equal to the last bit when the camera is
#: the calibrated one; the tolerances only absorb a JSON round trip
K_RTOL = 1e-6
DIST_ATOL = 1e-9

#: how closely what a frame's own ImgTransformation says (frame_geometry) must agree with the
#: calibration's camera (frame_geometry_mismatch). Looser than K_RTOL / DIST_ATOL: the
#: transformation is depthai's own arithmetic on the EEPROM record, not the record itself, and
#: must not be refused for float noise. A crop or a scale moves fx, fy, cx or cy by far more than
#: 0.5 % (the gr00t 640x480 image's fx is 50 % off), and another lens's coefficients differ by
#: far more than 1e-4
FG_K_RTOL = 5e-3
FG_DIST_ATOL = 1e-4

_WHY = "not calibrated: "
_NOT_INSTALLED = _WHY + "no head-camera calibration is installed on this robot"


def _frozen(a) -> np.ndarray:
    a = np.array(a, dtype=np.float64)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class HeadCalib:
    """A loaded, checked calibration. Shared by every caller through the loader's cache: the
    arrays are read-only, and the dicts are the file's own — read them, never write them.

    T_torso_cam maps OpenCV-optical camera points into torso_link (p_torso = T @ [p_cam; 1]);
    its rotation is the file's, made exactly orthonormal (the file carries 6 dp), so
    T_cam_torso is its exact inverse. K, dist (14) and width x height describe the raw CAM_A
    image. pos_std_m and rot_std_rad are the camera's 1-sigma position (m) and rotation (rad)
    per torso_link axis. calib_id is the first 12 hex digits of the file's sha256."""

    T_torso_cam: np.ndarray
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    model: str
    device_id: str
    pos_std_m: np.ndarray
    rot_std_rad: np.ndarray
    quality: dict
    provenance: dict
    calib_id: str
    path: str
    mtime: float
    sha256: str = ""
    doc: dict = field(default_factory=dict, repr=False)
    T_cam_torso: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("T_torso_cam", "K", "dist", "pos_std_m", "rot_std_rad"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        R, t = self.T_torso_cam[:3, :3], self.T_torso_cam[:3, 3]
        inv = np.eye(4)
        inv[:3, :3] = R.T
        inv[:3, 3] = -R.T @ t
        object.__setattr__(self, "T_cam_torso", _frozen(inv))

    def project_torso(self, p) -> tuple[np.ndarray, np.ndarray]:
        """torso_link points (N, 3) -> raw-image pixels (N, 2) and ok (N,).

        ok means the pixel shows THIS point: it is in front of the camera and the pixel's own ray
        (the lens model inverted) is the point's ray. A point far off-axis can land past a fold
        of the model, where the forward map doubles back and puts it on a pixel that shows
        something else — with the mild synthetic prism set a point 86 degrees off-axis lands at
        (317, 244), inside the frame. uv is still returned there (NaN only behind the camera);
        ok says whether to believe it. Whether the pixel is inside the frame is the caller's."""
        P = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        R, t = self.T_torso_cam[:3, :3], self.T_torso_cam[:3, 3]
        p_cam = (P - t) @ R  # R^T (p - t), per row
        uv, front = og.project(p_cam, self.K, self.dist)
        ok = front & np.isfinite(uv).all(axis=1)
        if ok.any():
            xy = p_cam[ok, :2] / p_cam[ok, 2:3]
            back = og.undistort(uv[ok], self.K, self.dist)
            with np.errstate(invalid="ignore"):
                same = np.hypot(*(back - xy).T) < 1e-6
            ok[np.flatnonzero(ok)[~same]] = False
        return uv, ok

    def ray_torso(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Raw-image pixels (N, 2) -> (origin (3,), dirs (N, 3)) in torso_link: the camera centre,
        and each pixel's ray rotated into torso_link, still scaled so that origin + z * dir is the
        point at camera depth z (a stereo depth is z, not range). NaN rows where the pixel has no
        ray."""
        rays = og.pixel_ray(uv, self.K, self.dist)
        R, t = self.T_torso_cam[:3, :3], self.T_torso_cam[:3, 3]
        return t.copy(), rays @ R.T


# ---- the file -------------------------------------------------------------------------------


def make_doc(result: dict, intr: dict, provenance: dict) -> dict:
    """The consumer document from one solve's result.json, its capture's intrinsics.json and
    the installer's provenance. It copies, it does not judge: a missing quality key becomes null
    and the loader refuses it; dist is kept at the length the capture recorded."""
    return {
        "schema": SCHEMA,
        "frame": result["frame"],
        "T_torso_cam_optical": result["T_torso_cam_optical"],
        "camera": {
            "socket": intr.get("socket"),
            "device_id": intr.get("device_id"),
            "width": intr.get("width"),
            "height": intr.get("height"),
            "model": intr.get("model"),
            "K": intr.get("K"),
            "dist": intr.get("dist"),
            "depthai": intr.get("depthai"),
        },
        "quality": {k: result.get(k) for k in QUALITY_KEYS},
        "provenance": provenance,
        "depth": None,
        "tcp": None,
    }


def _array(v, shape: tuple) -> np.ndarray | None:
    """v as a float array of exactly `shape`, else None (a missing key, a string, a ragged
    list)."""
    try:
        a = np.array(v, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.shape == shape else None


def _malformed(name: str) -> tuple[None, str]:
    return None, f"{_WHY}the installed calibration has no valid {name}"


def _parse(data: bytes, path: str, mtime: float) -> tuple[HeadCalib | None, str]:
    """Check one file's bytes: what it is, whether the solve trusted it, the lens, the transform,
    and last the one costly check, the lens model inverted over the whole frame."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, _WHY + "the installed file is not valid JSON"
    schema = doc.get("schema") if isinstance(doc, dict) else None
    if schema != SCHEMA:
        return None, f"{_WHY}unknown calibration schema {schema}"
    quality, cam = doc.get("quality"), doc.get("camera")
    if not isinstance(quality, dict):
        return _malformed("quality")
    if quality.get("trustworthy") is not True:
        return None, _WHY + "the installed calibration is not trustworthy"
    if not isinstance(cam, dict):
        return _malformed("camera")
    model = cam.get("model")
    # depthai names it "CameraModel.Perspective" (str of the enum); a bare "Perspective" is the
    # same model
    if not isinstance(model, str) or model.rsplit(".", 1)[-1] != _MODEL:
        return None, f"{_WHY}distortion model {model} is not {_MODEL}"
    dist = cam.get("dist")
    if not isinstance(dist, list):
        return _malformed("camera.dist")
    if len(dist) != _N_DIST:
        return None, f"{_WHY}{len(dist)} distortion coefficients ({_N_DIST} expected)"
    dist = _array(dist, (_N_DIST,))
    K = _array(cam.get("K"), (3, 3))
    T = _array(doc.get("T_torso_cam_optical"), (4, 4))
    for name, a in (("camera.dist", dist), ("camera.K", K), ("T_torso_cam_optical", T)):
        if a is None:
            return _malformed(name)
    if not (np.isfinite(K).all() and np.isfinite(T).all() and np.isfinite(dist).all()):
        return None, _WHY + "K, dist or T is not finite"
    R = T[:3, :3]
    if not (
        np.abs(R.T @ R - np.eye(3)).max() <= RIGID_TOL
        and np.linalg.det(R) > 0.0
        and np.abs(T[3] - [0.0, 0.0, 0.0, 1.0]).max() <= 1e-9
    ):
        return None, _WHY + "T is not a rigid transform"
    frame = doc.get("frame")
    if not isinstance(frame, str) or frame.split(" (")[0] != _FRAME_HEAD:
        return _malformed("frame")
    if not (K[0, 0] > 0 and K[1, 1] > 0 and (K[2] == [0.0, 0.0, 1.0]).all()):
        return _malformed("camera.K")
    w, h = cam.get("width"), cam.get("height")
    for name, v in (("camera.width", w), ("camera.height", h)):
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            return _malformed(name)
    device_id = cam.get("device_id")
    if not (isinstance(device_id, str) and device_id):
        return _malformed("camera.device_id")
    stds = {}
    for name in ("camera_position_std_mm", "camera_rotation_std_deg"):
        s = _array(quality.get(name), (3,))
        if s is None or not (np.isfinite(s).all() and (s >= 0).all()):
            return _malformed(f"quality.{name}")
        stds[name] = s
    # the orthonormal rotation nearest the file's (it differs by the 6 dp rounding)
    U, _, Vt = np.linalg.svd(R)
    T = T.copy()
    T[:3, :3] = U @ Vt
    inv = og.invertibility(K, dist, w, h)
    if inv["n_failed"]:
        return None, f"{_WHY}the lens model cannot be inverted at {inv['n_failed']} pixels"
    sha = hashlib.sha256(data).hexdigest()
    calib = HeadCalib(
        T_torso_cam=T,
        K=K,
        dist=dist,
        width=w,
        height=h,
        model=model,
        device_id=device_id,
        pos_std_m=stds["camera_position_std_mm"] / 1000.0,
        rot_std_rad=np.radians(stds["camera_rotation_std_deg"]),
        quality=quality,
        provenance=doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {},
        calib_id=sha[:12],
        path=path,
        mtime=mtime,
        sha256=sha,
        doc=doc,
    )
    return calib, ""


#: path -> ((inode, mtime_ns, size), (HeadCalib | None, reason)); a refusal is cached as well,
#: so a bad file is not re-parsed on every call either
_CACHE: dict[str, tuple[tuple, tuple]] = {}
_LOCK = threading.Lock()


def load_head_calib(path) -> tuple[HeadCalib | None, str]:
    """(HeadCalib, "") for a calibration that passes every check, else (None, the reason).

    Cached per file identity: the same (inode, mtime, size) returns the same object without
    reading the file; a file replaced (the installer's os.replace), rewritten or touched is read
    and checked again, and a removed one is 'not installed' at once. The bytes are read from the
    same open file whose identity is cached, so a replace between the stat and the read cannot
    pair one file's bytes with another's identity."""
    if not path:
        return None, _NOT_INSTALLED
    p = Path(path).expanduser()
    key = str(p)
    try:
        st = p.stat()
    except (FileNotFoundError, NotADirectoryError):
        _CACHE.pop(key, None)  # revoked: forget it, so no later file can ever match its identity
        return None, _NOT_INSTALLED
    except OSError as e:
        return None, f"{_WHY}the installed file cannot be read ({e.strerror or type(e).__name__})"
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] == (st.st_ino, st.st_mtime_ns, st.st_size):
            return hit[1]
        try:
            with open(p, "rb") as f:
                st = os.fstat(f.fileno())
                data = f.read()
        except (FileNotFoundError, NotADirectoryError):
            _CACHE.pop(key, None)
            return None, _NOT_INSTALLED
        except OSError as e:
            return None, (
                f"{_WHY}the installed file cannot be read ({e.strerror or type(e).__name__})"
            )
        out = _parse(data, key, st.st_mtime)
        _CACHE[key] = ((st.st_ino, st.st_mtime_ns, st.st_size), out)
        return out


# ---- the frame against the calibration --------------------------------------------------------

#: OpenCV's names for the 14 coefficients, in order: a refusal names the one that differs
_DIST_NAMES = "k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tauX tauY".split()


def frame_geometry_mismatch(K, dist, width, height, frame_geometry) -> str | None:
    """None unless what a frame's own ImgTransformation says (frame_geometry: {K, dist, model,
    width, height}, from cam_a.frame_geometry; capture.py keeps it in intrinsics.json, oak_rgb
    carries it in its meta) is positive evidence of another image than the camera K, dist and
    width x height describe; else what differs, in words, without a prefix.

    Only evidence refuses. No record says nothing, nor does depthai's default transformation
    (identity K, no coefficients, size 0x0): each field that carries its default is skipped,
    and enableUndistortion=False in cam_a stays the primary guard (a session on the robot
    confirms what the frames carry). A field that does speak must say the same camera: the same size; Perspective, when
    there are coefficients; not every coefficient zero on a distorted lens (depthai undistorted
    it: a pinhole image); fx, fy, cx and cy within FG_K_RTOL (a scaled or cropped image); every
    coefficient, padded to 14, within FG_DIST_ATOL. install.py's gate (against intrinsics.json)
    and calib_matches (against the installed calibration) both call this, so they refuse the
    same frames."""
    fg = frame_geometry
    if not isinstance(fg, dict):
        return None
    fw, fh = fg.get("width"), fg.get("height")
    if (fw or fh) and (fw, fh) != (width, height):
        return (
            f"the frame's own transformation says {fw}x{fh}, the calibration {width}x{height}: "
            "an image of another size"
        )
    try:
        fd = np.asarray(fg.get("dist") if fg.get("dist") is not None else [], np.float64).ravel()
    except (TypeError, ValueError):
        fd = np.zeros(0)  # not a coefficient vector: it says nothing
    try:
        cd = og.pad_dist(dist)
    except (TypeError, ValueError):
        cd = None  # the calibration's own vector is malformed: its own gate or loader refuses it
    fd14 = None
    if fd.size:
        model = fg.get("model")
        if isinstance(model, str) and model and model.rsplit(".", 1)[-1] != _MODEL:
            return (
                f"the frame's own transformation says the {model} model, the calibration {_MODEL}"
            )
        try:
            fd14 = og.pad_dist(fd)
        except ValueError:
            return (
                f"the frame's own transformation has {fd.size} distortion coefficients, a vector "
                "no OpenCV model takes"
            )
        if cd is not None and not fd14.any() and cd.any():
            return (
                "the frame's own transformation says every distortion coefficient is zero, on a "
                "distorted lens: the image was undistorted by depthai (a pinhole image), not the "
                "raw one"
            )
    Kf, Kc = _array(fg.get("K"), (3, 3)), _array(K, (3, 3))
    if (
        Kf is not None
        and Kc is not None
        and np.isfinite(Kf).all()
        and Kf[0, 0] > 0
        and Kf[1, 1] > 0
        and not np.array_equal(Kf, np.eye(3))
    ):
        for name, i, j in (("fx", 0, 0), ("fy", 1, 1), ("cx", 0, 2), ("cy", 1, 2)):
            f, c = Kf[i, j], Kc[i, j]
            if not abs(f - c) <= FG_K_RTOL * abs(c):
                return (
                    f"the frame's own transformation says {name} {f:.1f}, the calibration "
                    f"{c:.1f}: a scaled or cropped image"
                )
    if fd14 is not None and cd is not None:
        off = np.flatnonzero(~(np.abs(fd14 - cd) <= FG_DIST_ATOL))  # a NaN differs too
        if off.size:
            i = int(off[0])
            return (
                f"the frame's own transformation says {_DIST_NAMES[i]} {fd14[i]:.6g}, the "
                f"calibration {cd[i]:.6g}: another lens model"
            )
    return None


def calib_matches(calib: HeadCalib, meta: dict) -> str | None:
    """None when an oak_rgb frame (its wire meta: device_id, w, h, geometry, K, dist,
    frame_geometry) is the image this calibration was solved in, else why not. The same camera
    at the same size, raw (not undistorted: a pinhole frame's pixels mean other rays), with the
    EEPROM's K and dist, and a frame whose own transformation does not say otherwise
    (frame_geometry_mismatch): a camera swapped in the head, a server started at another size,
    or depthai undistorting, cropping or scaling after an upgrade all change one of these."""
    dev = meta.get("device_id")
    if dev != calib.device_id:
        return (
            f"not calibrated for this frame: it comes from camera {dev}, "
            f"the calibration is of camera {calib.device_id}"
        )
    w, h = meta.get("w"), meta.get("h")
    if (w, h) != (calib.width, calib.height):
        return (
            f"not calibrated for this frame: it is {w}x{h}, "
            f"the calibration is for {calib.width}x{calib.height}"
        )
    geometry = meta.get("geometry")
    if geometry != "raw":
        return (
            f"not calibrated for this frame: it is the {geometry} image, not the raw one the "
            "calibration was solved in"
        )
    K = _array(meta.get("K"), (3, 3))
    if K is None or not (np.abs(K - calib.K) <= K_RTOL * np.maximum(np.abs(calib.K), 1.0)).all():
        return "not calibrated for this frame: its intrinsics (K) differ from the calibration's"
    try:
        dist = og.pad_dist(meta.get("dist"))
    except (TypeError, ValueError):
        dist = None
    if dist is None or not (np.abs(dist - calib.dist) <= DIST_ATOL).all():
        return (
            "not calibrated for this frame: its distortion coefficients differ from the "
            "calibration's"
        )
    why = frame_geometry_mismatch(
        calib.K, calib.dist, calib.width, calib.height, meta.get("frame_geometry")
    )
    return f"not calibrated for this frame: {why}" if why else None
