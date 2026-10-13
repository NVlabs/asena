"""The head OAK's lens and what a pixel means in torso_link — numpy only.

One camera model for everything that reads the head OAK's CAM_A image: the calibration loader
(capra.sensors.head_oak_calib), the device tools that point in a pinned frame, and the overlay that
draws the predicted jaws. It must agree with the model the calibration solve fitted in, which is cv2's
(backends/g1_real/head_calib/solve.py hands cv2 the whole dist vector), so it is OpenCV's model to
the last term:

    x, y      ideal normalised coordinates, X/Z and Y/Z in the OpenCV optical frame
              (x right, y down, z forward)
    dist      k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tauX tauY — depthai's Perspective model;
              4, 5, 8 or 12 coefficients are zero-padded to 14, as OpenCV does
    pixel     u = fx * xd + cx, v = fy * yd + cy, integer (u, v) at pixel centres. K[0, 1] is
              ignored, because cv2.projectPoints and cv2.undistortPoints ignore it (depthai
              reports 0 there)

numpy only — no cv2, scipy, PIL or mujoco — because the jailed agent imports capra through
PYTHONPATH alone (scripts/coding_agent/harness.py:197) and the Thor's venv has no OpenCV.

WHY THE INVERSE IS NEWTON (measured against cv2 4.13.0 on the OAK-D-W's own
coefficients, 1280x800): cv2.undistortPoints' default of 5 fixed-point iterations is up to 39.5 px
wrong at the corners, which sit 75-76.5 degrees off-axis. OpenCV's fixed point does converge there,
but needs 44-47 iterations for 0.01 px. Three fixed-point steps seed a Newton solve on the 2x2
Jacobian, which is within 1e-9 px of every pixel of the frame after 8 iterations (the forward
model then matches cv2.projectPoints to 5e-13 px); it agrees with
cv2.undistortPointsIter(COUNT|EPS, 200, 1e-12) to 1e-8 px.

WHY A PIXEL CAN HAVE NO RAY: with non-zero prism terms the model can fold inside the frame. A
synthetic set with s = [2e-3, -5e-4, -1.5e-3, 3e-4] and tau = [0.02, -0.015] folds at 73.7
degrees, so pixels in columns 1228-1279 have no preimage at all (cv2's iterated inverse fails
there too). A pixel can also have a preimage only past a fold: k1 = -1 alone (r_d = r - r^3,
folding at r = 0.577) sends pixel (0, 388.3) to x = 1.354, which round-trips to 4e-12 px but
points the wrong way. An answer counts only when the straight segment to it from the optical axis
crosses no fold (_on_axis_branch). undistort() returns NaN for both kinds, and invertibility() is
the load-time check over the whole frame.

Depth, planes and uncertainty follow: a robust depth window, a RANSAC plane with a least-squares
refit, a ray-plane cut, a box standing on a plane, and the covariance of a point, first in the
camera and then in torso_link. No refusal prose lives here: this module returns numbers and NaN,
and the tools own the wording.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "DIST_LENGTHS",
    "IQR_TO_SIGMA",
    "MIXED_SPREAD_M",
    "box_on_plane",
    "cov_cam",
    "cov_torso",
    "depth_window",
    "distort",
    "fit_plane",
    "invertibility",
    "local_jacobian",
    "local_scale",
    "off_axis_deg",
    "pad_dist",
    "pixel_ray",
    "project",
    "quat_wxyz_to_R",
    "ray_plane",
    "stereo_sigma_z",
    "tilt_matrix",
    "to_depth_pixel",
    "undistort",
    "up_in_torso",
]

#: coefficient counts OpenCV accepts; shorter vectors are zero-padded to 14
DIST_LENGTHS = (4, 5, 8, 12, 14)

#: the interquartile range of a normal sample is 1.349 sigma. On one surface's window (normal
#: noise, or a uniform ramp of depth) IQR / 1.349 equals 1.4826 x MAD; see depth_window for why
#: the IQR is the one used
IQR_TO_SIGMA = 1.349

#: a depth window whose spread exceeds this straddles more than one surface (or one surface at a
#: grazing angle): its median is not one point's depth
MIXED_SPREAD_M = 0.015

#: the inverse's per-pixel stop: far below any tolerance a caller passes, and above the ~1e-12 px
#: floor of double precision at 1280 px
_EPS_PX = 1e-9

#: OpenCV fixed-point steps before Newton takes over (they bring the corners inside Newton's basin)
_SEED_STEPS = 3

#: samples t = 1/n.. 1 of the segment from the optical axis to an answer, for the fold test. On
#: every lens the tests carry (the OAK's, the mild and strong prism sets, k1 = -1) a fold, once
#: crossed, never closes again out to 89.7 degrees (720 directions, r to 200), so the answer's own
#: Jacobian decides: n = 1 rejects what 4096 samples reject on the 4 px grid (measured). The interior samples are for a lens whose bad band closes again (k1 = -1 with k2 =
#: 0.4: det < 0 for r in (0.707, 1) only): n of them see a band of normalised width w for every
#: answer out to n * w, which at 64 is any band wider than 0.066 out to the corners' r = 4.2 (76.5
#: degrees). The cost is n Jacobians per pixel: invertibility() on the 8 px grid went from 7 to 29
#: ms for the OAK's lens (M-series Mac), once per calibration file
_BRANCH_SAMPLES = 64


# ---- the camera model -----------------------------------------------------------------------


def pad_dist(dist) -> np.ndarray:
    """The distortion vector as the 14 OpenCV coefficients (k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4
    tauX tauY), zero-padding a 4, 5, 8 or 12 coefficient one exactly as OpenCV does. Any other
    length is a ValueError."""
    d = np.asarray(dist, dtype=np.float64).ravel()
    if d.size not in DIST_LENGTHS:
        raise ValueError(f"a distortion vector has 4, 5, 8, 12 or 14 coefficients, not {d.size}")
    out = np.zeros(14)
    out[: d.size] = d
    return out


def tilt_matrix(tau_x: float, tau_y: float) -> np.ndarray:
    """OpenCV's computeTiltProjectionMatrix (calib3d/distortion_model.hpp): the sensor-tilt
    homography applied after the radial, tangential and prism terms."""
    cx, sx, cy, sy = math.cos(tau_x), math.sin(tau_x), math.cos(tau_y), math.sin(tau_y)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]])
    rot_y = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
    rxy = rot_y @ rot_x
    proj_z = np.array([[rxy[2, 2], 0.0, -rxy[0, 2]], [0.0, rxy[2, 2], -rxy[1, 2]], [0.0, 0.0, 1.0]])
    return proj_z @ rxy


def _as_n2(a) -> np.ndarray:
    """(N, 2) float64 from one point or many."""
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(-1, 2)


def _rtp(x, y, k):
    """Radial (rational), tangential and thin-prism terms: ideal -> distorted, before the tilt."""
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = k[:12]
    r2 = x * x + y * y
    r4 = r2 * r2
    rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2) / (1.0 + k4 * r2 + k5 * r4 + k6 * r4 * r2)
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r4
    return xd, yd


def _rtp_jacobian(x, y, k):
    """d(xd, yd)/d(x, y) of _rtp, element-wise: (a11, a12, a21, a22)."""
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = k[:12]
    r2 = x * x + y * y
    r4 = r2 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r4 * r2
    rad = num / den
    drad = (
        (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4) * den - num * (k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4)
    ) / (den * den)  # d rad / d r2
    dsx = s1 + 2.0 * s2 * r2  # d(s1 r2 + s2 r4) / d r2
    dsy = s3 + 2.0 * s4 * r2
    a11 = rad + 2.0 * x * x * drad + 2.0 * p1 * y + 6.0 * p2 * x + 2.0 * x * dsx
    a12 = 2.0 * x * y * drad + 2.0 * p1 * x + 2.0 * p2 * y + 2.0 * y * dsx
    a21 = 2.0 * x * y * drad + 2.0 * p1 * x + 2.0 * p2 * y + 2.0 * x * dsy
    a22 = rad + 2.0 * y * y * drad + 6.0 * p1 * y + 2.0 * p2 * x + 2.0 * y * dsy
    return a11, a12, a21, a22


def _homography(T, x, y):
    """(x, y) through a 3x3 homography, dividing by the third row as OpenCV does (by 1 if 0)."""
    a = T[0, 0] * x + T[0, 1] * y + T[0, 2]
    b = T[1, 0] * x + T[1, 1] * y + T[1, 2]
    c = T[2, 0] * x + T[2, 1] * y + T[2, 2]
    inv = np.where(c != 0.0, 1.0 / np.where(c != 0.0, c, 1.0), 1.0)
    return a * inv, b * inv


def _tilted(k) -> bool:
    return bool(k[12] != 0.0 or k[13] != 0.0)


def distort(xy, dist) -> np.ndarray:
    """Ideal normalised (N, 2) -> distorted normalised (N, 2), tilt included: the part of
    cv2.projectPoints between the rigid transform and K."""
    k = pad_dist(dist)
    p = _as_n2(xy)
    xd, yd = _rtp(p[:, 0], p[:, 1], k)
    if _tilted(k):
        xd, yd = _homography(tilt_matrix(k[12], k[13]), xd, yd)
    return np.stack([xd, yd], axis=1)


def _to_pixels(xyd: np.ndarray, K) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return np.stack([K[0, 0] * xyd[:, 0] + K[0, 2], K[1, 1] * xyd[:, 1] + K[1, 2]], axis=1)


def project(p_cam, K, dist) -> tuple[np.ndarray, np.ndarray]:
    """Camera-optical points (N, 3) -> pixels (N, 2) in the raw, distorted image, and a bool (N,)
    mask of the points in front of the camera. A point at or behind the camera plane gets NaN."""
    p = np.asarray(p_cam, dtype=np.float64).reshape(-1, 3)
    in_front = p[:, 2] > 1e-9
    z = np.where(in_front, p[:, 2], np.nan)
    return _to_pixels(distort(p[:, :2] / z[:, None], dist), K), in_front


def _invert(uv, K, dist, max_iter: int = 30):
    """The inverse and its evidence: (xy (N, 2), iterations (N,), round trip in px (N,)). Nothing
    is NaN-ed here; _solve decides."""
    uv = _as_n2(uv)
    K = np.asarray(K, dtype=np.float64)
    k = pad_dist(dist)
    xt = (uv[:, 0] - K[0, 2]) / K[0, 0]
    yt = (uv[:, 1] - K[1, 2]) / K[1, 1]
    if _tilted(k):  # undo the tilt first, as OpenCV does; the rest is solved before it
        xt, yt = _homography(np.linalg.inv(tilt_matrix(k[12], k[13])), xt, yt)
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = k[:12]
    x, y = xt.copy(), yt.copy()
    n_it = np.zeros(len(uv), dtype=int)
    done = np.zeros(len(uv), dtype=bool)

    def round_trip(x, y):
        back = _to_pixels(distort(np.stack([x, y], axis=1), k), K)
        return np.hypot(back[:, 0] - uv[:, 0], back[:, 1] - uv[:, 1])

    resid = np.full(len(uv), np.inf)
    with np.errstate(all="ignore"):
        for i in range(max_iter):
            if i < _SEED_STEPS:  # OpenCV's fixed point (cvUndistortPointsInternal)
                r2 = x * x + y * y
                icdist = (1.0 + ((k6 * r2 + k5) * r2 + k4) * r2) / (
                    1.0 + ((k3 * r2 + k2) * r2 + k1) * r2
                )
                dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r2 * r2
                dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r2 * r2
                xn, yn = (xt - dx) * icdist, (yt - dy) * icdist
            else:  # Newton on the 2x2 Jacobian
                fx_, fy_ = _rtp(x, y, k)
                ex, ey = fx_ - xt, fy_ - yt
                a11, a12, a21, a22 = _rtp_jacobian(x, y, k)
                det = a11 * a22 - a12 * a21
                xn = x - (a22 * ex - a12 * ey) / det
                yn = y - (a11 * ey - a21 * ex) / det
            # a step that blew up keeps the last finite guess: the round trip then fails it
            ok = np.isfinite(xn) & np.isfinite(yn) & ~done
            x = np.where(ok, xn, x)
            y = np.where(ok, yn, y)
            n_it = np.where(done, n_it, i + 1)
            resid = round_trip(x, y)
            done |= resid < _EPS_PX
            if done.all():
                break
    return np.stack([x, y], axis=1), n_it, resid


def _on_axis_branch(xy, k, n: int = _BRANCH_SAMPLES) -> np.ndarray:
    """True (N,) where the straight segment from the optical axis (xy = 0, where the Jacobian is
    the identity) to xy crosses no fold of the pre-tilt model: at t xy for t = 1/n, 2/n .. 1 its
    Jacobian has det > 0 AND trace > 0, i.e. both eigenvalues keep a positive real part. The tilt
    is undone exactly before the solve, so the fold question is the pre-tilt map's.

    Not det at the answer alone: with k1 = -1 pixel (0, 388.3) solves
    to x = 1.354, past both r = 0.577 (d r_d / d r = 0) and r = 1 (r_d / r = 0), so both
    eigenvalues are negative and det is +3.7 — the old rule took it. The answer is tried first
    (t = 1), which drops every past-a-fold answer on the tests' lenses at once, then the rest of
    the segment on the rows still standing."""
    xy = _as_n2(xy)
    idx = np.flatnonzero(np.isfinite(xy).all(axis=1))
    x, y = xy[idx, 0], xy[idx, 1]
    with np.errstate(all="ignore"):
        for i in range(n, 0, -1):
            t = i / n
            a11, a12, a21, a22 = _rtp_jacobian(t * x, t * y, k)
            good = (a11 * a22 - a12 * a21 > 0.0) & (a11 + a22 > 0.0)
            if not good.all():
                idx, x, y = idx[good], x[good], y[good]
                if not idx.size:
                    break
    out = np.zeros(len(xy), dtype=bool)
    out[idx] = True
    return out


def _solve(uv, K, dist, tol_px: float, max_iter: int = 30):
    """undistort's and invertibility's one verdict: (xy (N, 2), round trip in px (N,), ok (N,)),
    ok where the round trip is below tol_px and the answer is on the optical axis's branch."""
    xy, _, resid = _invert(uv, K, dist, max_iter)
    ok = np.isfinite(resid) & (resid < tol_px)
    ok[ok] = _on_axis_branch(xy[ok], pad_dist(dist))
    return xy, resid, ok


def undistort(uv, K, dist, tol_px: float = 0.01, max_iter: int = 30) -> np.ndarray:
    """Raw pixels (N, 2) -> ideal normalised (N, 2): three OpenCV fixed-point steps, then Newton.
    A row is NaN when the pixel has no ray: the round trip |distort(undistort(px)) - px| is not
    below tol_px after max_iter, or the answer lies past a fold of the model (the segment to it
    from the optical axis crosses a fold, _on_axis_branch: it is a mirror branch, not the lens)."""
    xy, _, ok = _solve(uv, K, dist, tol_px, max_iter)
    xy[~ok] = np.nan
    return xy


def pixel_ray(uv, K, dist) -> np.ndarray:
    """Raw pixels (N, 2) -> rays (N, 3) in the optical frame, scaled to z = 1 (NOT unit length):
    the point at depth z along the pixel is z * ray. NaN rows where the pixel has no ray."""
    xy = undistort(uv, K, dist)
    return np.column_stack([xy, np.where(np.isfinite(xy).all(axis=1), 1.0, np.nan)])


def local_jacobian(uv, K, dist) -> np.ndarray:
    """d(u, v)/d(x, y) at each pixel's ray (N, 2, 2): how many pixels one unit of normalised
    image plane is, per direction, at that spot of the distorted image. NaN where no ray."""
    K = np.asarray(K, dtype=np.float64)
    k = pad_dist(dist)
    xy = undistort(uv, K, dist)
    x, y = xy[:, 0], xy[:, 1]
    a11, a12, a21, a22 = _rtp_jacobian(x, y, k)
    J = np.stack([np.stack([a11, a12], -1), np.stack([a21, a22], -1)], -2)
    if _tilted(k):  # chain rule through the tilt homography (a/c, b/c)
        T = tilt_matrix(k[12], k[13])
        xd, yd = _rtp(x, y, k)
        a = T[0, 0] * xd + T[0, 1] * yd + T[0, 2]
        b = T[1, 0] * xd + T[1, 1] * yd + T[1, 2]
        c = T[2, 0] * xd + T[2, 1] * yd + T[2, 2]
        Jt = (
            np.stack(
                [
                    np.stack([T[0, 0] * c - a * T[2, 0], T[0, 1] * c - a * T[2, 1]], -1),
                    np.stack([T[1, 0] * c - b * T[2, 0], T[1, 1] * c - b * T[2, 1]], -1),
                ],
                -2,
            )
            / (c * c)[:, None, None]
        )
        J = Jt @ J
    return np.array([[K[0, 0], 0.0], [0.0, K[1, 1]]]) @ J


def local_scale(uv, K, dist) -> np.ndarray:
    """The local image scale at each pixel (N, 2): the singular values of local_jacobian, largest
    first, in px per unit of normalised image plane. A pinhole's is (fx, fy) everywhere; this
    lens gives (567.2, 567.1) at the centre, (520.5, 442.0) at the reach pixel (899, 296)
    and about 190 x 35 in the corners — so 1 px of pointing is 1/scale per metre of depth."""
    J = local_jacobian(uv, K, dist)
    out = np.full((len(J), 2), np.nan)
    ok = np.isfinite(J).all(axis=(1, 2))
    if ok.any():
        out[ok] = np.linalg.svd(J[ok], compute_uv=False)
    return out


def off_axis_deg(uv, K, dist) -> np.ndarray:
    """The angle between each pixel's ray and the optical axis, in degrees (N,); NaN where no
    ray. The factory model is extrapolating well past about 60 degrees (the device reports a
    127 degree diagonal; the model puts the corners at 75-76.5 degrees off-axis)."""
    xy = undistort(uv, K, dist)
    return np.degrees(np.arctan(np.hypot(xy[:, 0], xy[:, 1])))


def invertibility(K, dist, w: int, h: int, step: int = 8, tol_px: float = 0.01) -> dict:
    """Invert a grid over the whole w x h frame (every `step` px, plus the last row and column)
    and report {max_roundtrip_px (over the pixels that inverted), n_failed, n, failed_uv (M, 2)}.
    Run once when a calibration is loaded: a lens that folds inside its own frame has pixels no
    ray can explain, and a pointing tool must not guess there."""
    us = np.unique(np.r_[np.arange(0, w, step), w - 1]).astype(np.float64)
    vs = np.unique(np.r_[np.arange(0, h, step), h - 1]).astype(np.float64)
    uu, vv = np.meshgrid(us, vs)
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    _, resid, ok = _solve(uv, K, dist, tol_px)
    return {
        "max_roundtrip_px": float(resid[ok].max()) if ok.any() else float("nan"),
        "n_failed": int((~ok).sum()),
        "n": int(len(uv)),
        "failed_uv": uv[~ok],
    }


def to_depth_pixel(uv, K, dist, K_d, dist_d) -> np.ndarray:
    """Colour pixels (N, 2) -> the depth image's pixels (N, 2): the colour pixel's ray, projected
    with the depth frame's OWN K and dist. Exact whether the aligned depth is raw (the same K and
    dist: the identity) or pinhole (zero dist); it never assumes the two grids coincide, because
    which one depthai's ImageAlign produces is unknown until measured."""
    return project(pixel_ray(uv, K, dist), K_d, dist_d)[0]


# ---- depth and planes -----------------------------------------------------------------------


def _span(c: float, half: float) -> tuple[int, int]:
    """Inclusive integer pixel range whose centres lie within c +- half (at least c's pixel)."""
    lo, hi = math.ceil(c - half), math.floor(c + half)
    if lo > hi:
        lo = hi = math.floor(c + 0.5)
    return lo, hi


def depth_window(
    depth_mm,
    center_d=None,
    box_d=None,
    half: int = 4,
    box_frac: float = 0.4,
    zmin_m: float = 0.15,
    zmax_m: float = 1.5,
) -> dict:
    """The depth of one spot of an (H, W) depth image in mm (0 = no depth), robustly.

    Give EITHER center_d = (u, v), a depth pixel, for the (2 half + 1)^2 window around the pixel
    it falls in, OR box_d = (u0, v0, u1, v1) for the central box_frac of the box along each side.
    Depths outside [zmin_m, zmax_m] do not count. Returns {z_m: the median, spread_m: the
    interquartile range / IQR_TO_SIGMA, valid_frac: counted / in-image window pixels, n: counted,
    mixed: spread_m > MIXED_SPREAD_M, window: (u0, v0, u1, v1) inclusive, clipped to the image}.
    With nothing counted, z_m and spread_m are NaN.

    Why the IQR and not 1.4826 x MAD: on one surface they agree, but the MAD cannot see a second
    surface that holds less than half the window — the median sits on the majority and so do
    half the deviations. On a synthetic bag 0.41 m away with the counter 0.59 m behind its edge,
    a window straddling that edge peaked at 13 mm of MAD spread (never mixed); the IQR
    flags any second surface holding a quarter of the window, i.e. every window within ~2 px of
    a depth edge, where 1 px of pointing error decides which surface the point is on."""
    d = np.asarray(depth_mm)
    if d.ndim != 2:
        raise ValueError(f"depth_mm must be one (H, W) image, not shape {d.shape}")
    if (center_d is None) == (box_d is None):
        raise ValueError("give exactly one of center_d or box_d")
    H, W = d.shape
    empty = {"z_m": float("nan"), "spread_m": float("nan"), "valid_frac": 0.0, "n": 0}
    if center_d is not None:
        cu, cv = (float(c) for c in np.asarray(center_d, dtype=np.float64).ravel()[:2])
        if not (math.isfinite(cu) and math.isfinite(cv)):
            return {**empty, "mixed": False, "window": None}
        iu, iv = math.floor(cu + 0.5), math.floor(cv + 0.5)  # the pixel the point falls in
        u0, u1, v0, v1 = iu - half, iu + half, iv - half, iv + half
    else:
        bu0, bv0, bu1, bv1 = (float(c) for c in np.asarray(box_d, dtype=np.float64).ravel()[:4])
        if not all(math.isfinite(c) for c in (bu0, bv0, bu1, bv1)):
            return {**empty, "mixed": False, "window": None}
        u0, u1 = _span((bu0 + bu1) / 2.0, abs(bu1 - bu0) * box_frac / 2.0)
        v0, v1 = _span((bv0 + bv1) / 2.0, abs(bv1 - bv0) * box_frac / 2.0)
    u0, u1, v0, v1 = max(u0, 0), min(u1, W - 1), max(v0, 0), min(v1, H - 1)
    if u0 > u1 or v0 > v1:
        return {**empty, "mixed": False, "window": None}
    win = d[v0 : v1 + 1, u0 : u1 + 1].astype(np.float64) / 1000.0
    z = win[(win >= zmin_m) & (win <= zmax_m)]
    window = (u0, v0, u1, v1)
    if z.size == 0:
        return {**empty, "mixed": False, "window": window}
    q25, med, q75 = (float(q) for q in np.percentile(z, [25.0, 50.0, 75.0]))
    spread = (q75 - q25) / IQR_TO_SIGMA
    return {
        "z_m": med,
        "spread_m": spread,
        "valid_frac": float(z.size / win.size),
        "n": int(z.size),
        "mixed": bool(spread > MIXED_SPREAD_M),
        "window": window,
    }


def stereo_sigma_z(z_m, fx_mono: float, baseline_m: float, disp_sigma_px: float = 0.2):
    """1-sigma of a stereo depth from its disparity noise: z^2 * sigma_d / (fx_mono * baseline).
    fx_mono is the rectified mono focal length at the resolution the disparity was matched in."""
    return np.asarray(z_m, dtype=np.float64) ** 2 * disp_sigma_px / (fx_mono * baseline_m)


def quat_wxyz_to_R(q) -> np.ndarray:
    """A (w, x, y, z) quaternion -> its 3x3 rotation matrix (normalised first). For the body
    wire's quat_wxyz that is R_world<-pelvis: a pelvis vector v is R @ v in the world.

    A ValueError unless q is 4 finite numbers with a norm above 1e-9: the wire's quat_wxyz is all
    zeros before the IMU's first packet and empty without an IMU (sonic/remote.py), and normalising
    either gives a NaN rotation that every level test downstream would pass."""
    q = np.asarray(q, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(q)) if q.size == 4 else 0.0
    if not (np.isfinite(norm) and norm > 1e-9):
        raise ValueError(f"not a rotation quaternion (w, x, y, z): {q.tolist()}")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def up_in_torso(R_body_torso, quat_wxyz) -> np.ndarray:
    """The world's up in torso_link (3,): R^T @ R_pelvis^T @ e_z.

    R_body_torso is upper_body.torso_frame(q17)["R"] (its columns are the torso's axes in the
    levelled body frame, which is the pelvis frame: the keyframe's pelvis is level), and quat_wxyz
    the body wire's pelvis IMU. torso_frame alone assumes a level pelvis — 7.9 degrees of lean at
    SONIC_IDLE — while a 3 degree pelvis pitch makes it 10.8, so a plane's up takes both. A
    quaternion that is no rotation is quat_wxyz_to_R's ValueError."""
    R = np.asarray(R_body_torso, dtype=np.float64).reshape(3, 3)
    up_pelvis = quat_wxyz_to_R(quat_wxyz).T @ np.array([0.0, 0.0, 1.0])
    up = R.T @ up_pelvis
    return up / np.linalg.norm(up)


def _unit(v) -> np.ndarray | None:
    """v (3,) scaled to unit length, or None when it is not finite or shorter than 1e-9: the
    plane helpers' `up` is their level test, and a NaN up fails every `<` comparison, so it has to
    be refused here rather than let through."""
    v = np.asarray(v, dtype=np.float64).ravel()
    if v.size != 3:
        return None
    norm = float(np.linalg.norm(v))
    if not (np.isfinite(norm) and norm >= 1e-9):
        return None
    return v / norm


def fit_plane(
    points,
    up,
    max_tilt_deg: float = 20.0,
    thresh_m: float = 0.005,
    iters: int = 200,
    seed: int = 0,
) -> dict | None:
    """A plane n . p + d = 0 through (N, 3) points, n pointing along `up` and at most max_tilt_deg
    from it: deterministic RANSAC (seeded; the same points give the same plane), then a
    least-squares refit on the inliers. Returns {n (3,), d, inlier_frac, tilt_deg} or None when no
    candidate is level enough, there are fewer than 3 finite points, or `up` is not a finite,
    non-zero vector. The level tests are written `not (n . u >= cos_max)` so that a NaN fails
    them."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    P = P[np.isfinite(P).all(axis=1)]
    u = _unit(up)
    if len(P) < 3 or u is None:
        return None
    cos_max = math.cos(math.radians(max_tilt_deg))
    idx = np.random.default_rng(seed).integers(0, len(P), size=(iters, 3))
    best, best_count = None, 0
    for i0, i1, i2 in idx:
        n = np.cross(P[i1] - P[i0], P[i2] - P[i0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue  # a repeated or collinear sample
        n = n / norm
        if n @ u < 0:
            n = -n
        if not (n @ u >= cos_max):
            continue
        d = -float(n @ P[i0])
        count = int((np.abs(P @ n + d) < thresh_m).sum())
        if count > best_count:
            best, best_count = (n, d), count
    if best is None:
        return None
    n, d = best
    inl = np.abs(P @ n + d) < thresh_m
    c = P[inl].mean(axis=0)
    n = np.linalg.svd(P[inl] - c, full_matrices=False)[2][-1]
    if n @ u < 0:
        n = -n
    if not (n @ u >= cos_max):
        return None
    d = -float(n @ c)
    inl = np.abs(P @ n + d) < thresh_m
    return {
        "n": n,
        "d": d,
        "inlier_frac": float(inl.mean()),
        "tilt_deg": math.degrees(math.acos(min(1.0, float(n @ u)))),
    }


def ray_plane(ray, n, d) -> dict | None:
    """Where a ray from the camera centre meets the plane n . p + d = 0 (both in the camera frame):
    {t (the point is t * ray; t is the depth for a z = 1 ray), point (3,), grazing_deg (the angle
    between the ray and the plane's surface)}; None when the ray runs parallel to the plane or
    meets it behind the camera, or n is zero, or anything is not finite. n need not be unit:
    (k n, k d) is the same plane."""
    r = np.asarray(ray, dtype=np.float64).ravel()
    nn = np.asarray(n, dtype=np.float64).ravel()
    s = float(np.linalg.norm(nn))
    if not np.isfinite(s) or s < 1e-12:
        return None
    # both halves by |n|: n alone normalised with d kept is another plane (n = (0, -2, 0),
    # d = 1 met y = 1, not y = 0.5); a caller building (n, d) from `up` and a
    # counter height must not have to know that
    nn, dd = nn / s, float(d) / s
    denom = float(nn @ r)
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return None
    t = -dd / denom
    if not (np.isfinite(t) and t > 0):  # a NaN d fails `t <= 0` open
        return None
    return {
        "t": t,
        "point": t * r,
        "grazing_deg": math.degrees(math.asin(min(1.0, abs(denom) / np.linalg.norm(r)))),
    }


def box_on_plane(ray_bottom, ray_top, n, d, up) -> dict | None:
    """A box standing on the plane n . p + d = 0, seen as the pixel of its bottom-front edge and
    the pixel straight above it on its top-front edge (both rays in the camera frame, `up` the
    world's up there). base is where the bottom ray meets the plane; top is the point of the
    vertical through base closest to the top ray. Returns {base, top, height_m, grasp = base +
    up * height_m / 2 (the middle of the front face), grazing_deg (of the bottom ray on the
    plane), top_miss_m (how far the top ray passes from that vertical: large when the two pixels
    are not one above the other)}; None when the bottom ray misses the plane, the top ray is not
    finite (a pixel with no ray is a NaN row from pixel_ray), `up` is not a finite, non-zero
    vector (lstsq raises on a NaN instead), or the top ray passes at or below the base (height
    <= 0: the two pixels are swapped or not one box, and the grasp point would sit under the
    counter)."""
    hit = ray_plane(ray_bottom, n, d)
    u = _unit(up)
    rt = np.asarray(ray_top, dtype=np.float64).ravel()
    if hit is None or u is None or rt.size != 3 or not np.isfinite(rt).all():
        return None
    base = hit["point"]
    # closest points of s * rt and base + h * u: least squares in (s, h)
    A = np.column_stack([rt, -u])
    (s, h), *_ = np.linalg.lstsq(A, base, rcond=None)
    if not h > 0.0:
        return None
    top = base + h * u
    return {
        "base": base,
        "top": top,
        "height_m": float(h),
        "grasp": base + u * (h / 2.0),
        "grazing_deg": hit["grazing_deg"],
        "top_miss_m": float(np.linalg.norm(s * rt - top)),
    }


# ---- uncertainty ----------------------------------------------------------------------------


def _skew(v) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=np.float64).ravel()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def cov_cam(xy, z_m: float, sigma_z_m: float, sigma_px: float, J2) -> np.ndarray:
    """Covariance (3, 3) of the camera-frame point z * [x, y, 1] measured at one pixel.

    Lateral: an isotropic sigma_px pointing error maps to the normalised plane through the LOCAL
    Jacobian J2 = d(u, v)/d(x, y) (local_jacobian, not fx: at the reach pixel 1 px is 2.26 mm per
    metre of depth, not 1.76), sigma_px^2 (J^T J)^-1, scaled by z^2. Depth: sigma_z along the ray
    [x, y, 1]. The two are independent."""
    x, y = (float(c) for c in np.asarray(xy, dtype=np.float64).ravel()[:2])
    J = np.asarray(J2, dtype=np.float64).reshape(2, 2)
    C = np.zeros((3, 3))
    C[:2, :2] = (float(z_m) ** 2) * (float(sigma_px) ** 2) * np.linalg.inv(J.T @ J)
    r = np.array([x, y, 1.0])
    return C + float(sigma_z_m) ** 2 * np.outer(r, r)


def cov_torso(cov_cam, R_tc, lever_torso, pos_std_m, rot_std_rad) -> np.ndarray:
    """Covariance (3, 3) of the same point in torso_link: R cov R^T + diag(pos_std^2) +
    [l]x diag(rot_std^2) [l]x^T.

    R_tc rotates camera vectors into torso_link (T_torso_cam_optical[:3, :3]); lever_torso is the
    point minus the camera centre, in torso_link; pos_std_m and rot_std_rad are the calibration's
    1-sigma camera position (m) and rotation (rad) per torso axis, scalars or (3,). A small
    rotation dtheta of the camera about its centre moves the point by dtheta x l = -[l]x dtheta.
    Position and rotation are taken as independent, as the calibration reports them."""
    R = np.asarray(R_tc, dtype=np.float64).reshape(3, 3)
    pos = np.broadcast_to(np.asarray(pos_std_m, dtype=np.float64), (3,))
    rot = np.broadcast_to(np.asarray(rot_std_rad, dtype=np.float64), (3,))
    L = _skew(lever_torso)
    return (
        R @ np.asarray(cov_cam, dtype=np.float64).reshape(3, 3) @ R.T
        + np.diag(pos**2)
        + L @ np.diag(rot**2) @ L.T
    )
