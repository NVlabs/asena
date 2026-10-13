"""The X5 on the G1's head: equirect <-> body-frame directions, perspective views, projection.

Measured by fitting the robot's own silhouette in the panorama against the
MuJoCo
model: lens centre 1.47 m above the floor, 0.06 m ahead of the head centre, and the equirect is in
the
CAMERA's frame, not levelled — standing, it sat 2.8° (pitch) and 1.5° (roll) off level. Yaw offset
180.4°: pano column 0 looks backwards. Conventions:

    body frame   x forward, y left, z up, floor at z = 0 (levelled)
    azimuth      atan2(y, x) in degrees, left positive; elevation up positive
    pano (u, v)  u = ((-az + yaw_offset) mod 360) / 360 * W ;  v = (90 - el) / 180 * H
    tilt         Dc = R · D_body with R = rot_y(pitch) · rot_x(roll)
                 (Dc: directions in the pano's frame)

A View is a pinhole image cut from the pano with the SAME body-frame convention (x optical axis,
y left,
z up), so a pixel becomes a body ray and a body point becomes a pixel without any other convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


@dataclass(frozen=True)
class CameraModel:
    """Where the lens is and how the equirect is oriented. Defaults are the measured values."""

    yaw_offset_deg: float = 180.4
    height_m: float = 1.47
    x_offset_m: float = 0.06
    pitch_deg: float = 2.8
    roll_deg: float = 1.5
    width: int = 2880
    height: int = 1440

    @property
    def position(self) -> np.ndarray:
        """Lens centre in the levelled body frame (floor at z = 0)."""
        return np.array([self.x_offset_m, 0.0, self.height_m])

    def R_cam_from_body(self) -> np.ndarray:
        return rot_y(math.radians(self.pitch_deg)) @ rot_x(math.radians(self.roll_deg))

    def uv_from_body_dirs(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame directions (N,3) -> pano pixel coordinates (u, v); floats, u in [0, W)."""
        d = np.asarray(dirs, float).reshape(-1, 3)
        dc = d @ self.R_cam_from_body().T
        az = np.degrees(np.arctan2(dc[:, 1], dc[:, 0]))
        el = np.degrees(np.arctan2(dc[:, 2], np.hypot(dc[:, 0], dc[:, 1])))
        u = ((-az + self.yaw_offset_deg) % 360.0) / 360.0 * self.width
        v = (90.0 - el) / 180.0 * self.height
        return u, v

    def body_dirs_from_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Pano pixel coordinates -> unit directions (N,3) in the body frame."""
        u = np.asarray(u, float).ravel()
        v = np.asarray(v, float).ravel()
        az = np.radians(self.yaw_offset_deg - 360.0 * u / self.width)
        el = np.radians(90.0 - 180.0 * v / self.height)
        dc = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
        return dc @ self.R_cam_from_body()  # D_body = R^T · Dc

    def uv_from_points(self, points_body: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Body-frame points (N,3) -> (u, v, range_m) in the pano."""
        p = np.asarray(points_body, float).reshape(-1, 3) - self.position
        r = np.linalg.norm(p, axis=1)
        u, v = self.uv_from_body_dirs(p / np.maximum(r, 1e-9)[:, None])
        return u, v, r

    def tilted(self, pitch_deg: float, roll_deg: float) -> CameraModel:
        """The same camera with another frame's pano tilt (body IMU + the mount offset)."""
        return CameraModel(
            self.yaw_offset_deg,
            self.height_m,
            self.x_offset_m,
            pitch_deg,
            roll_deg,
            self.width,
            self.height,
        )


@dataclass
class View:
    """A levelled pinhole image cut from the pano. Frame: x optical axis, y left, z up (as the
    body)."""

    image: np.ndarray
    yaw_deg: float
    pitch_deg: float
    hfov_deg: float
    camera: CameraModel
    name: str = ""
    R_body_from_view: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        self.R_body_from_view = rot_z(math.radians(self.yaw_deg)) @ rot_y(
            -math.radians(self.pitch_deg)
        )

    @property
    def size(self) -> tuple[int, int]:
        return int(self.image.shape[1]), int(self.image.shape[0])

    @property
    def focal_px(self) -> float:
        w = self.image.shape[1]
        return (w / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    def ray(self, u, v) -> np.ndarray:
        """Pixel(s) -> unit direction(s) in the body frame. Scalars or arrays."""
        w, h = self.size
        f = self.focal_px
        uu = np.asarray(u, float).ravel()
        vv = np.asarray(v, float).ravel()
        d = np.stack([np.ones_like(uu), -(uu - w / 2.0) / f, -(vv - h / 2.0) / f], 1)
        d /= np.linalg.norm(d, axis=1)[:, None]
        out = d @ self.R_body_from_view.T
        return out[0] if np.isscalar(u) else out

    def project(self, points_body: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Body-frame points (N,3) -> (u, v, in_front); in_front is False behind the camera."""
        w, h = self.size
        f = self.focal_px
        p = np.asarray(points_body, float).reshape(-1, 3) - self.camera.position
        d = p @ self.R_body_from_view  # R^T · p
        front = d[:, 0] > 1e-6
        x = np.where(front, d[:, 0], 1e-6)
        u = w / 2.0 - f * d[:, 1] / x
        v = h / 2.0 - f * d[:, 2] / x
        return u, v, front

    def inside(self, u, v, margin: int = 0) -> np.ndarray:
        w, h = self.size
        return (u >= -margin) & (u < w + margin) & (v >= -margin) & (v < h + margin)


def cut_view(
    pano: np.ndarray | Image.Image,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    hfov_deg: float = 75.0,
    size: tuple[int, int] = (1024, 768),
    camera: CameraModel | None = None,
    name: str = "",
) -> View:
    """A levelled perspective view from the equirect: yaw (body azimuth of the optical axis, left
    positive), pitch (up positive), horizontal field of view. Bilinear sampling, seam-safe."""
    cam = camera or CameraModel()
    img = np.asarray(pano.convert("RGB") if isinstance(pano, Image.Image) else pano)
    if img.shape[1] != cam.width or img.shape[0] != cam.height:
        cam = CameraModel(
            cam.yaw_offset_deg,
            cam.height_m,
            cam.x_offset_m,
            cam.pitch_deg,
            cam.roll_deg,
            int(img.shape[1]),
            int(img.shape[0]),
        )
    w, h = size
    view = View(np.zeros((h, w, 3), np.uint8), yaw_deg, pitch_deg, hfov_deg, cam, name)
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dirs = view.ray(uu.ravel(), vv.ravel())
    pu, pv = cam.uv_from_body_dirs(dirs)
    # pixel centres: pano pixel k covers [k, k+1) -> sample at (pu - 0.5, pv - 0.5) in array indices
    src_u = (pu - 0.5) % cam.width
    src_v = np.clip(pv - 0.5, 0.0, cam.height - 1.0)
    padded = np.concatenate([img, img[:, :2]], axis=1)  # two wrap columns keep the seam bilinear
    coords = np.stack([src_v, src_u])
    out = np.empty((h * w, 3), np.uint8)
    for c in range(3):
        out[:, c] = ndimage.map_coordinates(padded[..., c], coords, order=1, mode="nearest")
    view.image = out.reshape(h, w, 3)
    return view


def standard_views(
    pano,
    camera: CameraModel | None = None,
    n: int = 6,
    hfov_deg: float = 75.0,
    pitch_deg: float = 0.0,
    size: tuple[int, int] = (1024, 768),
) -> list[View]:
    """n views around the horizon starting at the front (yaw 0), left positive: 0, 60, 120, ...
    Named by azimuth so the agent can say 'view az060'."""
    out = []
    for k in range(n):
        yaw = 360.0 * k / n
        yaw = yaw - 360.0 if yaw > 180.0 else yaw
        out.append(
            cut_view(
                pano, yaw, pitch_deg, hfov_deg, size, camera, name=f"az{int(round(yaw)) % 360:03d}"
            )
        )
    return out


def contact_sheet(
    views: list[View], cols: int = 3, thumb_w: int = 640, label: bool = True
) -> Image.Image:
    """Tile views into one labelled image (one Read for the whole surround)."""
    if not views:
        raise ValueError("no views")
    thumbs = []
    for v in views:
        im = Image.fromarray(v.image)
        tw = thumb_w
        th = int(round(im.height * tw / im.width))
        thumbs.append(im.resize((tw, th)))
    tw, th = thumbs[0].size
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for i, (v, im) in enumerate(zip(views, thumbs)):
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(im, (x, y))
        if label:
            txt = (f"{v.name or ''} yaw {v.yaw_deg:+.0f}° pitch {v.pitch_deg:+.0f}° "
                   f"fov {v.hfov_deg:.0f}°")
            dr.rectangle([x, y, x + 8 + 7 * len(txt), y + 16], fill=(0, 0, 0))
            dr.text((x + 4, y + 2), txt, fill=(255, 230, 0))
    return sheet
