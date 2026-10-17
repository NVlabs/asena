"""Frame-tagged point arrays, so mixing frames is an exception not a drift.

WHY THIS EXISTS. The geometry bugs of the G1 nav lane are one bug — *which
frame is this in?* — and each one is silent:

  * levelling applied before the extrinsic translation drags the scene
    0.16 m sideways under body lean (lidar_obstacles.lidar_to_body)
  * a left-handed publisher read as FLU mirrors the world
    (LidarExtrinsic.flip_y)
  * a capture anchor stamped at reply time instead of at the frame labels
    waypoints with a pose reached later (nav_facade._pose_at_age)
  * obstacle points in the CURRENT body frame get checked against waypoints in
    the ANCHOR frame (nav_facade._cloud_to_anchor)

None of these raises or shows in a screenshot; one shows only when the cloud is
overlaid on a panorama. The reason is that a cloud in the lidar frame, the body
frame and the anchor frame are all ``np.ndarray`` of shape (N, 2), so nothing in
the program can tell them apart.

This module makes the frame part of the value. It is deliberately thin — a tag,
a checked unwrap, and a re-tag that transforms are expected to call — because
the goal is to catch the mix at the seam, not to build a coordinate-system
library. `lidar_obstacles` already documents its frames carefully in prose; this
makes that prose executable.

WHAT IT DOES NOT DO. It does not know how to convert between frames: that needs
an extrinsic or a pose the caller has and this module does not. `retag` is
therefore unchecked BY DESIGN and is the one place to be careful — it exists so
a transform can say "I have done the maths, this is now anchor-frame", and it is
correct only if the maths above it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ANCHOR", "BODY", "LIDAR", "WORLD", "Framed", "FrameError"]

#: Raw sensor frame, as the publisher emits it. NOT necessarily right-handed —
#: rt/utlidar/cloud_livox_mid360 puts +y to the RIGHT, and the Mid-360 on this
#: G1 is mounted upside down. See lidar_obstacles.
LIDAR = "lidar"
#: Floor-referenced FLU at the CURRENT pose: +x forward, +y left, +z up, origin
#: on the floor beneath the sensor. What obstacle_cloud produces.
BODY = "body"
#: Floor-referenced FLU at the pose the CAMERA FRAME was taken at. The frame a
#: proposed chunk's waypoints are expressed in, and therefore the frame a
#: feasibility check must happen in.
ANCHOR = "anchor"
#: Odometry world frame.
WORLD = "world"


class FrameError(ValueError):
    """A point set was used in a frame it is not expressed in."""


@dataclass(frozen=True)
class Framed:
    """An (N, D) point array that knows which frame it is in."""

    a: np.ndarray
    frame: str

    def __post_init__(self) -> None:
        arr = np.asarray(self.a)
        if arr.ndim != 2:
            raise FrameError(f"expected (N, D), got shape {arr.shape}")
        object.__setattr__(self, "a", arr)

    def __len__(self) -> int:
        return int(self.a.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.a.shape[0] == 0

    def require(self, frame: str) -> np.ndarray:
        """The raw array, but only if it is in ``frame``. Otherwise raise.

        This is the enforcement point. Call it at the moment the points meet
        something else geometric — a trajectory, a grid, an extrinsic — rather
        than on the way in, so the error names the seam that is actually wrong.
        """
        if self.frame != frame:
            raise FrameError(
                f"points are in the {self.frame!r} frame, {frame!r} required. "
                "Transform them instead of unwrapping — mixing frames here is "
                "a silent metre-scale error, not a type nit.")
        return self.a

    def retag(self, frame: str) -> Framed:
        """Assert a NEW frame after transforming the coordinates yourself.

        Unchecked on purpose: this module cannot verify the maths, only carry
        the claim. Use it in one place per transform, right where the arithmetic
        happens, so the claim sits next to its justification.
        """
        return Framed(self.a, frame)

    def replace(self, a: np.ndarray) -> Framed:
        """Same frame, different points (filtering, projection to xy)."""
        return Framed(a, self.frame)
