"""Map-frame normalization for the SLAM lane.

The arise_slam map frame is the INITIAL pose its init converges to — and that
init is BISTABLE on this inverted-mount rig. Most runs land the documented
z-DOWN frame (floor at +0.55); observed on the robot (the first run
after a battery swap): a run can land z-UP (floor at −0.5), which turns the
whole rendered world upside down AND silently corrupts the slam_map grid
(the bridge's floor/band/height math is z-down-specific).

The two outcomes differ by a rotation of pi about x — the same involution as
capra.nav.slam_frame's FLU flip: (x, -y, -z). This module is the pure math;
the bridge detects the landed orientation once from early registered scans
(the floor dominates returns on this mount, so the median z sits at ~+0.5 in
the canonical frame and ~-0.5 when the init landed z-up) and, when flipped,
applies the involution to every map-frame message BEFORE it reaches the wire.
Consumers keep exactly one convention to reason about.

No ROS imports — unit-tested from the repo (tests/test_frame_norm.py); the
bridge imports it beside itself on the Thor.
"""

from __future__ import annotations

import numpy as np

#: |median z| below this is too ambiguous to call — keep sampling.
DECIDE_MIN_ABS = 0.2
#: scans to sample before deciding (matches GlobalMap's floor lock).
DECIDE_SAMPLES = 8


def flip_pts(xyz: np.ndarray) -> np.ndarray:
    """Rotate points pi about x: (x, -y, -z). Returns a new array."""
    out = np.array(xyz, np.float32, copy=True)
    out[:, 1] = -out[:, 1]
    out[:, 2] = -out[:, 2]
    return out


def flip_quat_xyzw(q: list[float] | tuple[float, ...]) -> list[float]:
    """Left-compose the pi-about-x rotation: q' = q_flip (x) q, xyzw order.

    q_flip = (1, 0, 0, 0), so q' = (qw, -qz, qy, -qx). Left multiplication is
    the world-side flip (p_canonical = F p_raw => R_c = F R_raw)."""
    return [q[3], -q[2], q[1], -q[0]]


class FrameNorm:
    """Decides once whether the landed map frame needs the involution.

    feed() one median-z per early registered scan; ``flip`` stays None until
    the decision, True when the init landed z-up (normalize), False when it
    landed the canonical z-down (pass through)."""

    def __init__(self) -> None:
        self.flip: bool | None = None
        self._samples: list[float] = []

    def feed(self, z_median: float) -> str | None:
        """Returns a log-worthy message when the decision lands, else None."""
        if self.flip is not None:
            return None
        self._samples.append(float(z_median))
        if len(self._samples) < DECIDE_SAMPLES:
            return None
        med = float(np.median(self._samples))
        if abs(med) < DECIDE_MIN_ABS:
            # ambiguous (robot boxed in by tall structure?) — canonical
            # assumption, said loudly: a wrong silent guess here inverts
            # the world for every consumer.
            self.flip = False
            return (f"map-frame orientation AMBIGUOUS (median z {med:+.2f}) "
                    "— assuming canonical z-down; verify the deck")
        self.flip = med < 0.0
        return (f"map frame landed z-{'UP — normalizing to z-down' if self.flip else 'down (canonical)'}"
                f" (median z {med:+.2f})")
