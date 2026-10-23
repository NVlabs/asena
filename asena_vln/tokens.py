# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The navigation tokens of ASENA-VLN and their decoding.

The model appends 1343 rows to the Qwen3-VL vocabulary. One response carries two blocks:

    pixel-goal head   u v r f                 the goal is in view (u, v, yaw r, is-last f)
                      a1 n1 a2 n2 ...         no goal in view: (action, run length) pairs
                      <pg_stop>               arrived
    trajectory        <traj_future_start> x1 y1 th1 ... xK yK thK [<stop>] <traj_future_end>

Each trajectory triple is a cumulative pose in the body frame of the query: x forward and
y left in metres, theta a left turn in radians. ``<stop>`` means the route ends inside the
predicted window.

The ids here are local. The model's id is ``base_id + local``, and ``base_id`` is
``asena_base_id`` in the checkpoint config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UniformBins:
    """``num_bins`` equal bins over [lo, hi). Bin i decodes to its centre."""

    lo: float
    hi: float
    num_bins: int

    def decode(self, i: int) -> float:
        i = min(max(int(i), 0), self.num_bins - 1)
        return self.lo + (i + 0.5) * ((self.hi - self.lo) / self.num_bins)


@dataclass(frozen=True)
class GridBins:
    """Bins of width ``step / sub`` centred on 0: every multiple of ``step`` is a bin centre."""

    step: float
    sub: int
    half: int

    @property
    def num_bins(self) -> int:
        return 2 * self.half + 1

    def decode(self, i: int) -> float:
        i = min(max(int(i), 0), self.num_bins - 1)
        return (i - self.half) * (self.step / self.sub)


# The trajectory block. Theta is aligned to the 15-degree turn of the simulator.
X_BINS = UniformBins(lo=-0.25, hi=2.10, num_bins=256)
Y_BINS = UniformBins(lo=-1.10, hi=1.10, num_bins=256)
TH_BINS = GridBins(step=math.radians(15.0), sub=8, half=72)

X_BASE = 0
Y_BASE = X_BASE + X_BINS.num_bins
TH_BASE = Y_BASE + Y_BINS.num_bins
TRAJ_START = TH_BASE + TH_BINS.num_bins
STOP = TRAJ_START + 1
TRAJ_END = TRAJ_START + 2
TRAJ_VOCAB = TRAJ_END + 1

# The pixel-goal block follows the trajectory block.
N_U, N_V, N_R, N_VIEW, N_LAST, N_ACT, N_RUN = 128, 512, 24, 4, 2, 4, 8
U_BASE = TRAJ_VOCAB
V_BASE = U_BASE + N_U
R_BASE = V_BASE + N_V
VIEW_BASE = R_BASE + N_R
LAST_BASE = VIEW_BASE + N_VIEW
PG_STOP = LAST_BASE + N_LAST
ACT_BASE = PG_STOP + 1
RUN_BASE = ACT_BASE + N_ACT

#: u and v are normalised to 0..1000 of the image width and height.
COORD_SCALE = 1000.0

#: Discrete actions, in the order of the simulator's action space.
ACT_STOP, ACT_FORWARD, ACT_LEFT, ACT_RIGHT = 0, 1, 2, 3
ACTION_NAMES = {ACT_STOP: "STOP", ACT_FORWARD: "FORWARD", ACT_LEFT: "LEFT", ACT_RIGHT: "RIGHT"}

_AXES = ((X_BASE, X_BINS), (Y_BASE, Y_BINS), (TH_BASE, TH_BINS))


def _axis_of(tok: int) -> int:
    for a, (base, bins) in enumerate(_AXES):
        if base <= tok < base + bins.num_bins:
            return a
    return -1


def decode_trajectory(ids: list[int]) -> tuple[np.ndarray, bool]:
    """Local ids -> (poses (K, 3), terminal).

    Reads (x, y, theta) triples after the first ``<traj_future_start>`` until
    ``<traj_future_end>``, a token out of order or the end. A partial triple is dropped.
    """
    ids = list(ids)
    i = ids.index(TRAJ_START) + 1 if TRAJ_START in ids else 0
    rows: list[tuple[float, float, float]] = []
    terminal = False
    while i < len(ids):
        tok = ids[i]
        if tok == STOP:
            terminal = True
            i += 1
            continue
        if tok == TRAJ_END:
            break
        triple = ids[i:i + 3]
        if len(triple) < 3 or [_axis_of(t) for t in triple] != [0, 1, 2]:
            break
        rows.append(tuple(bins.decode(t - base) for t, (base, bins) in zip(triple, _AXES)))
        i += 3
    return np.array(rows, dtype=np.float64).reshape(-1, 3), terminal


def _decode_actions(ids: list[int]) -> tuple[list[int], int]:
    """Leading (action, run length) pairs -> (actions, tokens consumed)."""
    out: list[int] = []
    n = 0
    while n + 1 < len(ids):
        a, r = ids[n], ids[n + 1]
        if not (ACT_BASE <= a < ACT_BASE + N_ACT and RUN_BASE <= r < RUN_BASE + N_RUN):
            break
        out.extend([a - ACT_BASE] * (r - RUN_BASE + 1))
        n += 2
    return out, n


def decode_head(ids: list[int]) -> dict:
    """Parse the pixel-goal head at the start of the response.

    Returns a dict with ``kind`` in {"goal", "none", "stop", "invalid"} and ``n``, the
    number of tokens it used. A goal carries ``u``, ``v`` (0..1000), ``yaw_deg`` (left
    positive) and ``is_last``; "none" carries ``actions``.
    """
    ids = list(ids)
    if not ids:
        return {"kind": "invalid", "n": 0}
    if ids[0] == PG_STOP:
        return {"kind": "stop", "n": 1}
    if ACT_BASE <= ids[0] < ACT_BASE + N_ACT:
        actions, n = _decode_actions(ids)
        return {"kind": "none", "actions": actions, "n": n}
    if len(ids) < 4:
        return {"kind": "invalid", "n": 0}
    u, v, r, f = (ids[0] - U_BASE, ids[1] - V_BASE, ids[2] - R_BASE, ids[3] - LAST_BASE)
    if not (0 <= u < N_U and 0 <= v < N_V and 0 <= r < N_R and 0 <= f < N_LAST):
        return {"kind": "invalid", "n": 0}
    return {
        "kind": "goal",
        "u": (u + 0.5) * COORD_SCALE / N_U,
        "v": (v + 0.5) * COORD_SCALE / N_V,
        "yaw_deg": -180.0 + r * 360.0 / N_R,
        "is_last": bool(f),
        "n": 4,
    }
