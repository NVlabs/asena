# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The accumulated 2D global map — hits, seen, and the structure BAND.

Extracted from `ros_zmq_bridge.py` for the same reason `frame_norm` was: the
bridge imports rclpy and the Livox message package, so nothing in it can be
tested off the robot, and this class holds the arithmetic most worth testing —
what counts as an obstacle, where the floor is, and how
tall the structure in a cell is and whether it reaches down to the floor.

Pure numpy. No ROS, no ZMQ.
"""

from __future__ import annotations

import numpy as np


class GlobalMap:
    """Accumulated 2D occupancy from registered (map-frame) scans.

    Feeds run in the CANONICAL z-down map frame (FrameNorm guarantees it,
    measured): the floor sits at positive z — measured ≈ +1.2 with the robot
    standing (the inverted Mid-360 rides ~1.2 m up) — and obstacles are at
    SMALLER z than the floor. The floor level is locked once from early
    scans (modal z: the floor is the dominant plane), then points inside
    BAND_LO_M..BAND_HI_M above it count as obstacle hits and define the
    cell's structure band. Visualization-grade, deliberately: P3 owns the
    real global map.
    """

    BAND_LO_M = 0.25
    BAND_HI_M = 2.0

    def __init__(self, half_m: float = 40.0, res_m: float = 0.10) -> None:
        self.half, self.res = float(half_m), float(res_m)
        self.n = int(2 * half_m / res_m)
        self.hits = np.zeros((self.n, self.n), np.uint16)
        self.seen = np.zeros((self.n, self.n), np.uint16)
        self.top = np.full((self.n, self.n), -np.inf, np.float32)
        self.bot = np.full((self.n, self.n), np.inf, np.float32)
        self._clear = np.zeros((self.n, self.n), np.uint8)
        self.floor_z: float | None = None
        self._floor_samples: list[float] = []

    @property
    def zmin(self) -> np.ndarray:
        """Absolute z of the TOP of the band (z-down: MIN z) against the
        current floor, for readers and tests."""
        fz = self.floor_z if self.floor_z is not None else 0.0
        return np.where(np.isfinite(self.top), fz - self.top, np.inf).astype(np.float32)

    @property
    def zmax(self) -> np.ndarray:
        fz = self.floor_z if self.floor_z is not None else 0.0
        return np.where(np.isfinite(self.bot), fz - self.bot, -np.inf).astype(np.float32)

    SELF_RADIUS_M = 0.50

    COUNT_SCANS = True
    CLEAR_SCANS = 3
    FLOOR_TOL_M = 0.12
    RANGE_GATE_M: float | None = 12.0

    def add_scan(self, xyz: np.ndarray, pose_xy=None) -> None:
        """Fold one registered scan (canonical z-down map frame) into the grid.

        ``pose_xy`` is the robot's current map position; points within
        SELF_RADIUS_M of it still count as SEEN (the robot is standing on
        that floor) but never as in-band structure, and points beyond
        RANGE_GATE_M of it are dropped before they reach any plane."""
        if xyz.size == 0:
            return
        z = xyz[:, 2]
        hist, edges = np.histogram(z, bins=np.arange(-1.5, 1.51, 0.05))
        modal = float(edges[int(np.argmax(hist))] + 0.025)
        if self.floor_z is None:
            self._floor_samples.append(modal)
            if len(self._floor_samples) >= 10:
                self.floor_z = float(np.median(self._floor_samples))
            return
        if abs(modal - self.floor_z) < 0.3:
            self.floor_z += 0.02 * (modal - self.floor_z)
        if pose_xy is not None and self.RANGE_GATE_M is not None:
            d2_all = ((xyz[:, 0] - float(pose_xy[0])) ** 2
                      + (xyz[:, 1] - float(pose_xy[1])) ** 2)
            keep = d2_all <= float(self.RANGE_GATE_M) ** 2
            if not keep.all():
                xyz = xyz[keep]
                z = z[keep]
                if xyz.size == 0:
                    return
        i_all = ((xyz[:, 0] + self.half) / self.res).astype(np.int32)
        j_all = ((xyz[:, 1] + self.half) / self.res).astype(np.int32)
        ok_all = (i_all >= 0) & (i_all < self.n) & (j_all >= 0) & (j_all < self.n)
        np.add.at(self.seen, (i_all[ok_all], j_all[ok_all]), 1)
        m = ((z < self.floor_z - self.BAND_LO_M)
             & (z > self.floor_z - self.BAND_HI_M))
        if pose_xy is not None:
            d2 = ((xyz[:, 0] - float(pose_xy[0])) ** 2
                  + (xyz[:, 1] - float(pose_xy[1])) ** 2)
            m &= d2 >= self.SELF_RADIUS_M ** 2
        band_flat = None
        if m.any():
            i = ((xyz[m, 0] + self.half) / self.res).astype(np.int32)
            j = ((xyz[m, 1] + self.half) / self.res).astype(np.int32)
            ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
            i, j = i[ok], j[ok]
            hb = (self.floor_z - z[m][ok]).astype(np.float32)
            if self.COUNT_SCANS:
                band_flat = np.unique(i.astype(np.int64) * self.n + j)
                self.hits.reshape(-1)[band_flat] += 1
            else:
                np.add.at(self.hits, (i, j), 1)
                band_flat = np.unique(i.astype(np.int64) * self.n + j)
            np.maximum.at(self.top, (i, j), hb)
            np.minimum.at(self.bot, (i, j), hb)
            self._clear.reshape(-1)[band_flat] = 0
        if self.CLEAR_SCANS:
            fl = np.abs(z - self.floor_z) < self.FLOOR_TOL_M
            if fl.any():
                fi = i_all[fl]
                fj = j_all[fl]
                okf = (fi >= 0) & (fi < self.n) & (fj >= 0) & (fj < self.n)
                floor_flat = np.unique(fi[okf].astype(np.int64) * self.n + fj[okf])
                if band_flat is not None:
                    floor_flat = floor_flat[~np.isin(floor_flat, band_flat,
                                                     assume_unique=True)]
                has = self.hits.reshape(-1)[floor_flat] > 0
                floor_flat = floor_flat[has]
                if floor_flat.size:
                    c = self._clear.reshape(-1)
                    c[floor_flat] = np.minimum(c[floor_flat].astype(np.int32) + 1, 255)
                    due = floor_flat[c[floor_flat] >= self.CLEAR_SCANS]
                    if due.size:
                        h = self.hits.reshape(-1)
                        h[due] //= 2
                        gone = due[h[due] == 0]
                        if gone.size:
                            self.top.reshape(-1)[gone] = -np.inf
                            self.bot.reshape(-1)[gone] = np.inf
                            c[gone] = 0
