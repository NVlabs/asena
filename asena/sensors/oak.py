# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The head OAK-D-W's lens: its measured CAM_A distortion coefficients.

The camera's OWN on-device calibration, read with `just groot-oak-caps`, reports

    CAM_A  fx=567.18 fy=567.06 cx=639.5 cy=388.3  @1280x800
           -> HFOV 96.9 deg, VFOV 70.4 deg   (device DFOV 127.0)

The mount extrinsic is NOT here: the head-camera calibration
(asena.sensors.head_oak_calib) measures it, and a solved calibration carries its
own intrinsics and coefficients.
"""
from __future__ import annotations

OAK_DIST = [3.96843, 1.22517, 1e-05, -2e-05, 0.02095, 4.32601, 2.42418, 0.17177]
