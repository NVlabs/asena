"""The head OAK-D-W's lens: its measured CAM_A distortion coefficients.

The camera's OWN on-device calibration, read with `just groot-oak-caps`, reports

    CAM_A  fx=567.18 fy=567.06 cx=639.5 cy=388.3  @1280x800
           -> HFOV 96.9 deg, VFOV 70.4 deg   (device DFOV 127.0)

The mount extrinsic is NOT here: the head-camera calibration
(capra.sensors.head_oak_calib) measures it, and a solved calibration carries its
own intrinsics and coefficients.
"""
from __future__ import annotations

#: OpenCV 8-coefficient rational model (k1 k2 p1 p2 k3 k4 k5 k6), as depthai
#: returns it for this device. The lens covers ~128.8 deg rectilinear — 30 deg
#: more than the pinhole intrinsics alone suggest, which is exactly the
#: distortion these describe.
OAK_DIST = [3.96843, 1.22517, 1e-05, -2e-05, 0.02095, 4.32601, 2.42418, 0.17177]
