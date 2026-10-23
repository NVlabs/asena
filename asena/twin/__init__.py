# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""asena.twin — confirmed camera + geometry building blocks.

Everything here is measured or verified on recorded bags of this robot; nothing here decides
what the world contains. Used by the device toolbox (view cutting) and the refs' face
geometry, and importable by the jailed agent (refs/frames.md). The blocks:

    camera    the X5 on the head: equirect <-> body directions, levelled perspective views,
              projection, pixel -> ray, contact sheets
    geometry  SLAM registration into the levelled map, standing detection, the per-window floor fit,
              the 2.5D column map, ray -> box hits, lidar points behind an image region, view
              coverage

Frames: "body" is FLU at the robot (x forward, y left, z up) with the floor at z = 0 after
levelling;
"map" is the levelled SLAM map (x, y as SLAM after the (x, -y, -z) flip; z up; floor at 0).
"""

from asena.twin.camera import CameraModel, View, contact_sheet, cut_view  # noqa: F401
from asena.twin.geometry import (  # noqa: F401
    ColumnMap,
    FloorFit,
    column_map,
    coverage,
    floor_fit,
    is_standing,
    level_points,
    points_behind_region,
    ray_hit_boxes,
    register,
)
