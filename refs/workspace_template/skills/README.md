<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# skills/

This file tells you what a skill is and how to write one. A skill is a
procedure that you do so often that it is worth the effort to compile it.
It is ordinary Python that drives the robot through the device client.

    from asena.device.client import Robot
    r = Robot
    r.call("state")           # any served tool, by name — GET /tools on
                              # the device lists what this platform serves

Raw sensor data is yours to COMPUTE over. A rendering tells you less than
arithmetic on the arrays:

    g = r.raw_grid      # SLAM occupancy: hits/seen/height_dm/base_dm
                          # (n x n uint8) + res_m/half_m/pose_xy/heading
    r.raw_pano          # the current equirect, JPEG bytes

So a skill can measure a doorway, check the overhead clearance, or count the
unexplored cells. It does not have to guess from a picture.

Skills run as ordinary scripts from your scratch directory
(`python skills/x.py`). The raw endpoints in `Robot` give the data that they
compute over.

Mechanics to know before your first run:

  * Grid frame: row `i`, col `j` map to `x = -half + (i+.5)*res` and
    `y = +half - (j+.5)*res`. Rows run along +x. To render x right and y up,
    with row 0 at the top, use plain `arr.T`.
  * The 360 camera is coarsely aligned to the lidar (a Livox Mid-360). It is
    not calibrated. Bearings derived from the panorama are good enough to
    decide where to look. They are never measurement quality. The grid is
    the geometric truth.

Stamp the docstring of every skill with the platform tag and with the
evidence that it came from. A skill written against one platform tag can be
wrong against the next tag.
