# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-server configuration: the facade sockets it wraps, its own surfaces, the sensor wires it
taps and the lanes it serves."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeviceConfig:
    facade_probe: str = "tcp://127.0.0.1:5566"
    facade_main: str = "ipc:///tmp/asena-g1-nav.sock"

    http_port: int = 5580
    events_pub: str = "tcp://0.0.0.0:5581"

    toolset: str = "raw"
    lidar_wire: str = "tcp://127.0.0.1:5561"
    body_wire: str = "tcp://127.0.0.1:5573"
    camera_wire: str = "tcp://127.0.0.1:5571"
    oak_wire: str = "tcp://127.0.0.1:5583"
    oak_depth_wire: str = "tcp://127.0.0.1:5585"
    head_calib_path: str = "~/.asena/head_oak_calib.json"
    gripper_wires: tuple = (("right", "tcp://127.0.0.1:5576"), ("left", "tcp://127.0.0.1:5578"))
    twin_drive: str = ""
    twin_socket: str = ""
    twin_body_wire: str = ""
    robot_model: str = "backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml"
    motion_dirs: tuple = ("refs/robot/motions", "/srv/asena_agent/workspace/motions")
    agent_scratch_root: str = "/srv/asena_agent/scratch"
