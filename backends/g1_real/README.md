<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# backends/g1_real: the programs that run on the Thor

This document lists the programs in this directory and their units. All of them run on the Thor, the
Jetson AGX Thor of the robot (a Unitree G1 EDU).

`just groot-sync-all` mirrors them to `$ASENA_ROOT` on the Thor (default `/home/unitree/asena/asena`).
`just groot-sync` syncs this directory alone. The sync script is `scripts/g1_real_sync.sh`: rsync,
never `--delete`. The camera and lidar venv is `backends/g1_real/venv` (`just groot-env`). The other
programs run from the runtime venv (`ASENA_PY`) or from the DDS venv (`ASENA_DDS_PY`)
(`docs/DEPLOYMENT_G1_THOR.md` §2.2).

Every program except SONIC is a unit of `stack_supervisor.py`, the allowlist of fixed command lines.
`just groot-up` starts the units. `uv run python scripts/g1/stack_ctl.py start|stop|restart|status
<unit>` controls one unit. A person starts SONIC in a terminal: see `SONIC_NATIVE.md`.

No program here moves the robot unless three conditions hold:

- A person has started SONIC.
- ARM is on at the deck for the `drive_motion` unit.
- Each card has a GO.

HALT is always one press. HALT is never locked. The emergency stops are SONIC's keyboard `O` and the X
and Select buttons of the remote. No software stop is an emergency stop. The full safety model is in
`docs/DEPLOYMENT_G1_THOR.md` §1.

## Layout

| Path | Units | What |
|---|---|---|
| `stack_supervisor.py` | none (:5564) | The unit table: names, fixed command lines, exclusions, the one guarded unit (`device`). `scripts/g1/stack_ctl.py` is its remote. |
| `sonic/` | `drive`, `drive_motion`, `sim_loop`, `drive_twin` | `drive_server.py` (REP :5562) is the safety authority: clamps, deadman, the ARM gate, the keep window, the gripper gateway, the arms streamed home on every stop. `sonic_wire.py` and `thor_wire.py` are the SONIC codecs. Also `odometry.py`, `remote.py`, `sonic_supervisor.py`, `sdk_path.py` and `profiles/`. `sim_loop.py`, `twin_scene.py` and `twin_guard.py` are the physics twin. `fix_ros_dds.sh` is the CycloneDDS filter for the SONIC deploy tree. |
| `stream/` | `theta`, `insta`, `lidar`, `oak`, `oak_stereo` | `stream_server.py`: the 360 camera on PUB :5571 / REP :5570, the raw lidar on PUB :5561 / REP :5560. `head_oak_server.py`: the calibrated head camera (:5583/:5584/:5585). Also `odom_feed.py`, `oak_caps.py`, `oak_recover.sh`, `theta_state.sh`. |
| `slam/` | `slamlane` | `slam_lane.sh`: livox_ros_driver2 + arise_slam_mid360 + `ros_zmq_bridge.py` (the byte-compatible lidar wire, `slam_pose`, `slam_map`). Also `slam_watch.py`, `global_map.py`, `frame_norm.py` and the lidar config `MID360_config_g1.json`. |
| `livox/mid360.py` | none | The pure-Python Livox SDK2 client: beacon, `query`, `claim`, `reboot` (the reboot after a power cycle, which `groot-up` runs). |
| `grippers/` | `grippers`, `grippers_motion`, `grippers_left`, `grippers_left_motion` | `gripper_server.py` per side on CAN (gs_usb, Damiao motor), `gripper_ctl.py`, `probe.py`, `install_grippers.sh`. See its `README.md`. |
| `head_calib/` | none | The eye-to-hand calibration of the head camera to `torso_link` (`calib_web.py`, `solve.py`, `install.py`). See its `README.md`. |
| `grasp/` | none (tools of the device server) | The SAM + GraspGenX grasp lane: `grasp_plan.py`, `grasp_post.py`, `grasp_stages.py`, the corrections files. See its `README.md`. |
| `sensor_tests/test_lidar_extrinsic.py` | none | The live mount extrinsic of the lidar, read-only (`just groot-lidar-extrinsic`). |
| `scripts/` | none | The wifi keeper of the Thor (`wifi_keeper.sh`, `wifi_keeper_install.sh`). |
| `install_theta.sh` | none | The Theta X streaming build (`just groot-theta-build`). |

The ports and topics are in `docs/WIRE.md`. The bring-up, the network and the troubleshooting are in
`docs/DEPLOYMENT_G1_THOR.md`.
