"""Device-server configuration: the facade sockets it wraps, its own surfaces, the sensor wires it
taps and the lanes it serves."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeviceConfig:
    # facade sockets it wraps (the device server never binds these — it is a
    # client). probe = reads + proposals; main = say/listen/render; nav is
    # never touched (GO lives with the deck).
    facade_probe: str = "tcp://127.0.0.1:5566"
    facade_main: str = "ipc:///tmp/asena-g1-nav.sock"

    # the device server's own surfaces
    http_port: int = 5580
    events_pub: str = "tcp://0.0.0.0:5581"  # /operator/events lane

    #: the toolset: "raw", the coding agent's (the `device` unit's `--toolset raw`) — raw sensors
    #: in, proposals out. It is the only one: build_toolbox refuses any other label, and a
    #: configured twin serves it as "raw+twin"
    toolset: str = "raw"
    #: the sensor wires the device server TAPS (read-only SUB) to serve raw
    #: data to the coding-agent lane: the lidar/SLAM wire and the body
    #: wire. Empty disables the tap; /raw/scan|pose|body then 503.
    lidar_wire: str = "tcp://127.0.0.1:5561"
    body_wire: str = "tcp://127.0.0.1:5573"
    #: the 360 camera PUB wire: /raw/pano serves its JPEG untouched (the pano TOOL shows a
    #: reduced copy)
    camera_wire: str = "tcp://127.0.0.1:5571"
    #: the head OAK wires::5583 carries oak_rgb, the raw 1280x800 CAM_A JPEG the calibration is
    #: solved in;:5585 carries oak_depth, from the oak_stereo unit only. Both units run on
    #: demand, so these wires are usually silent: the head tools stay listed and refuse until
    #: the person starts one. An empty oak_wire serves no head tools.
    oak_wire: str = "tcp://127.0.0.1:5583"
    oak_depth_wire: str = "tcp://127.0.0.1:5585"
    #: the installed head-camera calibration (asena.head_oak_calib/1, operator-only). Missing or
    #: untrustworthy: pointing refuses and the image still works
    head_calib_path: str = "~/.asena/head_oak_calib.json"
    #: the YAM gripper services' telemetry PUBs, (side, wire) pairs: the jaw width the head_look
    #: gripper overlay draws. A side's wire stays silent until its service runs. An empty wire
    #: leaves that side off
    gripper_wires: tuple = (("right", "tcp://127.0.0.1:5576"), ("left", "tcp://127.0.0.1:5578"))
    # the twin lane: the twin drive (its own ports), the sim loop's scene protocol
    # and the twin's body wire; all three empty = no twin tools served
    twin_drive: str = ""
    twin_socket: str = ""
    twin_body_wire: str = ""
    #: the MuJoCo model the upper-body validator checks trajectories in; relative paths
    #: resolve against the repository root
    robot_model: str = "backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml"
    #: where saved upper-body motions are looked up by name: the shipped library, then
    #: the agent's own workspace; relative paths resolve against the repository root
    motion_dirs: tuple = ("refs/robot/motions", "/srv/asena_agent/workspace/motions")
    #: where observe() may write files for the agent
    agent_scratch_root: str = "/srv/asena_agent/scratch"
