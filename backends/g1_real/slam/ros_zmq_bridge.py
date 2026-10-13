#!/usr/bin/env python3
"""SLAM-lane bridge: livox_ros_driver2 + arise_slam (ROS2) -> our ZMQ wire.

Topology: during SLAM sessions the vendored Livox ROS
driver owns the Mid-360 — it is the only thing that can produce the per-point
timestamps/line/tag the LOAM-class front-end needs — and stream_server's
--lidar unit stands down. This bridge keeps every existing consumer fed with
BYTE-COMPATIBLE frames on the same port, so the deck BEV, the facade terrain
map and the guard neither know nor care which driver owns the sensor:

    /lidar/scan  (livox CustomMsg)      -> ZMQ "lidar"  [topic, meta, f32 Nx4]
                                            batched ~10 Hz, FLU-flipped,
                                            meta frame:"flu"
    state_estimation (nav_msgs/Odometry) -> ZMQ "slam_pose" (~50 Hz, JSON)
    integrated_to_init (nav_msgs/Odometry)-> ZMQ "slam_keypose" (mapping rate)

Run on the Thor with ROS2 + the SysNav workspace sourced:

    source /opt/ros/jazzy/setup.bash
    source $SYSNAV_ROOT/install/setup.bash      # default $CAPRA_HOME/SysNav
    python3 ros_zmq_bridge.py --pub-port 5561
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import threading
import time

import numpy as np
import rclpy
import slam_watch
import zmq
from frame_norm import FrameNorm, flip_pts, flip_quat_xyzw
from global_map import GlobalMap
from livox_ros_driver2.msg import CustomMsg
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2


class Bridge(Node):
    def __init__(self, pub: zmq.Socket, publish_hz: float, max_pts: int) -> None:
        super().__init__("capra_slam_bridge")
        self.pub = pub
        self.period = 1.0 / publish_hz
        self.max_pts = max_pts
        self.batch: list[np.ndarray] = []
        self.t_pub = time.monotonic()
        self.n_pose = 0
        # message ages for the SLAM watchdog
        self.t_last_scan: float | None = None
        self.t_last_registered: float | None = None
        self.t_last_pose: float | None = None
        self._slam_proc: subprocess.Popen | None = None
        self._slam_up_t = time.monotonic()
        self._slam_cmd = ""
        self._slam_log = ""
        self._relaunch = slam_watch.RelaunchPolicy()
        self.create_subscription(CustomMsg, "/lidar/scan", self.on_scan, 20)
        # slam_pose comes from LASER MAPPING (/laser_odometry, 10 Hz) — the
        # scan-matched pose, measured 5.7 mm span at rest. NOT from
        # state_estimation: that IMU-preintegrated stream oscillates ±40 cm
        # between fixes on this inverted-IMU rig (z-down gravity vs GTSAM's
        # MakeSharedU Z-up assumption) and shakes the whole terrain map.
        # state_estimation is still relayed as slam_pose_fast for diagnosis.
        # (integrated_to_init is a remap phantom — a subscription name, not
        # a published topic.)
        self.create_subscription(Odometry, "laser_odometry", self.on_state, 20)
        self.create_subscription(Odometry, "state_estimation", self.on_fast, 20)
        # Live global map for the deck: registered (map-frame) scans
        # accumulate into a 2D grid, published every ~2 s as "slam_map".
        self.gmap = GlobalMap()
        # Map-frame normalization: arise_slam's init is bistable —
        # it can land the map frame z-down (canonical) or z-up.
        # Nothing map-frame reaches the wire until the orientation is
        # decided; when it landed z-up, every message gets the pi-about-x
        # involution first, so the wire convention is ALWAYS z-down.
        self.frame = FrameNorm()
        self.path: list[list[float]] = []
        self.cur_xy: list[float] = [0.0, 0.0]
        self.t_map = time.monotonic()
        self.create_subscription(PointCloud2, "registered_scan", self.on_registered, 5)
        self.get_logger().info(
            "bridge up: /lidar/scan -> zmq 'lidar', "
            "state_estimation -> 'slam_pose', "
            "registered_scan -> 'slam_map'"
        )

    def on_registered(self, msg: PointCloud2) -> None:
        self.t_last_registered = time.monotonic()
        n = msg.width * msg.height
        if n == 0:
            return
        raw = np.frombuffer(msg.data, np.uint8).reshape(n, msg.point_step)
        xyz = raw[:, :12].copy().view(np.float32).reshape(n, 3)
        if self.frame.flip is None:
            note = self.frame.feed(float(np.median(xyz[:, 2])))
            if note:
                self.get_logger().warning(note)
            if self.frame.flip is None:
                return  # hold the wire until the frame is decided
        if self.frame.flip:
            xyz = flip_pts(xyz)
        # the robot's own returns never become structure (GlobalMap.SELF_RADIUS_M)
        self.gmap.add_scan(xyz, pose_xy=self.cur_xy)
        # TRUE 3D map feed: the registered scan, decimated, in
        # the RAW map frame — 3D consumers (the Rerun deck) accumulate it.
        dec = xyz[:: max(1, len(xyz) // 1500)]
        self.pub.send_multipart(
            [
                b"slam_scan",
                json.dumps(
                    {
                        "t": time.time(),
                        "n": len(dec),
                        "fmt": "f32x3",
                        "frame": "slam_raw",
                        "z_normalized": bool(self.frame.flip),
                    }
                ).encode(),
                np.ascontiguousarray(dec.astype(np.float32)).tobytes(),
            ]
        )
        now = time.monotonic()
        if now - self.t_map < 2.0:
            return
        self.t_map = now
        grid = np.minimum(self.gmap.hits, 255).astype(np.uint8)
        seen = np.minimum(self.gmap.seen, 255).astype(np.uint8)
        # The structure's BAND above the floor, dm units. The
        # map stores metres above the floor as known at WRITE time (`top`,
        # `bot`), so a drifting floor estimate does not slide every recorded
        # height with it. 0 = no data in both.
        h = np.where(np.isfinite(self.gmap.top), np.clip(self.gmap.top * 10.0, 0, 250), 0)
        height = h.astype(np.uint8)
        b = np.where(np.isfinite(self.gmap.bot), np.clip(self.gmap.bot * 10.0, 0, 250), 0)
        base = b.astype(np.uint8)
        meta = {
            "t": time.time(),
            "res": self.gmap.res,
            "half": self.gmap.half,
            "n": self.gmap.n,
            "floor_z": self.gmap.floor_z,
            # hits + seen + height(dm) + base(dm), concatenated. Readers
            # index defensively (`if len(planes) > 3`), so a consumer that
            # reads only the first planes — or a bridge that sends only those
            # — works without the band instead of misreading a plane.
            "planes": 4,
            "pose": [round(v, 3) for v in self.cur_xy],
            "path": self.path[-600:],
        }
        self.pub.send_multipart(
            [
                b"slam_map",
                json.dumps(meta).encode(),
                grid.tobytes() + seen.tobytes() + height.tobytes() + base.tobytes(),
            ]
        )

    def on_scan(self, msg: CustomMsg) -> None:
        self.t_last_scan = time.monotonic()
        n = len(msg.points)
        if n:
            arr = np.empty((n, 4), np.float32)
            for i, p in enumerate(msg.points):
                arr[i, 0] = p.x
                arr[i, 1] = p.y
                arr[i, 2] = p.z
                arr[i, 3] = p.reflectivity
            self.batch.append(arr)
        now = time.monotonic()
        if now - self.t_pub < self.period or not self.batch:
            return
        pts = np.vstack(self.batch)
        pts = pts[np.any(pts[:, :3] != 0.0, axis=1)]
        if len(pts) > self.max_pts:
            pts = pts[:: len(pts) // self.max_pts + 1]
        # Same FLU correction as stream_server: the mount is rolled
        # 180 about x, so negate y AND z. SLAM consumed the raw frame; every
        # ZMQ consumer gets the declared-FLU frame it already expects.
        pts[:, 1] = -pts[:, 1]
        pts[:, 2] = -pts[:, 2]
        meta = {
            "t": time.time(),
            "n": int(len(pts)),
            "fmt": "f32x4",
            "window_s": round(now - self.t_pub, 3),
            "frame": "flu",
            "src": "slam_lane",
        }
        self.pub.send_multipart(
            [b"lidar", json.dumps(meta).encode(), np.ascontiguousarray(pts).tobytes()]
        )
        self.batch, self.t_pub = [], now

    def _odom_parts(self, msg: Odometry) -> tuple[list[float], list[float]]:
        """(position, quat_xyzw) in the CANONICAL z-down map frame."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        pos, quat = [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]
        if self.frame.flip:
            pos = [pos[0], -pos[1], -pos[2]]
            quat = flip_quat_xyzw(quat)
        return pos, quat

    # ---- arise_slam supervision ------------------------------------------
    def start_slam_supervisor(self, cmd: str, log_path: str) -> None:
        """Launch arise_slam as a child process group and keep it alive:
        relaunch when it exits, or when registered scans / poses go silent
        for slam_watch.SILENT_S while lidar frames still flow (the
        feature_extraction_node SIGABRT that leaves the lane looking up with
        nothing on the wire). The child's output
        goes to `log_path` (persistent — /tmp is wiped by a reboot, and the
        post-mortem with it)."""
        self._slam_cmd, self._slam_log = cmd, log_path

        # THE CHILD DIES WITH THE BRIDGE. The lane's `kill 0` and tmux's
        # SIGHUP reach this process, not the child's session — so on any of
        # them, stop the child first, then exit.
        def _bye(signum, _frame):
            try:
                self._stop_slam()
            finally:
                os._exit(0)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, _bye)
        import atexit  # noqa: PLC0415

        atexit.register(self._stop_slam)
        self._launch_slam("bring-up")
        threading.Thread(target=self._watch_loop, daemon=True, name="slam-watch").start()

    #: the arise_slam process names a sweep must clear before a launch
    SLAM_PROCS = (
        "arize_slam.launch.py",
        "feature_extraction_node",
        "laser_mapping_node",
        "imu_preintegration_node",
    )

    def _sweep_stale_slam(self) -> int:
        """Kill any arise_slam that is not our child. A
        lane restart can leave the previous bridge's child alive — it runs in its
        own session, out of reach of the lane's `kill 0` — and every map reset
        (`just groot-slam-reset` restarts the lane) would add another instance:
        four SLAMs in four frames publishing into one map read as a spinning,
        stacking picture."""
        mine = self._slam_proc.pid if self._slam_proc is not None else None
        killed = 0
        try:
            out = subprocess.run(
                ["ps", "-eo", "pid=,args="],
                capture_output=True,  # noqa: S603,S607
                text=True,
                timeout=5,
            ).stdout
        except Exception:  # noqa: BLE001
            return 0
        for line in out.splitlines():
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            pid, args = int(parts[0]), parts[1]
            if pid in (os.getpid(), mine) or not any(n in args for n in self.SLAM_PROCS):
                continue
            try:
                os.kill(pid, signal.SIGTERM)
                killed += 1
            except ProcessLookupError:
                pass
        if killed:
            time.sleep(1.5)
            self.get_logger().warning(f"swept {killed} stale arise_slam process(es)")
        return killed

    def _launch_slam(self, why: str) -> None:
        self._sweep_stale_slam()
        if self._slam_log:
            os.makedirs(os.path.dirname(os.path.expanduser(self._slam_log)) or ".", exist_ok=True)
            out = open(os.path.expanduser(self._slam_log), "ab", buffering=0)  # noqa: SIM115
            out.write(
                f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} launch ({why}) "
                f"relaunch #{self._relaunch.count} =====\n".encode()
            )
        else:
            out = None
        self._slam_proc = subprocess.Popen(  # noqa: S603
            shlex.split(self._slam_cmd),
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._slam_up_t = time.monotonic()
        self.t_last_registered = None
        self.t_last_pose = None
        self.get_logger().info(f"arise_slam launched ({why}), pid {self._slam_proc.pid}")

    def _stop_slam(self) -> None:
        p = self._slam_proc
        if p is None or p.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGINT)
            for _ in range(50):
                if p.poll() is not None:
                    return
                time.sleep(0.1)
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            for _ in range(30):
                if p.poll() is not None:
                    return
                time.sleep(0.1)
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _relaunch_slam(self, why: str) -> None:
        self.get_logger().error(f"arise_slam {why} — relaunching")
        self._stop_slam()
        # a relaunch re-anchors the map frame: everything accumulated in the
        # old frame is another world (the global map, the frame decision,
        # the path) — start clean, as a map reset does
        self.gmap = GlobalMap()
        self.frame = FrameNorm()
        self.path = []
        self._launch_slam(why)

    def _watch_loop(self) -> None:
        t_health = 0.0
        while True:
            time.sleep(2.0)
            now = time.monotonic()
            ages = [
                None if t is None else now - t
                for t in (self.t_last_scan, self.t_last_registered, self.t_last_pose)
            ]
            up = now - self._slam_up_t
            v = slam_watch.verdict(ages[0], ages[1], ages[2], up)
            exited = self._slam_proc is not None and self._slam_proc.poll() is not None
            if exited or v == "silent":
                why = (
                    f"exited with {self._slam_proc.returncode}"
                    if exited
                    else f"silent {slam_watch.SILENT_S:.0f} s while lidar flows "
                    f"(registered {ages[1]}, pose {ages[2]})"
                )
                if self._relaunch.allow(now):
                    try:
                        self._relaunch_slam(why)
                    except Exception as e:  # noqa: BLE001 — the watchdog must survive
                        self.get_logger().error(f"relaunch failed: {e!r}")
                    continue
            if now - t_health >= 5.0:
                t_health = now
                try:
                    self.pub.send_multipart(
                        [
                            b"slam_health",
                            json.dumps(
                                {
                                    "t": time.time(),
                                    "verdict": v,
                                    "up_s": round(up, 1),
                                    "lidar_age_s": None if ages[0] is None else round(ages[0], 2),
                                    "registered_age_s": None
                                    if ages[1] is None
                                    else round(ages[1], 2),
                                    "pose_age_s": None if ages[2] is None else round(ages[2], 2),
                                    "relaunches": self._relaunch.count,
                                    "pid": None if self._slam_proc is None else self._slam_proc.pid,
                                }
                            ).encode(),
                            b"",
                        ]
                    )
                except Exception:  # noqa: BLE001
                    pass

    def _odom_json(self, msg: Odometry) -> bytes:
        pos, quat = self._odom_parts(msg)
        return json.dumps(
            {
                "t": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame": msg.header.frame_id,
                "child": msg.child_frame_id,
                "position": pos,
                "quat_xyzw": quat,
            }
        ).encode()

    def on_state(self, msg: Odometry) -> None:
        self.t_last_pose = time.monotonic()
        if self.frame.flip is None:
            return  # hold until the map frame is decided
        # pose/path for the map (and the self-filter's centre) ride on the
        # 10 Hz laser_odometry stream, not the mapping keyposes — those only
        # tick once the robot moves, which would leave the map marker parked at
        # (0,0) on bring-up.
        (x, y, _), _ = self._odom_parts(msg)
        self.cur_xy = [x, y]
        if (
            not self.path or (x - self.path[-1][0]) ** 2 + (y - self.path[-1][1]) ** 2 > 0.04
        ):  # 0.2 m spacing
            self.path.append([round(x, 3), round(y, 3)])
        self.pub.send_multipart([b"slam_pose", self._odom_json(msg), b""])
        self.n_pose += 1

    def on_fast(self, msg: Odometry) -> None:
        if self.frame.flip is None:
            return
        self.pub.send_multipart([b"slam_pose_fast", self._odom_json(msg), b""])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pub-port",
        type=int,
        default=5561,
        help="ZMQ PUB port (the lidar wire — stream_server's --lidar unit must NOT be running)",
    )
    ap.add_argument("--publish-hz", type=float, default=10.0)
    ap.add_argument("--max-pts", type=int, default=20000)
    ap.add_argument(
        "--slam-launch",
        default="",
        help="launch arise_slam as a supervised child of the "
        "bridge (e.g. 'ros2 launch arise_slam_mid360 "
        "arize_slam.launch.py') and relaunch it when it exits or "
        "goes silent while lidar flows. Empty = the shell launches it.",
    )
    ap.add_argument(
        "--slam-log",
        default="~/.capra/logs/arise_slam.log",
        help="where the supervised launch's output goes (persistent)",
    )
    a = ap.parse_args(argv)

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 4)
    pub.bind(f"tcp://0.0.0.0:{a.pub_port}")

    rclpy.init()
    node = Bridge(pub, a.publish_hz, a.max_pts)
    if a.slam_launch:
        node.start_slam_supervisor(a.slam_launch, a.slam_log)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        pub.close(linger=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
