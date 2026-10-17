"""WireTap — the device server's read-only ear on the robot's sensor wires (the coding-agent lane).

The coding-agent lane hands the agent RAW sensor data and lets it build its own perception. The device
server therefore needs the latest lidar window, the latest SLAM pose and registered scan and the body
state — none of which the nav facade serves as a probe. Rather than growing the frozen facade, the
device server SUBSCRIBES to the wires the recorder already taps (docs/WIRE.md):

    :5561  b"lidar"      meta {t, n, fmt:"f32x4", window_s, frame:"flu"}   float32 (N,4) body FLU
           b"imu"        meta {t, n, fmt:"f32x7", cols, frame:"raw_sensor"} float32 (N,7) (not kept)
           b"slam_pose"  meta {t, frame, child, position, quat_xyzw}        (raw map frame)
           b"slam_scan"  meta {t, n, fmt:"f32x3", frame:"slam_raw"}  float32 (N,3) raw map
    :5573  b"state"      meta {t, q, dq, quat_wxyz, rpy, gyro, odom_position, odom_yaw,
                              mode_machine}
    :5583  b"oak_rgb"    meta {seq, run, t = t_cap, K, dist, geometry, depth, ...}  the head OAK's
                         raw 1280x800 CAM_A JPEG (on demand, usually silent)
    :5585  b"oak_depth"  meta {seq, run, t = t_cap, w, h, K, dist, geometry, ...}  u16 mm, h x w
    :5576  b"gripper"    json {side, width_mm|null, state, t_wall, instance, ...}  the right YAM
    :5578                gripper service's telemetry, the left's: TWO-part frames, 50 Hz,
                         kept as "gripper:right" / "gripper:left"

One daemon thread per wire keeps the newest frame per topic with its arrival time. Nothing here has
authority: SUB sockets cannot send, and the tap holds no token. A wire that is down simply yields no
frame, which `/raw/*` reports as a structured 503 with the age — never a hang, never a stale frame
passed off as fresh.

A few topics also keep a short history (HISTORY), because the head tools look
back: a colour frame is paired with its depth by `(run, seq)` although the two arrive on two wires
(two threads, depth every second seq), and the body sample of a frame is the one nearest its
CAPTURE time, not the newest. The readers `recent`, `by_seq` and `nearest` serve that; which frame
the agent pinned is the Toolbox's business, not the tap's — the tap stays raw state.

The two gripper services publish the SAME topic, b"gripper", one per side, so a frame is keyed by
its wire, "gripper:<side>" (offer's suffix): keyed by the topic alone, the left snapshot would
overwrite the right one and latest("gripper") would answer for whichever side spoke last. Their
b"event" frames are not subscribed: the drive's GripperLink, the grippers' gateway, reads those.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque

#: topics kept per wire; anything else on the wire is ignored
LIDAR_TOPICS = (b"lidar", b"slam_pose", b"slam_scan")  # no imu: the SLAM lane relays none
BODY_TOPICS = (b"state",)
CAMERA_TOPICS = (b"rgb360",)  # the equirect JPEG as published: 2880x1440 when the X5 is up
OAK_TOPICS = (b"oak_rgb",)  # the head OAK colour wire; its oak_status is left to the deck
OAK_DEPTH_TOPICS = (b"oak_depth",)  # the oak_stereo unit's own port
GRIPPER_TOPICS = (b"gripper",)  # a gripper service's telemetry; keyed "gripper:<side>"

#: the topics that keep a short ring, newest frame included: 8 colour and 8 depth
#: frames (0.8 s of colour at 10 Hz, 1.6 s of depth at 5 Hz; 8 x 2.05 MB of depth = 16 MB), and 60
#: body samples (3 s at the drive's 20 Hz), so a frame as old as the OAK stale limit (2 s) still
#: finds the body sample of its capture time. Every other topic keeps only its newest frame.
HISTORY = {"oak_rgb": 8, "oak_depth": 8, "state": 60, "gripper:right": 128, "gripper:left": 128}
#: the depth SUB's receive high-water mark, set BEFORE connect (zmq ignores it after): zmq's
#: default of 1000 messages is 2 GB of 2 MB depth frames queued behind a stalled reader
DEPTH_RCVHWM = 4


class WireTap:
    def __init__(
        self,
        lidar_wire: str | None,
        body_wire: str | None,
        camera_wire: str | None = None,
        oak_wire: str | None = None,
        oak_depth_wire: str | None = None,
        gripper_wires=None,
    ) -> None:
        self.lidar_wire = lidar_wire or None
        self.body_wire = body_wire or None
        self.camera_wire = camera_wire or None
        self.oak_wire = oak_wire or None
        self.oak_depth_wire = oak_depth_wire or None
        #: side -> the gripper service's telemetry PUB, a dict or (side, address) pairs (the
        #: config's form); a side with an empty address is off
        self.gripper_wires = {str(k): v for k, v in dict(gripper_wires or {}).items() if v}
        self._lock = threading.Lock()
        self._latest: dict[str, tuple[dict, bytes, float]] = {}
        self._history: dict[str, deque] = {k: deque(maxlen=n) for k, n in HISTORY.items()}
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    # ---- lifecycle
    def _specs(self) -> list[tuple[str, tuple[bytes, ...], str | None, int | None]]:
        """One (address, topics, key suffix, rcvhwm) per configured wire. The suffix keys a topic
        that two wires share apart (None: the topic name alone); rcvhwm None keeps zmq's default."""
        specs = (
            (self.lidar_wire, LIDAR_TOPICS, None, None),
            (self.body_wire, BODY_TOPICS, None, None),
            (self.camera_wire, CAMERA_TOPICS, None, None),
            (self.oak_wire, OAK_TOPICS, None, None),
            (self.oak_depth_wire, OAK_DEPTH_TOPICS, None, DEPTH_RCVHWM),
            *((addr, GRIPPER_TOPICS, side, None) for side, addr in self.gripper_wires.items()),
        )
        return [s for s in specs if s[0]]

    def start(self) -> WireTap:
        for addr, topics, suffix, rcvhwm in self._specs():
            t = threading.Thread(
                target=self._run,
                args=(addr, topics, suffix, rcvhwm),
                daemon=True,
                name=f"wiretap:{addr}",
            )
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(
        self,
        addr: str,
        topics: tuple[bytes, ...],
        suffix: str | None = None,
        rcvhwm: int | None = None,
    ) -> None:
        import zmq

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        for tp in topics:
            sock.setsockopt(zmq.SUBSCRIBE, tp)
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(
            zmq.CONFLATE, 0
        )  # keep the topic filter honest; we drop older frames ourselves
        if rcvhwm:
            sock.setsockopt(zmq.RCVHWM, rcvhwm)  # before connect: zmq applies it at connect
        sock.connect(addr)
        try:
            while not self._stop.is_set():
                try:
                    parts = sock.recv_multipart()
                except zmq.Again:
                    continue
                except Exception:  # noqa: BLE001 — a wire hiccup is not a reason to stop listening
                    time.sleep(0.2)
                    continue
                self.offer(parts, suffix=suffix)
        finally:
            sock.close(linger=0)

    # ---- data
    def offer(
        self, parts: list[bytes], now: float | None = None, suffix: str | None = None
    ) -> None:
        """Accept one wire frame [topic, meta_json, payload], or [topic, json] (the gripper
        services' two-part frames: the payload is then b""). Public so tests (and a replayer) can
        feed the tap without a socket. A `suffix` keys the frame as "<topic>:<suffix>"."""
        if len(parts) < 2:
            return
        topic = parts[0].decode(errors="replace")
        if suffix:
            topic = f"{topic}:{suffix}"
        try:
            meta = json.loads(parts[1]) if parts[1] else {}
        except ValueError:
            return
        payload = parts[2] if len(parts) > 2 else b""
        frame = (
            meta if isinstance(meta, dict) else {},
            payload,
            time.time() if now is None else now,
        )
        with self._lock:
            self._latest[topic] = frame
            ring = self._history.get(topic)
            if ring is not None:
                ring.append(frame)

    def latest(self, topic: str) -> tuple[dict, bytes, float] | None:
        """(meta, payload, t_received) of the newest frame on `topic`, or None."""
        with self._lock:
            return self._latest.get(topic)

    def age_s(self, topic: str, now: float | None = None) -> float | None:
        got = self.latest(topic)
        return None if got is None else (now or time.time()) - got[2]

    def recent(self, topic: str) -> list[tuple[dict, bytes, float]]:
        """The frames kept on `topic` as (meta, payload, t_received), oldest first: its HISTORY
        ring, or just the newest frame for a topic without one. Empty when nothing arrived."""
        with self._lock:
            ring = self._history.get(topic)
            if ring is not None:
                return list(ring)
            got = self._latest.get(topic)
            return [got] if got is not None else []

    def by_seq(
        self, topic: str, seq: int, run: str | None = None
    ) -> tuple[dict, bytes, float] | None:
        """The kept frame on `topic` whose meta names `seq` (and `run`, when given), or None when
        it is not, or no longer, kept. `seq` alone repeats after a unit restart, so a caller that
        holds a frame's run passes it; without one the newest match wins."""
        for frame in reversed(self.recent(topic)):
            meta = frame[0]
            if meta.get("seq") == seq and (run is None or meta.get("run") == run):
                return frame
        return None

    def nearest(
        self, topic: str, t: float, key: str = "t", tol_s: float = 0.1
    ) -> tuple[dict, bytes, float] | None:
        """The kept frame on `topic` whose meta[`key`] is closest to `t`, within `tol_s`, or None.

        `key` is the frame's own capture time ("t" on the body wire: the lowstate sample's time).
        A frame without a finite one is skipped, never matched by its receipt time: the drive
        republishes its latest sample at 20 Hz whether or not a new one arrived, so the time a frame
        arrived says nothing about when its joints were read. On a tie the later frame wins."""
        try:
            t = float(t)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(t):
            return None
        best, best_dt = None, None
        for frame in self.recent(topic):
            try:
                stamp = float(frame[0][key])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(stamp):
                continue
            dt = abs(stamp - t)
            if dt <= tol_s and (best_dt is None or dt <= best_dt):
                best, best_dt = frame, dt
        return best
