#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""G1 nav facade — the motion authority between the coding agent's device server, the
agent deck and the SONIC drive server.

Three ZMQ sockets, each served on its own thread:
  - the agent socket (REP, --socket; --socket-tcp adds a loopback TCP doorway):
    the device server's proposals, reads and stop verbs;
  - the read-only probe (REP, --probe-port): reads and proposals only, refused by
    name unless listed in PROBE_OK;
  - the nav write port (ROUTER, --nav-port): the deck's GO, HALT, map reset and
    floor fit (NAV_WRITE).
Every walk, turn, sidestep, arm stage and jaw motion is a card that waits for a
person's GO on the deck. ESCALATION IS AUTHENTICATED: a verb in TOKEN_REQUIRED
needs the gate token on every socket. DE-ESCALATION IS ALWAYS OPEN: HALT, stop and
a DENY never need it. While a walk runs, silence from the operator link for
--ext-deadman-s halts everything.

Motion goes to the SONIC drive server (--drive) — the safety authority (arm chain,
clamps, deadman, follow_path streaming). The facade never arms and has no
velocity servo of its own. Geometry comes from the Mid-360 sweep and the SLAM lane
on --lidar-pub, the camera (pano) from the stream server on --stream-host and
--stream-port. The wire contract is docs/WIRE.md.

Run in a venv with zmq + numpy + Pillow. On the Thor it is the `facade` unit
(argv in backends/g1_real/stack_supervisor.py), roughly:
    python backends/g1_mujoco/nav_facade.py \
        --socket ipc:///tmp/asena-g1-nav.sock \
        --drive tcp://127.0.0.1:5562 --lidar-pub 127.0.0.1:5561 \
        --plan-pub 5565 --probe-port 5566 --nav-port 5568 \
        --auth-token-file ~/.asena/gate_token --ext-deadman-s 5 \
        --stream-host 127.0.0.1 --stream-port 5571
"""

from __future__ import annotations

import argparse
import base64
import collections
import dataclasses
import hmac
import io
import json
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np
import zmq

from asena.nav.map.footprint import AGENT_RADIUS_M

logging.basicConfig(level=logging.INFO, format="%(levelname)s [g1-nav] %(message)s")
PROBE_OK = frozenset({"nav_upper_body",
                      "nav_gripper",
                      "nav_upper_body_pose",
                      "set_lane",
                      "nav_plan_goal",
                      "get_state", "nav_state", "lidar_floor_status",
                      "pixel_proposal",
                      "pixel_proposal_respond",
                      "nudge", "nav_campaign",
                      "pano",
                      "listen_result",
                      "slam_grid_raw"})
NAV_WRITE = frozenset({
    "nav_set_goal", "nav_tick", "nav_abandon", "nav_state", "nav_leg",
    "nav_campaign_go",
    "nav_halt",
    "reset_map",
    "lidar_floor_align",
})

LINK_MARK = "_link"

TOKEN_REQUIRED = frozenset({
    "nav_set_goal", "nav_tick", "nav_leg", "nav_campaign_go",
    "reset_map", "lidar_floor_align",
})


def check_auth(action: str, params: dict | None, token: str | None
               ) -> dict | None:
    """None = allowed; dict = the structured auth refusal.

    Pops ``params['token']`` either way so the secret never reaches
    dispatch, logs, or an echoed reply.
    """
    supplied = str((params or {}).pop("token", "") or "")
    if not token or action not in TOKEN_REQUIRED:
        return None
    if supplied and hmac.compare_digest(supplied, token):
        return None
    return {"status": "error", "error": "auth",
            "message": f"arming token required for '{action}' — escalation "
                       "is authenticated, de-escalation is always open"}

_PREVIEW_JOB = {"job_active": True,
                "job": {"tag": "preview", "progress_m": 0.0}}

log = logging.getLogger(__name__)

ARRIVE_RADIUS_M = 0.35
ARRIVE_RADIUS_MAX_M = 1.5
CAMPAIGN_MIN_S = 30.0
NEAR_ENOUGH_M = 1.2
JAW_POSTDATE_S = 0.025


def _wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class _Client:
    """Reconnecting ZMQ REQ client — ONE SOCKET PER THREAD, made on first use.

    ZMQ sockets are not thread-safe, and violating that does not raise an
    exception you can catch. It aborts the process:

        Assertion failed: pfd.revents & POLLIN (src/signaler.cpp:238)

    after which the facade's poller is dead, every port stops replying, and the
    deck shows nothing but timeouts.

    WHY OWNERSHIP LIVES HERE AND NOT AT THE CALL SITES. The previous shape was
    one shared socket plus a convention that background threads construct their
    own client. That convention was written down twice in comments and still
    broke three times in three commits, each a one-line `self.drive.…` leaking
    into a thread. The hand-plumbing was the recurring bug. A `threading.local`
    here makes `self.drive.state()` correct from ANY thread by construction —
    there is no longer a rule for a future edit to forget.

    A lock was the obvious alternative and is the wrong one: `call` blocks up to
    `rcv_ms` (15 s for a chunk submission), so a mutex would park the guard's
    20 Hz poll and the live loop's pose read behind a whole walk. The map would
    then age past MAP_MAX_AGE_S, guard_step would accumulate BLIND_TICKS and
    return "map unusable while moving" — trading a crash for a blind, spuriously
    stopping safety guard on a walking humanoid. Per-thread sockets cost one TCP
    connection each and have none of that coupling.

    Three sub-bugs of the shared socket that this also removes, none of which a
    per-call-site patch reaches:
      * `if self._sock is None: self._connect()` — two threads both see None,
        make two sockets, one is leaked and the attribute is overwritten.
      * `setsockopt(RCVTIMEO, …)` mutated a socket another thread was mid-call
        on, silently re-arming a 15 s chunk submission to 1500 ms.
      * the error path closed the socket another thread was blocked in
        `recv_json()` on — a use-after-free on libzmq's mailbox.
    """

    def __init__(self, path: str, rcv_ms: int = 60000):
        self._path = path
        self._rcv = rcv_ms
        self._ctx = zmq.Context.instance()
        self._tl = threading.local()

    def _sock(self):
        """This thread's socket, connected on first use."""
        s = getattr(self._tl, "sock", None)
        if s is None:
            s = self._ctx.socket(zmq.REQ)
            s.setsockopt(zmq.RCVTIMEO, self._rcv)
            s.setsockopt(zmq.SNDTIMEO, 5000)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(self._path)
            self._tl.sock = s
        return s

    def close_thread_socket(self) -> None:
        """Drop this thread's socket. A short-lived thread (the per-chunk guard)
        should call this on exit so its connection is not left to the GC."""
        s = getattr(self._tl, "sock", None)
        if s is not None:
            self._tl.sock = None
            try:
                s.close(linger=0)
            except Exception:                     # noqa: BLE001
                pass

    def call(self, action: str, params: dict | None = None,
             rcv_ms: int | None = None) -> dict:
        s = self._sock()
        try:
            s.setsockopt(zmq.RCVTIMEO, self._rcv if rcv_ms is None else rcv_ms)
            s.send_json({"action": action, "params": params or {}})
            return s.recv_json()
        except zmq.ZMQError as exc:
            self.close_thread_socket()
            return {"status": "error", "message": f"{action} -> {self._path}: {exc}"}


class DriveMotion:
    """Motion client over the SONIC drive server — the ONLY control path.

    Semantics: jobs are submitted then polled to completion
    (the polling is the deadman heartbeat); between jobs the drive server
    idles silently. The facade never arms — arming is a human step on the
    deck, same as on hardware.
    """

    def __init__(self, endpoint: str):
        self._c = _Client(endpoint, rcv_ms=15000)
        self.endpoint = endpoint

    token: str | None = None

    def call(self, action: str, params: dict | None = None,
             rcv_ms: int | None = None) -> dict:
        p = dict(params or {})
        if self.token:
            p.setdefault("token", self.token)
        return self._c.call(action, p, rcv_ms=rcv_ms)

    STATE_TIMEOUT_MS = 1500

    def state(self) -> dict:
        return self._c.call("get_state", rcv_ms=self.STATE_TIMEOUT_MS)



    def guard(self, st: dict | None = None) -> str | None:
        """Agent-legible reason motion is unavailable, or None when ready."""
        st = st or self.state()
        if st.get("status") != "ok":
            return f"drive server unreachable ({st.get('message', '?')})"
        if not st.get("motion_allowed"):
            return "drive server started without --allow-motion"
        if not st.get("armed"):
            return "robot not armed — arm it on the drive panel first"
        if not st.get("sonic_started"):
            return "SONIC not running — finish the ARM→LOAD→START chain on the drive panel"
        odom = st.get("odom") or {}
        if not odom.get("fresh"):
            return "odometry stale — check the robot link / sim tier"
        return None


class RealObs:
    """Observation client for the robot's sensor stream.

    Sourced from the stream server's PUB topics on the Thor (loopback): `pano`
    serves the Theta X equirectangular frame, downscaled with F/R/B/L heading
    ticks, through a freshness gate and a short resolution lease; `ping` lists
    the topics heard.
    """

    _rep_addr = ""
    _lease_at = 0.0

    _PANO_RING_MAX = 3

    def __init__(self, host: str, pub_port: int = 5561, rep_port: int = 5560):
        import collections
        import json
        import threading
        self._json = json
        self._pano_ring: collections.OrderedDict[int, np.ndarray] = \
            collections.OrderedDict()
        self._rep_addr = f"tcp://{host}:{rep_port}"
        self._lease_at = 0.0
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[dict, bytes]] = {}
        import zmq as _zmq
        sub = _zmq.Context.instance().socket(_zmq.SUB)
        sub.setsockopt(_zmq.RCVTIMEO, 1000)
        sub.subscribe(b"rgb360")
        sub.connect(f"tcp://{host}:{pub_port}")

        def loop() -> None:
            while True:
                try:
                    topic, meta_b, payload = sub.recv_multipart()
                except Exception:  # noqa: BLE001
                    continue
                with self._lock:
                    self._frames[topic.decode()] = (json.loads(meta_b), payload)
        threading.Thread(target=loop, daemon=True).start()

    def _latest(self, topic: str):
        with self._lock:
            return self._frames.get(topic)

    def health(self) -> dict:
        """Camera health for get_state: frame age + the
        cam_err/cam_batt bits that already RIDE the rgb360 meta (the Theta's
        60 s PTP poll attaches them; the X5 path carries its camera id).
        Until now nothing machine-readable consumed them — a thermal wedge
        was a red string in the deck header and a blind run looked clean."""
        item = self._latest("rgb360")
        if item is None:
            return {"frame_age_s": None, "cam_err": None, "cam_batt": None}
        meta = item[0]
        age = self._frame_age(meta)
        return {"frame_age_s": None if age is None else round(age, 2),
                "cam_err": meta.get("cam_err"),
                "cam_batt": meta.get("cam_batt"),
                "camera": meta.get("camera")}

    def _ring(self) -> dict:
        """The pano ring, created lazily — tests build RealObs via __new__
        (the class comment above explains why), so instance state that a
        partially-built object needs must not live only in __init__."""
        ring = getattr(self, "_pano_ring", None)
        if ring is None:
            import collections
            ring = self._pano_ring = collections.OrderedDict()
        return ring

    def _decode_ring(self, meta: dict, payload: bytes) -> tuple[np.ndarray, int]:
        """Decode an rgb360 JPEG once and cache it by `seq`; return (eq, seq).

        The ring keeps the most recent few, so a repeated call on the same
        frame re-uses the decoded pano.
        """
        ring = self._ring()
        seq = int(meta.get("seq", -1))
        cached = ring.get(seq) if seq >= 0 else None
        if cached is not None:
            ring.move_to_end(seq)
            return cached[0], seq
        from PIL import Image  # noqa: PLC0415
        eq = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
        if seq >= 0:
            t = float(meta.get("t") or meta.get("t_pub") or time.time())
            ring[seq] = (eq, t)
            while len(ring) > self._PANO_RING_MAX:
                ring.popitem(last=False)
        return eq, seq

    def _fresh(self, topic: str):
        """Newest frame, or an ERROR DICT if it is too old to act on.

        Fails CLOSED, like the lidar gate does — an old frame is not a slow
        frame, it is a picture of somewhere the robot no longer is. Without the
        gate a stalled publisher serves arbitrarily old observations, and the
        only symptom is a picture that does not match what is in front of the
        robot.

        While a resolution switch is in flight this WAITS rather than failing,
        because the gap is expected and self-clearing; outside that window a
        stale frame is a fault and says so.
        """
        deadline = max(time.time() + 0.25, self._switch_until)
        last_age = None
        while True:
            item = self._latest(topic)
            if item is not None:
                age = self._frame_age(item[0])
                if age is None:
                    return {"status": "error",
                            "message": f"{topic} frame carries no timestamp — "
                                       "cannot establish freshness"}
                if age <= self.FRAME_MAX_AGE_S:
                    return item
                last_age = age
            if time.time() >= deadline:
                break
            time.sleep(0.05)
        if last_age is None:
            return {"status": "error", "message": f"no {topic} frame yet"}
        return {"status": "error",
                "message": f"{topic} frame is {last_age:.1f}s old "
                           f"(max {self.FRAME_MAX_AGE_S}s) — refusing to plan "
                           "from a stale view"}

    LEASE_EVERY_S = 5.0
    LEASE_S = 15.0
    FRAME_MAX_AGE_S = 1.0
    SWITCH_GRACE_S = 14.0
    _switch_until = 0.0

    def _frame_age(self, meta: dict) -> float | None:
        """Seconds since capture, or None if the publisher sent no timestamp.

        RealObs runs ON the Thor beside the stream server, so meta["t"] and
        time.time() share a clock and this is a true capture-to-use latency.
        """
        t = meta.get("t") or meta.get("t_pub")
        return None if t is None else max(0.0, time.time() - float(t))

    def hires_lease(self) -> None:
        """Ask for 4K, briefly. Best-effort and non-fatal by construction.

        Runs on its own short-lived REQ socket rather than a shared one: this is
        called from the observation path, and a stream server that is restarting
        must degrade to a low-res frame, never block the thing that is about to
        decide whether the robot moves.
        """
        now = time.time()
        if not self._rep_addr or now - self._lease_at < self.LEASE_EVERY_S:
            return
        first = self._lease_at == 0.0
        self._lease_at = now
        if first:
            self._switch_until = now + self.SWITCH_GRACE_S

        def ask() -> None:
            sock = None
            try:
                sock = zmq.Context.instance().socket(zmq.REQ)
                sock.setsockopt(zmq.RCVTIMEO, 800)
                sock.setsockopt(zmq.SNDTIMEO, 800)
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(self._rep_addr)
                sock.send_json({"action": "theta_mode", "mode": "4K",
                                "lease_s": self.LEASE_S})
                sock.recv_json()
            except Exception:                     # noqa: BLE001
                log.debug("theta lease failed", exc_info=True)
            finally:
                if sock is not None:
                    sock.close(0)
        threading.Thread(target=ask, daemon=True).start()

    def call(self, action: str, params: dict | None = None) -> dict:
        p = params or {}
        if action == "ping":
            return {"status": "ok", "pong": True,
                    "topics": sorted(self._frames.keys())}
        if action == "pano":
            self.hires_lease()
            item = self._fresh("rgb360")
            if isinstance(item, dict):
                return item
            meta, payload = item
            eq, seq = self._decode_ring(meta, payload)
            max_w = min(1600, int(p.get("max_w", 1024)))
            from PIL import Image, ImageDraw  # noqa: PLC0415
            im = Image.fromarray(eq)
            if im.width > max_w:
                im = im.resize((max_w, max(1, round(im.height * max_w
                                                    / im.width))))
            draw = ImageDraw.Draw(im)
            for frac, label in ((0.5, "F"), (0.75, "R"), (0.25, "L"),
                                (0.005, "B"), (0.985, "B")):
                x = int(frac * (im.width - 1))
                draw.line([(x, 0), (x, 14)], fill=(255, 255, 0), width=2)
                draw.text((min(x + 3, im.width - 10), 2), label,
                          fill=(255, 255, 0))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            age = self._frame_age(meta)
            return {"status": "ok",
                    "jpeg_b64": base64.b64encode(buf.getvalue()).decode(),
                    "frame_id": seq, "w": im.width, "h": im.height,
                    "age_s": None if age is None else round(age, 3)}
        return {"status": "error", "message": f"unknown action '{action}'"}



def _plane_u8(xy, vals, n: int, half: float, res: float, scale: float) -> bytes:
    """Rasterise per-point values into an n*n uint8 plane, keeping the MAX.

    Shared by the height and memory-age planes. `scale` converts metres or
    seconds into the uint8 unit (100 -> centimetres, 10 -> deciseconds); 0
    means "no data", so genuine values are floored at 1.
    """
    out = np.zeros(n * n, np.uint8)
    if xy is None or len(xy) == 0:
        return out.tobytes()
    i = np.clip(((xy[:, 0] + half) / res).astype(np.int32), 0, n - 1)
    j = np.clip(((xy[:, 1] + half) / res).astype(np.int32), 0, n - 1)
    v = np.clip(np.rint(np.asarray(vals) * scale), 1, 255).astype(np.uint8)
    np.maximum.at(out, i * n + j, v)
    return out.tobytes()


def _height_raster(cloud, n: int, half: float, res: float) -> bytes:
    """Per-cell MAX obstacle height, as n*n uint8 centimetres (0 = no return).

    Sent alongside the occupancy state so the panel can colour by height. The
    CHECKER does not use this and must not appear to: anything inside the band
    is equally an obstacle to it, and a display that shades a 0.4 m box paler
    than a 1.7 m wall is showing the operator more than the verdict knows.

    uint8 cm caps at 2.55 m, comfortably above band_hi (1.70).
    """
    out = np.zeros(n * n, np.uint8)
    if cloud.z is None or len(cloud.xy) == 0:
        return out.tobytes()
    i = np.clip(((cloud.xy[:, 0] + half) / res).astype(np.int32), 0, n - 1)
    j = np.clip(((cloud.xy[:, 1] + half) / res).astype(np.int32), 0, n - 1)
    cm = np.clip(np.rint(cloud.z * 100.0), 1, 255).astype(np.uint8)
    flat = i * n + j
    np.maximum.at(out, flat, cm)
    return out.tobytes()


class LidarTap:
    """Latest Mid-360 sweep from the DDS republisher.

    Its own SUB on its own thread, deliberately NOT on the REP thread that
    serves motion: a CPU spike there already tripped SONIC's 1 s staleness
    watchdog three times in one session.

    Wire format is stream_server's `lidar` topic — json meta + float32 (N,4).
    `meta.frame == "flu"` means the publisher's left-handed y has already been
    corrected upstream; anything else and the extrinsic must do it, so we keep
    the flag rather than assuming.
    """

    def __init__(self, endpoint: str) -> None:
        import json
        import threading
        self._lock = threading.Lock()
        self._latest: tuple[dict, bytes, float] | None = None
        def _new_sub():
            s = zmq.Context.instance().socket(zmq.SUB)
            s.setsockopt(zmq.RCVTIMEO, 1000)
            s.setsockopt(zmq.RCVHWM, 4)
            s.subscribe(b"lidar")
            s.subscribe(b"slam_pose")
            s.subscribe(b"slam_map")
            s.connect(endpoint if "://" in endpoint else f"tcp://{endpoint}")
            return s

        sub = _new_sub()
        self._slam: tuple[float, float, float, float] | None = None
        self._slam_map: tuple[dict, bytes, float] | None = None
        self._crumbs: collections.deque = collections.deque(maxlen=6000)

        def _on_slam(meta_b: bytes) -> None:
            from asena.nav.slam_frame import flu_pose  # noqa: PLC0415
            m = json.loads(meta_b)
            pos = m.get("position") or [0.0, 0.0, 0.0]
            fx, fy, _, fyaw = flu_pose(
                pos, m.get("quat_xyzw") or [0.0, 0.0, 0.0, 1.0])
            with self._lock:
                self._slam = (fx, fy, fyaw, time.monotonic())
                last = self._crumbs[-1] if self._crumbs else None
                if (last is None
                        or math.hypot(pos[0] - last[0], pos[1] - last[1])
                        >= 0.15):
                    self._crumbs.append((float(pos[0]), float(pos[1])))

        def loop() -> None:
            nonlocal sub
            silent_s = 0.0
            while True:
                try:
                    topic, meta_b, payload = sub.recv_multipart()
                    silent_s = 0.0
                except Exception:  # noqa: BLE001
                    silent_s += 1.0
                    if silent_s >= 10.0:
                        try:
                            sub.close(linger=0)
                        except Exception:  # noqa: BLE001
                            pass
                        sub = _new_sub()
                        silent_s = 0.0
                    continue
                if topic == b"slam_pose":
                    try:
                        _on_slam(meta_b)
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                if topic == b"slam_map":
                    try:
                        with self._lock:
                            self._slam_map = (json.loads(meta_b), payload,
                                              time.monotonic())
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                if topic != b"lidar":
                    continue
                while True:
                    try:
                        t2, meta_b2, payload2 = sub.recv_multipart(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    except Exception:  # noqa: BLE001
                        break
                    if t2 == b"slam_pose":
                        try:
                            _on_slam(meta_b2)
                        except Exception:  # noqa: BLE001
                            pass
                    elif t2 == b"slam_map":
                        try:
                            with self._lock:
                                self._slam_map = (json.loads(meta_b2),
                                                  payload2, time.monotonic())
                        except Exception:  # noqa: BLE001
                            pass
                    elif t2 == b"lidar":
                        meta_b, payload = meta_b2, payload2
                self._record_latest(json.loads(meta_b), payload, time.monotonic())
        threading.Thread(target=loop, daemon=True).start()

    def _record_latest(self, meta: dict, payload: bytes, received: float) -> None:
        """Detect stream epochs at the single ingress, not in racing consumers."""
        with self._lock:
            previous = self._latest
            epoch = getattr(self, "_stream_epoch", 0)
            if previous is not None:
                old, _, rx = previous
                old_t, new_t = float(old.get("t", 0)), float(meta.get("t", 0))
                if (received - rx > 3.0 or new_t < old_t - 0.05
                        or (meta.get("src"), meta.get("frame"), bool(meta.get("rpy")))
                        != (old.get("src"), old.get("frame"), bool(old.get("rpy")))):
                    epoch += 1
            self._stream_epoch = epoch
            self._latest = ({**meta, "_stream_epoch": epoch}, payload, received)

    def slam_pose(self) -> tuple[float, float, float, float] | None:
        """(x, y, yaw, age_s) in the FLU-converted SLAM frame, or None."""
        with self._lock:
            got = self._slam
        if got is None:
            return None
        x, y, yaw, t = got
        return x, y, yaw, time.monotonic() - t

    def crumbs(self) -> list[tuple[float, float]]:
        """Everywhere the robot's centre has been (RAW frame, this session)."""
        with self._lock:
            return list(self._crumbs)

    def clear_crumbs(self) -> None:
        """New SLAM frame = old track is ghosts. Called on map reset and on
        pose-anchor flips, same policy as the remembered terrain cells."""
        with self._lock:
            self._crumbs.clear()

    def slam_map(self) -> tuple[dict, bytes, float] | None:
        """(meta, planes, age_s) — latest slam_map grid (RAW frame), or None."""
        with self._lock:
            got = self._slam_map
        if got is None:
            return None
        meta, planes, t = got
        return meta, planes, time.monotonic() - t

    def latest(self) -> tuple[dict, np.ndarray, float] | None:
        """(meta, (N,4) points, age_s) or None if nothing has arrived."""
        with self._lock:
            got = self._latest
        if got is None:
            return None
        meta, payload, t = got
        pts = np.frombuffer(payload, dtype=np.float32).reshape(-1, 4)
        return meta, pts, time.monotonic() - t


class NavFacade:
    lidar = None
    _plan_pub = None
    _pub_lock = threading.Lock()
    _tmap = None
    _tmap_lock = None
    _tmap_lock_timeout = 2.0
    _tmap_t = 0.0
    _decision_t = 0.0
    _guard_events = collections.deque(maxlen=16)
    _chunk_seq = 0
    _guard_stop = None
    _fsm = None
    _route_keeper = None
    _guard_thread = None
    last_guard = None
    _last_plan: dict = {}
    _pixel_proposal: dict = {}
    _last_cloud = None

    @classmethod
    def _retire_guard_flag(cls, flag_path: str) -> bool:
        """The guard is never enabled, so a leftover persistence
        flag can only mislead. Returns True if a stale flag was found (and
        removed). guard_enabled is False on every path out of here."""
        cls.guard_enabled = False
        found = False
        try:
            if Path(flag_path).exists():
                found = True
                log.warning("stale guard-on flag %s found — IGNORED and "
                            "removed: the guard is never enabled on this "
                            "platform", flag_path)
                Path(flag_path).unlink(missing_ok=True)
        except OSError:
            pass
        log.warning("IN-FLIGHT GUARD is OBSERVE-ONLY — the only state it has: "
                    "verdicts recorded and drawn, nothing stopped "
                    "except by the drive's own aborts and the human e-stop.")
        return found

    def __init__(self, drive_endpoint: str, stream_host: str = "",
                 stream_port: int = 0, lidar_pub: str = "",
                 plan_pub_port: int = 0, live_plan_hz: float = 0.0):
        self._retire_guard_flag(self._GUARD_ON_FLAG)
        self.drive = DriveMotion(drive_endpoint)
        self.lidar = LidarTap(lidar_pub) if lidar_pub else None
        self._pub_lock = threading.Lock()
        self._guard_events = collections.deque(maxlen=16)
        if plan_pub_port:
            self._plan_pub = zmq.Context.instance().socket(zmq.PUB)
            self._plan_pub.setsockopt(zmq.SNDHWM, 2)
            self._plan_pub.setsockopt(zmq.LINGER, 0)
            self._plan_pub.bind(f"tcp://0.0.0.0:{plan_pub_port}")
            self._live_plan_hz = float(live_plan_hz)
        self.obs = RealObs(stream_host or "127.0.0.1",
                           pub_port=stream_port or 5561,
                           rep_port=(stream_port or 5561) - 1)
        self._path_total = 0.0

    def get_state(self) -> dict:
        """Agent-style pose + drive readiness (position/heading contract kept)."""
        st = self.drive.state()
        if st.get("status") != "ok":
            return st
        odom = st.get("odom") or {}
        pos = odom.get("position", [0.0, 0.0, 0.79])
        map_pose = None
        slam = self._slam_fresh()
        if slam is not None:
            map_pose = {"position": [round(slam[0], 3), round(-slam[1], 3)],
                        "heading_deg": round(math.degrees(-slam[2]), 1)}
        drive_pl = st.get("path_length")
        return {
            "position": [float(pos[0]), float(pos[1]),
                         float(pos[2]) if len(pos) > 2 else 0.79],
            "heading": round(math.degrees(float(odom.get("yaw", 0.0))), 2),
            "map_pose": map_pose,
            "path_length": (round(float(drive_pl), 3) if drive_pl is not None
                            else round(self._path_total, 3)),
            "boot_id": self._boot_id or "?",
            "last_halt": getattr(self, "_last_halt", None),
            "armed": st.get("armed"), "job_active": st.get("job_active"),
            "sonic_started": st.get("sonic_started"),
            "anchor_err_deg": st.get("anchor_err_deg"),
            "odom_fresh": odom.get("fresh"),
            "soc": (odom.get("bms") or {}).get("soc"),
            "battery_floor": st.get("battery_floor"),
            "guard_enabled": self.guard_enabled,
            "camera": (self.obs.health()
                       if hasattr(getattr(self, "obs", None), "health")
                       else None),
            "job": st.get("job"),
            "last_result": st.get("last_result"),
            "grippers": st.get("grippers") or {},
        }

    _pose_src: str | None = None
    _tmap_clear_pending = False
    _pose_frame_changed = False
    POSE_SLAM_FRESH_S = 1.0

    _slam_hold: tuple[float, float, float] | None = None
    HOLD_XY_M = 0.03
    HOLD_YAW_RAD = 0.014

    def _slam_fresh(self) -> tuple[float, float, float] | None:
        if self.lidar is None:
            return None
        got = getattr(self.lidar, "slam_pose", lambda: None)()
        if got is None or got[3] > self.POSE_SLAM_FRESH_S:
            self._slam_hold = None
            return None
        x, y, yaw = got[0], got[1], got[2]
        h = self._slam_hold
        if (h is not None
                and math.hypot(x - h[0], y - h[1]) < self.HOLD_XY_M
                and abs(_wrap(yaw - h[2])) < self.HOLD_YAW_RAD):
            return h
        self._slam_hold = (x, y, yaw)
        return x, y, yaw

    def _note_pose_src(self, src: str) -> None:
        if src == self._pose_src:
            return
        prev, self._pose_src = self._pose_src, src
        if prev is not None:
            self._tmap_clear_pending = True
            self._tmap_keep_near_pending = False
            self._pose_frame_changed = True
            self._stop_campaign("pose anchor flipped")
            if self.lidar is not None:
                self.lidar.clear_crumbs()
            import uuid as _uuid
            self._boot_id = _uuid.uuid4().hex[:10]
            log.warning("pose anchor switched %s -> %s: terrain map will be "
                        "cleared, active goal abandoned", prev, src)
        else:
            log.info("pose anchor: %s", src)

    def _base_pose(self, st: dict | None = None
                   ) -> tuple[float, float, float, float]:
        """(x, y, z, yaw_rad) — SLAM-anchored when the lane runs,
        drive-odom otherwise. z always comes from leg odom (body height).
        `st`: a drive state the caller already holds (nav_tick polls the
        drive once per tick, not twice)."""
        if not isinstance(st, dict):
            st = self.drive.state()
        odom = st.get("odom") or {}
        pos = odom.get("position", [0.0, 0.0, 0.79])
        z = float(pos[2]) if len(pos) > 2 else 0.79
        slam = self._slam_fresh()
        if slam is not None:
            self._note_pose_src("slam")
            return slam[0], slam[1], z, slam[2]
        self._note_pose_src("leg")
        return float(pos[0]), float(pos[1]), z, float(odom.get("yaw", 0.0))

    def _pose_at_age(self, age_s: float | None
                     ) -> tuple[float, float, float, bool]:
        """(x, y, yaw) as of ``age_s`` ago, and whether it could be back-dated.

        WHY THIS EXISTS. The live plan folds each lidar sweep into the terrain
        map at the pose the robot had WHEN THE SWEEP WAS TAKEN, `age_s` ago. The
        pose at reply time would place every cell of a walking robot's sweep off
        by the distance covered in `age_s`, and everything downstream (the
        checker, the guard) would inherit it.

        First-order back-projection off the odom twist, which `rt/odommodestate`
        publishes in the WORLD frame at ~500 Hz. Exact enough while `age_s` is
        small; the returned flag is False when the age is unknown, so callers
        can refuse to trust the anchor rather than silently using a wrong one.
        """
        st = self.drive.state()
        odom = st.get("odom") or {}
        pos = odom.get("position", [0.0, 0.0, 0.79])
        x, y, yaw = float(pos[0]), float(pos[1]), float(odom.get("yaw", 0.0))
        slam = self._slam_fresh()
        if slam is not None:
            self._note_pose_src("slam")
            x, y, yaw = slam
        else:
            self._note_pose_src("leg")
        if age_s is None:
            return x, y, yaw, False
        a = max(0.0, float(age_s))
        vel = odom.get("velocity") or []
        if len(vel) >= 2:
            x -= float(vel[0]) * a
            y -= float(vel[1]) * a
        yaw -= float(odom.get("yaw_speed", 0.0)) * a
        return x, y, yaw, True

    def _base_xy_yaw(self, st: dict | None = None) -> tuple[float, float, float]:
        x, y, _, yaw = self._base_pose(st)
        return x, y, yaw

    def _slam_grid(self):
        """(hits, seen, height_dm|None, base_dm|None, res, half) from the
        slam_map wire, or None.

        `base_dm` (plane 4) is the UNDERSIDE of each cell's
        structure. Both planes are read by size, not by the meta's `planes`
        count, so a bridge and a facade that disagree about the wire version
        degrade to the older behaviour instead of misreading a plane."""
        got = getattr(self.lidar, "slam_map", lambda: None)() if self.lidar else None
        if got is None or got[2] > self.SLAM_MAP_FRESH_S:
            return None
        meta, planes, _ = got
        n = int(meta["n"])
        a = np.frombuffer(planes, np.uint8)
        if a.size < 2 * n * n:
            return None
        height = (a[2 * n * n:3 * n * n].reshape(n, n).astype(np.int32)
                  if a.size >= 3 * n * n else None)
        base = (a[3 * n * n:4 * n * n].reshape(n, n).astype(np.int32)
                if a.size >= 4 * n * n else None)
        return (a[:n * n].reshape(n, n).astype(np.int32),
                a[n * n:2 * n * n].reshape(n, n).astype(np.int32),
                height, base, float(meta["res"]), float(meta["half"]))

    ANNOUNCE_NAV_STATE = False

    guard_enabled = False

    _GUARD_ON_FLAG = "/tmp/asena_guard_on"

    STILL_V = 0.06
    STILL_VYAW = 0.12
    STILL_HOLD_S = 0.7
    STILL_TIMEOUT_S = 3.0

    def _wait_still(self) -> float:
        """Block until the robot is still and the sweep has refreshed.

        THE BLURRED SAFETY PLAN: a proposal made just after (or during) motion
        plans against a sweep whose batches were taken while the base was
        moving — the points smear along the path, and the checker judges
        clearance against smear. Waiting costs at most STILL_TIMEOUT_S and is
        FAIL-OPEN: a dead drive link or a robot that never settles proceeds
        with whatever sweep exists, because refusing to plan would be a worse
        failure than planning on blur. Returns seconds waited (0.0 = was
        already still).
        """
        t0 = time.monotonic()
        still_since = None
        while time.monotonic() - t0 < self.STILL_TIMEOUT_S:
            st = self.drive.state()
            od = (st.get("odom") or {}) if isinstance(st, dict) else {}
            v = od.get("velocity") or [9, 9, 9]
            moving = (math.hypot(float(v[0]), float(v[1])) > self.STILL_V
                      or abs(float(od.get("yaw_speed") or 9)) > self.STILL_VYAW)
            if st.get("status") != "ok":
                break
            if not moving:
                if still_since is None:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since >= self.STILL_HOLD_S:
                    return time.monotonic() - t0
            else:
                still_since = None
            time.sleep(0.08)
        return time.monotonic() - t0

    def _announce(self, key: str, text: str, gap: float = 8.0) -> None:
        """Deterministic voice line via the drive — never raises,
        never blocks the caller meaningfully (drive spawns the TTS)."""
        if not self.ANNOUNCE_NAV_STATE:
            return
        try:
            self.drive.call("announce",
                            {"key": key, "text": text, "min_gap_s": gap})
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _arrived_nearby(remaining: float, in_wall: bool = False) -> dict:
        """Arrival, one ring out: the goal's own spot cannot be stood on.

        The reason is the TEACHING — it is relayed to the model verbatim, and
        it must convert "I did not reach the exact coordinate" into "I am
        beside the thing; now use my eyes", or the model re-issues
        goto to close a gap that physically cannot close.

        ``in_wall``: the map calls the goal's spot a WALL right
        now. That wall can be a person standing where the robot started
        (the map holds a still person as a wall) — so the teaching must not say
        "object sighting"; it says what the map says and hands over to the
        eyes."""
        if in_wall:
            return {"result": "arrived_nearby",
                    "reason": (f"you are {remaining:.1f} m from the goal; the "
                               "map reads its spot as a WALL right now — a "
                               "real wall, or a PERSON standing there (the "
                               "map keeps what it last saw). This is as close "
                               "as the map allows: treat it as ARRIVED, "
                               "look with pano or observe and use your EYES; "
                               "if a person is there, speak to them (say). Do "
                               "not re-issue goto for the same spot.")}
        return {"result": "arrived_nearby",
                "reason": (f"you are {remaining:.1f} m from the goal and its "
                           "own spot is not standable — normal for an object "
                           "sighting: the coordinate IS the object (ranged "
                           "to ~±1 m) and you cannot stand inside it. Treat "
                           "this as ARRIVED: look with pano or observe, "
                           "confirm the target with your EYES, and nudge for "
                           "any final short step. Do not re-issue goto for a "
                           "closer stand.")}

    NUDGE_MAX_M = 1.0
    NUDGE_MIN_M = 0.25
    SIDESTEP_MIN_M = 0.12
    SIDESTEP_MAX_M = 0.30
    SIDESTEP_WATCH_S = 30.0

    def nudge(self, params: dict) -> dict:
        """Atomic micro-motion: turn in place
        and/or one short straight step, through the SAME shadow pipeline as
        every leg card — planned from stillness, clearance-checked against live
        lidar, walked only after the operator's GO. The raw primitives exist
        on the drive (move_delta), and the toolset keeps those out of the agent's
        hands; this is the gated way to ask for them.

        turn_deg > 0 is LEFT (body FLU, CCW). A step is walked as a leg to
        the point at that bearing, so the robot ENDS FACING the way it
        stepped; a pure turn (forward_m 0) runs the drive's yaw job under the
        same proposal gate (nav_leg turn_deg).

        sideways_m steps SIDEWAYS with the heading held: + is
        LEFT like turn_deg, SIDESTEP_MIN_M..SIDESTEP_MAX_M, used ALONE. No leg
        is planned — the drive's move_delta strafes below FACE_TRAVEL_MIN_M
        with the facing held and rotates back within its yaw tolerance — so
        the strip beside the robot is checked on the terrain map's MEMORY (the
        lidar is blind inside 0.55 m) and the card counts the cells it never
        saw. Its own card (src 'sidestep'); the GO is nav_leg's sidestep branch."""
        try:
            turn = max(-180.0, min(180.0,
                                   float(params.get("turn_deg") or 0.0)))
            fwd = max(0.0, min(self.NUDGE_MAX_M,
                               float(params.get("forward_m") or 0.0)))
        except (TypeError, ValueError):
            return {"result": "reselect",
                    "reason": "need numeric turn_deg and/or forward_m"}
        try:
            sw = float(params.get("sideways_m") or 0.0)
        except (TypeError, ValueError):
            return {"result": "reselect", "reason": "need a numeric sideways_m"}
        if sw:
            return self._propose_sidestep(sw, turn, fwd)
        if abs(turn) < 2.0 and fwd < 0.05:
            return {"result": "reselect",
                    "reason": "nothing to do — give turn_deg (±180, + = left)"
                              " and/or forward_m (0.25–1.0)"}
        if 0.0 < fwd < self.NUDGE_MIN_M and fwd >= 0.05:
            return {"result": "reselect",
                    "reason": f"step too small — {fwd:.2f} m is below the "
                              f"gait's clean step ({self.NUDGE_MIN_M} m "
                              "minimum). Step at least that far, or turn in "
                              "place, or just look (pano or observe) from here."}
        pend = self._pixel_proposal
        if (pend.get("state") == "proposed"
                and time.time() - float(pend.get("t", 0)) < 900):
            self._pixel_proposal = {**pend, "t_ping": time.time()}
            return {"result": "pending",
                    "reason": "previous proposal still awaiting the operator "
                              "— re-attached to it"}
        th = math.radians(turn)
        if fwd < 0.05:
            route = {"status": "turn_only",
                     "reason": f"turn {turn:+.0f}° in place",
                     "waypoints": [], "length_m": 0.0}
            self._pixel_proposal = {
                "status": "ok", "x": 0.0, "y": 0.0, "range_m": 0.0,
                "turn_deg": round(turn, 1), "src": "nudge", "route": route,
                "t": time.time(), "state": "proposed"}
            self._announce("prop", "Awaiting approval.", 10.0)
            return {"result": "proposed", "turn_deg": round(turn, 1),
                    "goal": {"x": 0.0, "y": 0.0, "range_m": 0.0},
                    "route": {"status": "turn_only",
                              "reason": route["reason"]},
                    "reason": "shadow mode — turn proposed to the "
                              "operator's deck"}
        gx, gy = fwd * math.cos(th), fwd * math.sin(th)
        self._wait_still()
        gp = self.dispatch("nav_plan_goal", {"x": gx, "y": gy, "max_wp": 12})
        res = (gp.get("result") or {}) if gp.get("status") == "ok" else {}
        from asena.nav.planner.astar import narrate  # noqa: PLC0415
        if res:
            reason = narrate(res.get("status", ""),
                             length_m=float(res.get("length_m") or 0.0),
                             full_length_m=float(res.get("full_length_m") or 0.0),
                             min_clearance_m=float(res.get("min_clearance_m") or 0.0),
                             truncated=bool(res.get("truncated")),
                             pulled_m=float(res.get("pulled_m") or 0.0))
        else:
            reason = f"REJECTED: planner error — {gp.get('message', 'no verdict')}"
        route = {"status": res.get("status", gp.get("message", "error")),
                 "reason": reason, "waypoints": res.get("waypoints", []),
                 "length_m": res.get("length_m"),
                 "min_clearance_m": res.get("min_clearance_m")}
        if not route["waypoints"]:
            return {"result": "reselect",
                    "reason": f"the step is blocked — {route['reason']}"}
        self._pixel_proposal = {
            "status": "ok", "x": round(gx, 2), "y": round(gy, 2),
            "range_m": round(fwd, 2), "turn_deg": round(turn, 1),
            "src": "nudge", "route": route,
            "t": time.time(), "state": "proposed"}
        self._announce("prop", "Awaiting approval.", 10.0)
        return {"result": "proposed",
                "goal": {"x": round(gx, 2), "y": round(gy, 2),
                         "range_m": round(fwd, 2)},
                "turn_deg": round(turn, 1),
                "route": {"status": route["status"],
                          "reason": route["reason"],
                          "n_wp": len(route["waypoints"])},
                "reason": "shadow mode — step proposed to the operator's "
                          "deck"}

    def _propose_sidestep(self, dy: float, turn: float, fwd: float) -> dict:
        """nudge(sideways_m): the sidestep card. Alone and within its bounds,
        then the pending re-attach every nudge has, stillness, the lateral strip on the map,
        the endpoint for the deck's BEV and the record: src 'sidestep', route.status 'sidestep'
        — its own status: the GO runs the strafe, never a planned leg. The
        endpoint rides as leg_target in the AGENT frame (y negated), the field the
        deck already draws as the amber dot of a leg card."""
        if turn or fwd:
            return {"result": "reselect",
                    "reason": "sideways_m is used alone — turn or step first, then sidestep"}
        if not (self.SIDESTEP_MIN_M <= abs(dy) <= self.SIDESTEP_MAX_M):
            return {"result": "reselect",
                    "reason": (f"sideways_m must be {self.SIDESTEP_MIN_M:.2f}.."
                               f"{self.SIDESTEP_MAX_M:.2f} m (a shorter step does not happen: "
                               "the drive's arrival tolerance is 0.10 m; a longer one is a walk)")}
        pend = self._pixel_proposal
        if (pend.get("state") == "proposed"
                and time.time() - float(pend.get("t", 0)) < 900):
            self._pixel_proposal = {**pend, "t_ping": time.time()}
            return {"result": "pending",
                    "reason": "previous proposal still awaiting the operator "
                              "— re-attached to it"}
        self._wait_still()
        px, py, yaw = self._base_xy_yaw()
        min_clear, n_unknown, why = self._lateral_strip(dy, (px, py, yaw))
        if why:
            return {"result": "reselect", "reason": why}
        word = "LEFT" if dy > 0 else "RIGHT"
        wx, wy = px - math.sin(yaw) * dy, py + math.cos(yaw) * dy
        route = {"status": "sidestep",
                 "reason": (f"SIDESTEP {abs(dy):.2f} m to your {word} — heading held (±4°) · "
                            f"strip beside you clear {min_clear:.2f} m in the map ({n_unknown} "
                            "cells unseen — the lidar is blind inside 0.55 m: look at the floor "
                            f"by the {word.lower()} foot)"),
                 "waypoints": [], "length_m": round(abs(dy), 2),
                 "min_clearance_m": round(min_clear, 2)}
        self._pixel_proposal = {
            "status": "ok", "x": 0.0, "y": 0.0, "range_m": round(abs(dy), 2), "turn_deg": 0.0,
            "src": "sidestep", "sideways_m": dy,
            "leg_target": [round(wx, 2), round(-wy, 2)], "route": route,
            "t": time.time(), "state": "proposed"}
        self._announce("prop", "Awaiting approval.", 10.0)
        return {"result": "proposed", "sideways_m": dy,
                "route": {"status": "sidestep", "reason": route["reason"]},
                "reason": "shadow mode — sidestep proposed to the operator's deck"}

    def _lateral_strip(self, dy: float, pose=None) -> tuple[float, int, str]:
        """The strip beside the robot for a sidestep of `dy` (+ = LEFT), read off the terrain
        map: (min clearance m, UNKNOWN cells, why not) — a non-empty why refuses. The map is
        the walk's own (LocalTerrainMap memory rendered body-frame under its lock, refused when
        absent or stale past MAP_MAX_AGE_S as nav_plan_goal refuses it); body (0, y) is read in
        EVERY cell the strip from 0 to dy crosses — at each cell edge and at the exact endpoint
        — and the grid's distance to the nearest OCCUPIED cell taken at each, against the
        radius the walk plans with (AGENT_RADIUS_M). MEMORY, on purpose: the
        lidar is blind inside 0.55 m (its own body), so the strip's cells were seen earlier or
        audited by standing there; UNKNOWN cells are counted for the card, never refused (the
        person looks at the floor beside that foot). `pose` is the body pose to render in,
        read before the lock so no drive RPC waits under it."""
        from asena.nav.map.occupancy import UNKNOWN  # noqa: PLC0415
        if self._tmap is None or self._tmap_lock is None:
            return 0.0, 0, "no terrain map — the sidestep needs the map"
        pose = pose if pose is not None else self._base_xy_yaw()
        if not self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
            return 0.0, 0, "map lock timeout — the sidestep needs the map"
        try:
            age = time.time() - self._tmap_t
            if age > self.MAP_MAX_AGE_S:
                return 0.0, 0, f"map stale by {age:.1f}s — the sidestep needs the map"
            grid = self._tmap.to_occupancy(pose, half=2.0, res=0.05)
        finally:
            self._tmap_lock.release()
        res, span = float(grid.res), abs(dy)
        edges = [i * res for i in range(1, int(math.floor(span / res + 1e-9)) + 1)]
        if not edges or span - edges[-1] > 1e-9:
            edges.append(span)
        n = grid.n
        i0 = min(max(int(grid.half / grid.res + 1e-6), 0), n - 1)
        cells: list[tuple[float, int]] = []
        for y in [0.0] + [math.copysign(e, dy) for e in edges]:
            j_cell = min(max(int((y + grid.half) / res + 1e-6), 0), n - 1)
            if not cells or cells[-1][1] != j_cell:
                cells.append((y, j_cell))
        ys = [y for y, _ in cells]
        jj = np.array([j_cell for _, j_cell in cells], dtype=np.int64)
        ii = np.full(len(jj), i0)
        clear = grid.dist[ii, jj]
        n_unknown = int(np.count_nonzero(grid.state[ii, jj] == UNKNOWN))
        j = int(np.argmin(clear))
        min_clear = min(float(clear[j]), float(grid.half))
        if min_clear < AGENT_RADIUS_M:
            word = "LEFT" if dy > 0 else "RIGHT"
            return min_clear, n_unknown, (
                f"the strip to your {word} is blocked in the map: {min_clear:.2f} m of clearance "
                f"at {abs(ys[j]):.2f} m (the robot needs {AGENT_RADIUS_M:.2f} m)")
        return min_clear, n_unknown, ""

    CAMPAIGN_MAX_S = 240.0
    CAMPAIGN_LEG_M_AGENT = 2.0
    nav_port: int | None = None
    _campaign_stop = None

    def _stop_campaign(self, why: str) -> None:
        ev = self._campaign_stop
        if ev is not None and not ev.is_set():
            ev.why = why
            ev.set()
            log.warning("campaign stopped: %s", why)

    _boot_id: str = ""

    EXT_DEADMAN_S = 0.0
    _ext_last_req = 0.0

    def _ext_deadman_tripped(self) -> bool:
        return (self.EXT_DEADMAN_S > 0
                and time.monotonic() - self._ext_last_req > self.EXT_DEADMAN_S)

    _listen: dict = {}
    _auth_token: str | None = None

    LANE_TTL_S = 90.0

    def _lane(self) -> str | None:
        ln = getattr(self, "_lane_st", None)
        if not ln or time.time() - ln.get("t", 0.0) > self.LANE_TTL_S:
            return None
        return ln.get("name") or None

    def set_lane(self, params: dict) -> dict:
        """The device server tells the facade which lane is running (its beacon). The arm-chain
        and jaw cards are served only while it says `coding_agent`. Tokenless: it grants no
        motion — every card still waits for a person's GO — and letting it expire refuses those
        cards again."""
        name = params.get("lane")
        self._lane_st = {"name": str(name) if name else None, "t": time.time()}
        return {"status": "ok", "lane": self._lane(), "ttl_s": self.LANE_TTL_S}

    _chain: dict | None = None
    STAGE_MAX = 6
    STAGE_JOIN_TOL_RAD = 0.3
    STAGE_KEEP_S = 30.0
    KEEP_EXPIRY_GRACE_S = 2.0
    GRIP_WAIT_S = 12.0
    GRIPPER_SIDES = ("right", "left")
    GRIPPER_ACTIONS = ("open", "close", "release")
    GRIP_MOTION_STATES = ("HOMING", "CALIBRATING", "MOVING", "GRASPING", "RELEASING")
    GRIP_OUTCOMES = {"close": ("HOLDING", "EMPTY"), "open": ("READY",), "release": ("READY",)}

    @staticmethod
    def _check_rows(rows) -> str | None:
        """The arm card's row belt: None for rows the drive will take, else
        the refusal."""
        if not (2 <= len(rows) <= 64) or any(len(r) != 18 for r in rows):
            return "rows must be 2..64 entries of [t_s, 17 targets]"
        try:
            vals = [float(v) for r in rows for v in r]
        except (TypeError, ValueError):
            return "rows must be numeric"
        if (not all(math.isfinite(v) for v in vals)
                or any(abs(float(v)) > math.pi for r in rows for v in r[1:])):
            return "rows must be finite and joint targets within ±π rad"
        return None

    def _check_stage(self, k: int, st, chain_summary: str) -> tuple[dict, str]:
        """One stage as it came -> (the stage the store keeps, "") or ({}, why not).

        An arm stage is {kind 'arm', name, rows, summary?, preview?, side?}: rows through the
        row belt, the preview through the preview shape check, the summary the stage's own
        (the device puts the grasp line first in it) or the chain's. A gripper stage is
        {kind 'gripper', name?, side, action, width_mm?, hold_nm?, expect_width_mm?}: the right
        side only, an action the drive serves, its numbers finite — the service's own bounds
        (3..91 mm, 0.05..0.5 Nm) come back through the watcher as its refusal."""
        if not isinstance(st, dict):
            return {}, f"stage {k}: each stage is an object with kind, name and its fields"
        kind = st.get("kind")
        if kind not in ("arm", "gripper"):
            return {}, f"stage {k}: kind must be 'arm' or 'gripper'"
        raw = st.get("name")
        if not raw and kind == "gripper":
            raw = st.get("action")
        name = " ".join(str(raw or "").split())[:24]
        if not name:
            return {}, f"stage {k}: name must be a short word (reach, close, lift, ...)"
        out = {"k": k, "kind": kind, "name": name}
        if kind == "arm":
            rows = st.get("rows") or []
            err = self._check_rows(rows)
            if err:
                return {}, f"stage {k} ({name}): {err}"
            pv, why = _valid_preview(st.get("preview"))
            if why:
                return {}, f"preview refused at stage {k}: {why}"
            side = st.get("side")
            if side is not None and side not in ("left", "right"):
                return {}, f"stage {k} ({name}): side must be 'left' or 'right'"
            out.update(rows=rows, preview=pv,
                       summary=str(st.get("summary") or chain_summary)[:160])
            if side is not None:
                out["side"] = side
            return out, ""
        side = st.get("side")
        if side not in self.GRIPPER_SIDES:
            return {}, f"stage {k} ({name}): side must be right or left"
        action = st.get("action")
        if action not in self.GRIPPER_ACTIONS:
            return {}, f"stage {k} ({name}): action must be open, close or release"
        out.update(side=side, action=action)
        for key in ("width_mm", "hold_nm", "expect_width_mm"):
            v = st.get(key)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return {}, f"stage {k} ({name}): {key} must be a finite number"
            out[key] = float(v)
        return out, ""

    @staticmethod
    def _stage_fields(st: dict) -> dict:
        """The light fields of a stage the record carries — name, kind and, when the stage has
        them, side, action, width_mm, hold_nm — never its rows or preview."""
        return {"name": st["name"], "kind": st["kind"],
                **{k: st[k] for k in ("side", "action", "width_mm", "hold_nm") if k in st}}

    @staticmethod
    def _stage_text(st: dict) -> str:
        """The card's line for one stage: the arm text (rows, duration, the largest move,
        the hold, the summary) or the jaw verb in words."""
        if st["kind"] == "arm":
            rows = st["rows"]
            dmax = max((abs(float(a) - float(b)) for r in rows[1:]
                        for a, b in zip(r[1:], rows[0][1:])), default=0.0)
            return (f"upper body: {len(rows)} rows over {float(rows[-1][0]):.1f} s, "
                    f"largest joint move {math.degrees(dmax):.0f}°"
                    + (", hold the final pose" if st.get("hold") else "")
                    + (f" — {st['summary']}" if st.get("summary") else ""))
        if st["action"] == "close":
            return ((f"close at {st['hold_nm']:.2f} Nm" if "hold_nm" in st
                     else "close until the jaws stop")
                    + (f" (expect ~{st['expect_width_mm']:.0f} mm)"
                       if "expect_width_mm" in st else ""))
        if st["action"] == "open" and "width_mm" in st:
            return f"open to {st['width_mm']:.0f} mm"
        return "open fully"

    @staticmethod
    def _stage_tag(t_slot, k: int, name: str) -> str:
        """The drive-side tag of arm stage k of the chain on slot t_slot:
        'stage:<chain_id>:<k>:<name>' — the ONE place the word is built (the request's tag, the
        splice's and the chain-end release's `over`, every watcher comparison). chain_id is the
        slot's t as the record prints it (Python's shortest round-trip repr, the digits the
        deck's JSON shows), so a stage tag names its chain exactly as the facade names the card
        and two chains never share one. The stage-less card keeps
        tag 'upper_body' (today's pins) and is never built here."""
        return f"stage:{float(t_slot)!r}:{k}:{name}"

    def _propose_chain(self, params: dict) -> dict:
        """nav_upper_body(stages): 2..STAGE_MAX stages proposed as ONE card per stage
        on ONE slot t. Served in the coding-agent lane only (the arms without the tool never call
        it; a silent beacon refuses too). Consecutive ARM stages must join within the belt.
        The chain goes to the private store; the record is the arm card's with rows/hold/preview
        mirroring stage 1, then the stage fields the deck, the device and the runner read:
        stages (light, one per stage with state/t_resp/outcome), stage {k, n, ...},
        stage_pending, keep_s (the request), t_stage. The hold on the wire is the tool's hold
        for the LAST arm stage only: a parked reach pose must never be re-tucked on a later
        walk, and the keep, not the hold, carries a pose to the next card."""
        lane = self._lane()
        if lane != "coding_agent":
            return {"status": "error",
                    "message": ("stage chains are served in the coding-agent lane only "
                                f"(lane beacon: {lane or 'silent'})")}
        raw = params.get("stages")
        if not isinstance(raw, list) or not (2 <= len(raw) <= self.STAGE_MAX):
            return {"status": "error", "message": f"give 2 to {self.STAGE_MAX} stages"}
        chain_hold = bool(params.get("hold", False))
        summary = str(params.get("summary") or "")[:160]
        stages: list[dict] = []
        for k, st in enumerate(raw, start=1):
            out, why = self._check_stage(k, st, summary)
            if why:
                return {"status": "error", "message": why}
            stages.append(out)
        arms = [st for st in stages if st["kind"] == "arm"]
        for prev, nxt in zip(arms, arms[1:]):
            devs = [abs(float(b) - float(a))
                    for a, b in zip(prev["rows"][-1][1:], nxt["rows"][0][1:])]
            j = max(range(len(devs)), key=devs.__getitem__)
            if devs[j] > self.STAGE_JOIN_TOL_RAD:
                return {"status": "error",
                        "message": (f"stage {nxt['k']} ({nxt['name']}) must start where stage "
                                    f"{prev['k']} ({prev['name']}) ends: joint {j} is "
                                    f"{devs[j]:.2f} rad off (belt {self.STAGE_JOIN_TOL_RAD} rad)")}
        ends_on_arm = stages[-1]["kind"] == "arm"
        for st in arms:
            st["hold"] = bool(chain_hold and ends_on_arm and st is arms[-1])
        cur = self._pixel_proposal
        if cur.get("state") == "proposed":
            return {"result": "pending", "reason": "previous proposal still awaiting the "
                                                  "operator — re-attached to it"}
        t = time.time()
        n = len(stages)
        first = stages[0]
        label = f"{first['name'].upper()} 1/{n}"
        route = {"status": "upper_body",
                 "reason": f"{label} · {self._stage_text(first)}",
                 "waypoints": [], "length_m": 0.0}
        self._chain = {"t": t, "stages": stages, "hold": chain_hold, "summary": summary}
        self._pixel_proposal = {
            "status": "ok", "x": 0.0, "y": 0.0, "range_m": 0.0, "turn_deg": 0.0,
            "src": "upper_body", "route": route, "rows": first.get("rows") or [],
            "hold": bool(first.get("hold")), "t": t, "state": "proposed",
            **({"preview": first["preview"]} if first.get("preview") else {}),
            "stages": [{"k": st["k"], **self._stage_fields(st),
                        "state": "pending", "t_resp": None, "outcome": ""} for st in stages],
            "stage": {"k": 1, "n": n, **self._stage_fields(first)},
            "stage_pending": False, "keep_s": self.STAGE_KEEP_S, "t_stage": t}
        self._announce("prop", f"{label}: awaiting approval.", 10.0)
        return {"result": "proposed",
                "route": {"status": "upper_body", "reason": route["reason"]},
                "reason": "shadow mode — upper-body motion proposed to the operator's deck"}

    def nav_gripper(self, params: dict) -> dict:
        """One jaw motion as its own card: {side 'right', action open | close |
        release, width_mm?, hold_nm?, expect_width_mm?, summary?} -> proposed | pending | error.
        Served in the coding-agent lane only (the arms without the tool never call it). Refuses
        EARLY off the drive's snapshot — a card the person approves that the service then
        refuses teaches nothing: no gripper on the drive, silent telemetry, a latched FAULT,
        jaws not homed (open/close; a release opens from any state), a close over a hold. The
        card's line says what the jaws will do and where they are now; a close says how HOLDING
        is judged (the service's rule: the jaws stop above the empty-closed width + 4 mm). The
        record's `gripper` block is what nav_leg's GO runs as a one-stage chain (_card_stage);
        the outcome is the snapshot line (_grip_line). The record is never a chain: the store
        is emptied as a stage-less arm card empties it."""
        lane = self._lane()
        if lane != "coding_agent":
            return {"status": "error",
                    "message": ("gripper cards are served in the coding-agent lane only "
                                f"(lane beacon: {lane or 'silent'})")}
        side = params.get("side") or self.GRIPPER_SIDES[0]
        if side not in self.GRIPPER_SIDES:
            return {"status": "error", "message": "side must be right or left"}
        action = params.get("action")
        if action not in self.GRIPPER_ACTIONS:
            return {"status": "error", "message": "action must be open, close or release"}
        nums = {}
        for key in ("width_mm", "hold_nm", "expect_width_mm"):
            v = params.get(key)
            if v is None:
                continue
            if self._num(v) is None:
                return {"status": "error", "message": f"{key} must be a finite number"}
            nums[key] = float(v)
        cur = self._pixel_proposal
        if cur.get("state") == "proposed":
            return {"result": "pending", "reason": "previous proposal still awaiting the "
                                                  "operator — re-attached to it"}
        st = self.drive.state()
        if st.get("status") != "ok":
            return {"status": "error", "message": "drive unreachable"}
        g = (st.get("grippers") or {}).get(side) or {}
        if not g:
            return {"status": "error",
                    "message": (f"no {side} gripper on the drive (--grippers {side}); the "
                                "gripper units are not in groot-up yet — the person starts "
                                "the service")}
        state = str(g.get("state") or "UNKNOWN")
        if g.get("stale") or state == "UNKNOWN":
            return {"status": "error",
                    "message": (f"the {side} gripper service is not answering (no fresh "
                                "telemetry): the person starts it (just "
                                "groot-gripper-service motion)")}
        if state == "FAULT":
            fault = g.get("fault") or g.get("reason") or "latched until a person resets it"
            return {"status": "error",
                    "message": f"{side} gripper FAULT: {fault} — a person resets it, then homes"}
        if action != "release" and not g.get("homed"):
            return {"status": "error",
                    "message": (f"the {side} gripper is not homed — the person homes it each "
                                "session (just groot-gripper home)")}
        if action == "close" and state == "HOLDING":
            return {"status": "error", "message": "already holding — release first"}
        text = self._stage_text({"kind": "gripper", "action": action, **nums})
        head = (action.upper() + text[len(action):] if text.startswith(action)
                else f"{action.upper()} — {text}")
        w = self._num(g.get("width_mm"))
        now_line = (f"from {w:.0f} mm {state}" if w is not None
                    else f"from an unknown width {state}")
        summary = str(params.get("summary") or "")[:160]
        route = {"status": "gripper",
                 "reason": (f"GRIPPER {side} · {head} — {now_line}"
                            + ("; HOLDING if the jaws stop above the empty width + 4 mm"
                               if action == "close" else "")
                            + (f" · {summary}" if summary else "")),
                 "waypoints": [], "length_m": 0.0}
        self._chain = None
        self._pixel_proposal = {
            "status": "ok", "x": 0.0, "y": 0.0, "range_m": 0.0, "turn_deg": 0.0,
            "src": "gripper", "route": route,
            "gripper": {"side": side, "action": action,
                        **{key: nums.get(key)
                           for key in ("width_mm", "hold_nm", "expect_width_mm")}},
            "t": time.time(), "state": "proposed"}
        self._announce("prop", "Awaiting approval.", 10.0)
        return {"result": "proposed",
                "route": {"status": "gripper", "reason": route["reason"]},
                "reason": "shadow mode — gripper motion proposed to the operator's deck"}

    _CARD_WORDS = {"upper_body": ("an upper-body motion", "upper-body motion", "upper-body"),
                   "gripper": ("a gripper motion", "gripper motion", "gripper"),
                   "sidestep": ("a sidestep", "sidestep", "sidestep")}

    @staticmethod
    def _num(v) -> float | None:
        """A finite number off the wire (a bool is not one), else None."""
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        return float(v)

    def _go_names_this_card(self, card: dict, params: dict) -> str | None:
        """Why a stamp GO is not for `card`, else None: its stage_k / t_stage — the identity the
        deck saw (go() in g1_agent_deck.html sends the card's stage.k and t_stage) — against
        the card's. A LATER stage card (stage_pending) MUST be named, both fields matching: the
        watcher raises it on the same t, so a GO for the previous stage that was delayed past
        the flip passes the t/state check alone. A first card, a
        stage-less arm card, a gripper or a sidestep card takes a GO without them, but given,
        they must match. The device's tool never sends GO."""
        stage = card.get("stage") or {}
        go_k, go_ts = params.get("stage_k"), params.get("t_stage")
        unreadable = False
        if go_k is not None:
            gk = self._num(go_k)
            go_k = int(gk) if gk is not None and gk == int(gk) else None
            unreadable = go_k is None
        if go_ts is not None:
            go_ts = self._num(go_ts)
            unreadable = unreadable or go_ts is None
        k, n = stage.get("k"), stage.get("n")
        ts = self._num(card.get("t_stage"))
        ok = not unreadable
        if ok and card.get("stage_pending"):
            ok = go_k is not None and go_ts is not None
        if ok and go_k is not None:
            ok = k is not None and go_k == int(k)
        if ok and go_ts is not None:
            ok = ts is not None and math.isclose(go_ts, ts, rel_tol=0.0, abs_tol=1e-6)
        if ok:
            return None
        was = "?" if (unreadable or go_k is None) else go_k
        return (f"the card changed before GO: this GO was for stage {was} of {n or '?'}, the "
                f"card shows stage {k or '?'} — look at the card and GO again")

    def _card_stage(self, t_slot, k: int) -> tuple[dict, int, bool] | None:
        """The stage a GO or its watcher works on: (stage, n, chain). The private store's stage
        k when it holds this card's chain; else the one-stage chain of a stage-less arm card
        (tag 'upper_body', today's texts) or of a standalone jaw card (its `gripper` block);
        None when nothing matches t_slot — a newer proposal emptied the store, or the facade
        restarted mid-chain."""
        ch = self._chain
        if ch and ch.get("t") == t_slot and 1 <= k <= len(ch["stages"]):
            return ch["stages"][k - 1], len(ch["stages"]), True
        p = self._pixel_proposal
        if p.get("t") != t_slot or k != 1:
            return None
        if p.get("src") == "gripper":
            g = p.get("gripper") or {}
            st = {"k": 1, "kind": "gripper", "name": str(g.get("action") or "gripper"),
                  "side": str(g.get("side") or self.GRIPPER_SIDES[0]),
                  "action": str(g.get("action") or "")}
            for key in ("width_mm", "hold_nm", "expect_width_mm"):
                v = self._num(g.get(key))
                if v is not None:
                    st[key] = v
            return st, 1, False
        if p.get("src") == "upper_body" and "stage" not in p:
            return ({"k": 1, "kind": "arm", "name": "upper_body", "rows": p.get("rows") or [],
                     "hold": bool(p.get("hold"))}, 1, False)
        return None

    def _chain_side(self, t_slot) -> str:
        """The gripper side a chain works with (v1: the right), read off its stages."""
        ch = self._chain
        stages = ch["stages"] if ch and ch.get("t") == t_slot else []
        return next((s["side"] for s in stages if s.get("side")), self.GRIPPER_SIDES[0])

    def _grip_snap(self, side: str) -> dict:
        """The drive's snapshot of one gripper, {} when it serves none or is away."""
        st = self.drive.state()
        if st.get("status") != "ok":
            return {}
        return dict((st.get("grippers") or {}).get(side) or {})

    def _grip_line(self, g: dict) -> str:
        """A jaw stage's outcome from the service's snapshot: the state, the width and the
        service's own reason. The verdict (HOLDING/EMPTY) IS the telemetry — last_command only
        says whether the request was taken."""
        side = str(g.get("side") or "right")
        state = str(g.get("state") or "UNKNOWN")
        w = self._num(g.get("width_mm"))
        width = f"{w:.0f} mm" if w is not None else "no width"
        reason = str(g.get("reason") or "")
        tail = f" ({reason})" if reason else ""
        if state == "HOLDING":
            nm = self._num(g.get("hold_nm"))
            return (f"HOLDING {side} {width}" + (f" at {nm:.2f} Nm" if nm is not None else "")
                    + tail)
        if state == "EMPTY":
            return f"EMPTY {side} — {reason or 'nothing between the jaws'}"
        if state == "READY":
            return f"{side} READY at {width}{tail}"
        if state == "FROZEN":
            return f"FROZEN {side} — {reason or 'a stop froze the jaws'}"
        if state == "FAULT":
            fault = g.get("fault") or reason or "latched until a person resets it"
            return f"FAULT {side} — {fault}"
        return f"{state} {side} at {width}{tail}"

    def _grip_brief(self, g: dict) -> str:
        """'right HOLDING 36 mm': the jaw clause on a card's reason and at a chain's end."""
        w = self._num(g.get("width_mm"))
        return (f"{g.get('side') or 'right'} {g.get('state') or 'UNKNOWN'}"
                + (f" {w:.0f} mm" if w is not None else ""))

    def _run_stage(self, t_slot, k: int, seq0: int) -> dict:
        """Hand stage k of the card on slot t_slot to the drive (the slot already reads
        'approved') and start its watcher; the GO's reply is today's shape.

        An arm stage rides upper_body_traj with a KEEP for every stage but the last (the pose
        stays while the next card waits — one keep per arm stage) and its stage tag —
        _stage_tag's 'stage:<chain_id>:<k>:<name>', the chain named by its slot t — while the stage-less card keeps tag 'upper_body' (its watcher
        matches today's result). A stage under a keep — a later arm stage, a jaw stage after an
        arm stage — is refused here when that keep is already gone: the drive would play the
        arm from SONIC's relaxed idle, arm swinging out with what the jaws hold, or move the
        jaws on an arm SONIC is relaxing. open/close ride the drive's `gripper` verb, release its
        tokenless `gripper_release`. A refusal denies the slot as today's arm card is denied."""
        src = str(self._pixel_proposal.get("src") or "upper_body")
        word = self._CARD_WORDS.get(src, self._CARD_WORDS["upper_body"])[1]
        refused = {"status": "ok",
                   "leg": {"turn_deg": 0.0, "n_wp": 0, "length_m": 0.0, "arrived": False,
                           "reason": f"{word} refused"},
                   "execute": {"status": "error", "message": ""}}
        got = self._card_stage(t_slot, k)
        if got is None:
            msg = ("no chain for this card (a newer proposal emptied the store, or the "
                   "facade restarted mid-chain); the chain ended")
            self._stamp_stage(t_slot, k, "done_stopped", outcome=msg)
            refused["execute"]["message"] = msg
            return refused
        st, n, chain = got
        label = f"{st['name'].upper()} {k}/{n}"
        ch = self._chain
        kept = None
        if chain and ch and ch.get("t") == t_slot:
            kept = next((s for s in reversed(ch["stages"][:k - 1])
                         if s["kind"] == "arm"), None)
        kept_tag = (self._stage_tag(t_slot, kept["k"], kept["name"])
                    if kept is not None else None)
        if kept is not None:
            dst = self.drive.state() or {}
            if dst.get("status") != "ok":
                msg = (f"drive server unreachable at {label} ({dst.get('message', '?')}); "
                       "the chain ended")
                self._stamp_terminal("denied", denied_by="drive", deny_reason=msg[:160])
                refused["execute"]["message"] = msg
                return refused
            job = dst.get("job") or {}
            if not (job.get("type") == "upper_body" and job.get("phase") == "keeping"
                    and job.get("tag") == kept_tag):
                would = (f"{label} would play from relaxed arms" if st["kind"] == "arm"
                         else f"{label} would {'close' if st['action'] == 'close' else 'open'}"
                              " the jaws on relaxing arms")
                msg = (f"the {kept['name']} pose is no longer held (its keep ended) — "
                       f"{would}; the chain ended")
                self._stamp_terminal("denied", denied_by="keep_expired",
                                     deny_reason=msg[:160])
                refused["execute"]["message"] = msg
                return refused
        if st["kind"] == "arm":
            req = {"rows": st["rows"], "hold": bool(st.get("hold")),
                   "tag": self._stage_tag(t_slot, k, st["name"]) if chain else "upper_body",
                   "keep_s": self.STAGE_KEEP_S if k < n else 0.0,
                   **({"over": kept_tag} if kept_tag else {})}
            r = self._submit_motion(seq0, lambda: self.drive.call("upper_body_traj", req))
        elif st["action"] == "release":
            r = self._submit_motion(
                seq0, lambda: self.drive.call("gripper_release", {"side": st["side"]}))
        else:
            req = {"side": st["side"], "verb": st["action"],
                   **{key: st[key] for key in ("width_mm", "hold_nm", "expect_width_mm")
                      if key in st}}
            r = self._submit_motion(seq0, lambda: self.drive.call("gripper", req))
        t_cmd = time.time()
        if r.get("status") != "ok":
            msg = str(r.get("message") or f"{word} refused")
            halted = bool(r.get("halted"))
            self._stamp_terminal(
                "denied", denied_by="nav_halt" if halted else "drive",
                deny_reason=(f"HALT — {msg}" if halted
                             else f"drive refused at {label}: {msg}" if chain
                             else f"drive refused: {msg}")[:160])
            refused["execute"]["message"] = msg
            return refused
        threading.Thread(target=self._watch_stage, args=(t_slot, k, r, seq0, t_cmd),
                         daemon=True).start()
        return {"status": "ok",
                "leg": {"turn_deg": 0.0, "n_wp": 0, "length_m": 0.0, "arrived": False,
                        "reason": f"{word} started"},
                "execute": {"status": "ok",
                            "accepted": r.get("accepted", {key: r[key] for key in
                                                           ("queued", "epoch", "sent", "seq")
                                                           if key in r})}}

    def _stage_slot(self, t_slot, k: int) -> dict | None:
        """The record while it still is stage k of the card on t_slot awaiting its watcher
        (approved); None once the slot moved on (halt, dismiss, a newer proposal). CALL UNDER
        _go_lock."""
        p = self._pixel_proposal
        if p.get("t") != t_slot or p.get("state") != "approved":
            return None
        if "stage" in p and int((p.get("stage") or {}).get("k") or 0) != k:
            return None
        return p

    def _stamp_stage(self, t_slot, k: int, state: str, **fields) -> None:
        """Stamp the card terminal — only while it still is stage k awaiting its watcher: an
        old watcher never touches a slot that moved on."""
        with self._go_lock:
            p = self._stage_slot(t_slot, k)
            if p is not None:
                self._pixel_proposal = {**p, "state": state, "t_done": time.time(), **fields}

    @staticmethod
    def _stages_done(p: dict, k: int, outcome: str) -> list:
        """The record's stages with stage k marked done and its outcome on it."""
        return [{**s, "state": "done", "outcome": outcome} if s.get("k") == k else s
                for s in p.get("stages") or []]

    def _watch_arm(self, tag: str, dur: float) -> tuple[bool, dict]:
        """Follow the arm job tagged `tag`: (keeping, last_result). Arm at most 2 s until a job
        is active, then poll until the job is gone or KEEPS our tag — the keep window is the
        stage's end; the next card goes up while the arm stays. While keeping, last_result is
        an older job's (the drive clears it only for a fresh job), so a keeping stage reads
        nothing from it."""
        t0 = time.time()
        while time.time() - t0 < 2.0:
            st = self.drive.state()
            if st.get("status") == "ok" and st.get("job_active"):
                break
            time.sleep(0.1)
        keeping = False
        while time.time() - t0 < dur + 6.0:
            st = self.drive.state()
            if st.get("status") == "ok":
                job = st.get("job") or {}
                keeping = (job.get("type") == "upper_body" and job.get("phase") == "keeping"
                           and job.get("tag") == tag)
                if keeping or not st.get("job_active"):
                    break
            time.sleep(0.15)
        st = self.drive.state()
        lr = (st.get("last_result") or {}) if st.get("status") == "ok" else {}
        return keeping, lr

    def _jaws_postdate(self, g: dict, t_cmd) -> bool:
        """Whether the snapshot `g` was published at least JAW_POSTDATE_S after the command
        issued at `t_cmd` — its t_wall (the service's publish time) and t_cmd on the same wall
        clock, the Thor's — so it shows the service's state AFTER it took the command, not the
        pre-command frame the first poll reads. Without either stamp nothing postdates."""
        tw, tc = self._num(g.get("t_wall")), self._num(t_cmd)
        return tw is not None and tc is not None and tw >= tc + JAW_POSTDATE_S

    def _jaws_stopped(self, g: dict, action: str) -> str | None:
        """Why a SETTLED snapshot is a stop, not an outcome: the jaws ended in a state that is
        not one of the action's outcomes (GRIP_OUTCOMES: close → HOLDING | EMPTY; open, release
        → READY). Named for the states with a story — the jaws froze (a stop tier — the deck's
        stop, the drive's halt — landed after the service took the command: FROZEN mid-motion,
        or still HOLDING with frozen set when the stop came before a release ran), the gripper
        faulted, the gripper went limp (OFF: the drive's kill tier, reason 'kill', or a service
        restarted mid-motion publishing its fresh OFF) — and the complement for the rest (judged
        by name alone, a close whose snapshot flipped to OFF 'kill' after the accept would end
        as 'ARRIVED', and mid-chain the LIFT card would go up over limp jaws). None for the
        outcomes."""
        state = str(g.get("state") or "")
        reason = str(g.get("reason") or "")
        if state == "FROZEN":
            return f"the jaws froze ({reason or 'a stop froze the jaws'})"
        if state == "FAULT":
            fault = g.get("fault") or reason or "latched until a person resets it"
            return f"the gripper faulted ({fault})"
        if action == "release" and state == "HOLDING" and g.get("frozen"):
            return f"the jaws froze ({reason or 'a stop froze them holding'})"
        if state in self.GRIP_OUTCOMES.get(action, ()):
            return None
        if state == "OFF":
            return f"the gripper went limp ({reason or 'the motor is off'})"
        return f"the jaws ended {state or 'UNKNOWN'} ({reason or 'no reason from the service'})"

    def _watch_jaws(self, side: str, action: str, epoch, t_cmd, seq=None
                    ) -> tuple[dict | None, str | None, str | None]:
        """Poll the drive's snapshot of `side` until the service has judged OUR command and the
        jaws have settled: (snapshot, refusal, unsettled). open/close are judged through
        last_command, which carries the epoch the drive queued them under (status ok | refused
        | error); a release carries no epoch (the drive fires it, `seq` is its stamp) and is
        done once the jaws are open (READY), have settled somewhere else than where they
        started, or froze. (None, None, None) when nothing settled within GRIP_WAIT_S; (None,
        reason, None) when the service refused; (None, None, why) when a release was never
        acknowledged by the service within GRIP_WAIT_S.

        A RELEASE'S OUTCOME IS READ ONLY AFTER ITS ACK: the drive
        fires a release and replies at once, and link.fire retries in the background until the
        service acknowledges it (a busy second: an enable), so a READY frame fresh past the tap
        proved nothing about the release having reached the service — the watcher reported
        READY at the OLD width 0.2 s after the tap with the release undelivered, and a terminal
        jaw stage would have released the arm over it. The link's last_fire {action, seq,
        t_sent, t_ack} carries the service's reply time (t_ack, None until it replied); READY —
        any settled state that is not a stop — counts only off a frame stamped past
        t_ack + JAW_POSTDATE_S, or after a motion state seen on such a frame. A stop (FROZEN,
        FAULT, a hold frozen since the tap) is judged off frames after the tap as before.

        SETTLED IS READ ONLY OFF A FRAME THAT POSTDATES THE COMMAND (_jaws_postdate, or a
        motion state seen since the GO): the drive writes last_command when the service REPLIES
        (1-3 ms), the motion state rides the service's next telemetry publish (up to 20 ms
        later), and the first poll lands between the two — 'ok' beside the PRE-command frame. open/close date the frames
        against the LATER of last_command.t — the link's queue time on the Thor's wall clock,
        the clock the frames' t_wall (the service's publish time) is on — and the facade's clock
        at the first poll that showed the command judged, which the service's reply necessarily
        precedes; a release, which has no last_command, against `t_cmd`, when the drive answered
        (the facade's clock: the same machine). At most one extra 0.2 s poll."""
        t0 = time.time()
        state0 = frozen0 = None
        seen_motion = False
        t_seen = None
        t_ack = None
        seen_since_ack = False
        while time.time() - t0 < self.GRIP_WAIT_S:
            g = self._grip_snap(side)
            t_poll = time.time()
            if g:
                state = str(g.get("state") or "")
                if state0 is None:
                    state0, frozen0 = state, bool(g.get("frozen"))
                moving = state in self.GRIP_MOTION_STATES
                seen_motion = seen_motion or moving
                if action == "release":
                    froze = bool(g.get("frozen")) and not frozen0
                    after_tap = seen_motion or self._jaws_postdate(g, t_cmd)
                    if not moving and after_tap and (state in ("FROZEN", "FAULT") or froze):
                        return g, None, None
                    lf = g.get("last_fire") or {}
                    if (t_ack is None and lf.get("action") == "release"
                            and (seq is None or lf.get("seq") == seq)):
                        t_ack = self._num(lf.get("t_ack"))
                    if t_ack is not None:
                        seen_since_ack = seen_since_ack or (moving
                                                            and self._jaws_postdate(g, t_ack))
                        if (not moving and (seen_since_ack or self._jaws_postdate(g, t_ack))
                                and (state == "READY" or state != state0)):
                            return g, None, None
                elif epoch is None:
                    froze = bool(g.get("frozen")) and not frozen0
                    if (not moving and (seen_motion or self._jaws_postdate(g, t_cmd))
                            and (state in ("READY", "FROZEN", "FAULT") or state != state0
                                 or froze)):
                        return g, None, None
                else:
                    lc = g.get("last_command") or {}
                    if (lc.get("epoch") == epoch
                            and lc.get("status") in ("ok", "refused", "error")):
                        if lc.get("status") != "ok":
                            return None, str(lc.get("reason") or lc.get("status")), None
                        if t_seen is None:
                            t_seen = t_poll
                        t_lc = self._num(lc.get("t"))
                        t_ref = t_seen if t_lc is None else max(t_lc, t_seen)
                        if not moving and (seen_motion or self._jaws_postdate(g, t_ref)):
                            return g, None, None
            time.sleep(0.2)
        if action == "release" and t_ack is None:
            return None, None, (f"the release was not acknowledged within "
                                f"{self.GRIP_WAIT_S:.0f} s")
        return None, None, None

    def _watch_stage(self, t_slot, k: int, accepted: dict, seq0: int, t_cmd) -> None:
        """Follow stage k of the card on slot t_slot to its end, then raise the next card on
        the same t or stamp the chain's terminal state. The stage-less arm card keeps its
        texts verbatim. `seq0` is the halt epoch of the GO that
        ran this stage: the next card goes up only while it still holds (_raise_next).

        An ARM stage is done when the drive's job is gone (played only if the result is 'done'
        with our tag) or KEEPS our tag. A JAW stage is done when the jaws have settled after
        our command (`t_cmd`: when the drive answered the GO, see _watch_jaws); a refusal by
        the service ends the chain, an EMPTY close does not (the next card carries the line —
        the person decides), and jaws that settled anywhere but in the action's outcomes —
        FROZEN or FAULT (a stop tier or a latched fault after the service took the command),
        OFF (the kill tier), any other state — are a STOP, done_stopped, never an outcome.
        The last stage of a chain that ends on the jaws (a present, then a release) ends the
        keep through upper_body_release: the arms relax, the jaws are untouched, no stop tier
        (a stop would freeze them) — and not on the stop path, where a stop already ended it."""
        got = self._card_stage(t_slot, k)
        if got is None:
            return
        st, n, chain = got
        label = f"{st['name'].upper()} {k}/{n}" if chain else "GRIPPER"
        if st["kind"] == "arm":
            rows = st["rows"]
            dur = float(rows[-1][0]) if rows else 0.0
            tag = self._stage_tag(t_slot, k, st["name"]) if chain else "upper_body"
            keeping, lr = self._watch_arm(tag, dur)
            done = keeping or (lr.get("status") == "done" and lr.get("tag") == tag)
            if not chain:
                if done:
                    fp = lr.get("final_pose") or []
                    self._stamp_stage(t_slot, k, "done_arrived", outcome=(
                        f"upper-body motion played ({lr.get('elapsed_s', dur)} s"
                        + (", pose armed for later motions — the arms relax "
                           "between motions" if lr.get("held") else "")
                        + f"); drive final_pose {[round(float(v), 2) for v in fp]}"))
                else:
                    self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                        "upper-body motion did not finish "
                        f"({lr.get('status') or 'no result from the drive'}); "
                        "the pose is NOT held"))
                return
            if not done:
                g = self._grip_snap(self._chain_side(t_slot))
                self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                    f"{label} did not finish ({lr.get('status') or 'no result from the drive'})"
                    "; the chain ended" + (f"; gripper {self._grip_brief(g)}" if g else "")))
                return
            outcome = (f"played {dur:.1f} s"
                       + (" (pose armed for later motions)"
                          if not keeping and lr.get("held") else ""))
        else:
            epoch = accepted.get("epoch") if st["action"] != "release" else None
            seq = accepted.get("seq") if st["action"] == "release" else None
            g, refused, unacked = self._watch_jaws(st["side"], st["action"], epoch, t_cmd, seq)
            if refused is not None:
                self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                    f"{label}: the gripper service refused ({refused})"
                    + ("; the chain ended" if chain else "")))
                return
            if g is None:
                last = self._grip_snap(st["side"])
                age = self._num(last.get("age_s"))
                stale = (("; telemetry stale" + (f" for {age:.1f} s" if age is not None else "")
                          + " — the person restarts the service (just groot-gripper-service "
                          "motion)") if last.get("stale") else "")
                core = unacked or (f"the jaws did not settle within {self.GRIP_WAIT_S:.0f} s "
                                   f"({last.get('state') or 'no telemetry'})")
                self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                    f"{label}: {core}{stale}" + ("; the chain ended" if chain else "")))
                return
            stopped = self._jaws_stopped(g, st["action"])
            if stopped is not None:
                self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                    f"{label}: {stopped}" + ("; the chain ended" if chain else "")))
                return
            outcome = self._grip_line(g)
        if k < n:
            self._raise_next(t_slot, k, outcome, seq0)
            return
        if chain and st["kind"] == "gripper":
            with self._go_lock:
                if self._stage_slot(t_slot, k) is None:
                    return
            ch = self._chain
            kept = None
            if ch and ch.get("t") == t_slot:
                kept = next((s for s in reversed(ch["stages"][:k - 1])
                             if s["kind"] == "arm"), None)
            if kept is not None:
                over = self._stage_tag(t_slot, kept["k"], kept["name"])
                rel = self.drive.call("upper_body_release", {"over": over})
                if not rel.get("released"):
                    log.warning("chain end: the drive kept nothing under %r (%s) — no release",
                                over, rel.get("reason") or rel.get("message") or "?")
        with self._go_lock:
            p = self._stage_slot(t_slot, k)
            if p is None:
                return
            if not chain:
                self._pixel_proposal = {**p, "state": "done_arrived", "t_done": time.time(),
                                        "outcome": outcome}
                return
            stages = self._stages_done(p, k, outcome)
            self._pixel_proposal = {
                **p, "state": "done_arrived", "t_done": time.time(), "stages": stages,
                "outcome": f"chain {n}/{n} done — " + " · ".join(
                    f"{s['name']} {s.get('outcome') or 'done'}" for s in stages)}

    def _raise_next(self, t_slot, k: int, outcome: str, seq0: int) -> None:
        """Stage k of the chain on t_slot is done: put stage k+1 on the SAME card — same t (the
        agent's poll returns SUPERSEDED on a new t), its own t_stage/t_ping clocks,
        stage_pending so the device's NO-ANSWER clock skips it — then watch it. The card names
        the pose it waits under and counts the keep down from the drive's own keep_left_s. A
        keep already over when the card would go up (it expired, or a stop ended it, during
        stage k) denies at once instead: the next stage would start from relaxed arms. A halt
        that landed since the GO of stage k (`seq0`, its epoch) denies too, as the halt's own
        atom would have had the card been up. The preview: the next stage's own (an arm
        stage), the held arm's onto a close (the jaws the arm holds under the keep), none
        otherwise."""
        ch = self._chain
        if not ch or ch.get("t") != t_slot:
            return
        stages = ch["stages"]
        n = len(stages)
        nxt = stages[k]
        label = f"{nxt['name'].upper()} {k + 1}/{n}"
        kept = next((s for s in reversed(stages[:k]) if s["kind"] == "arm"), None)
        kept_tag = self._stage_tag(t_slot, kept["k"], kept["name"]) if kept else None
        st = self.drive.state()
        st = st if st.get("status") == "ok" else {}
        job = st.get("job") or {}
        g = (st.get("grippers") or {}).get(self._chain_side(t_slot)) or {}
        jaw = f" · gripper {self._grip_brief(g)}" if g else ""
        keep_left = keep_s = None
        if (kept_tag and job.get("type") == "upper_body" and job.get("phase") == "keeping"
                and job.get("tag") == kept_tag):
            keep_left = self._num(job.get("keep_left_s"))
            keep_s = self._num(job.get("keep_s"))
        now = time.time()
        gone = None
        if kept_tag and keep_left is None and st:
            lr = st.get("last_result") or {}
            ours = lr.get("tag") == kept_tag
            gone = (lr.get("keep_ended") or lr.get("status") or "gone") if ours else (
                lr.get("status") or "gone")
            kept_s = (self._num(lr.get("kept_s")) if ours else None) or 0.0
        t_keep_until = None
        if kept_tag and gone is None:
            t_keep_until = now + (keep_left if keep_left is not None else self.STAGE_KEEP_S)
        reason = f"{label} · {self._stage_text(nxt)}"
        if kept_tag and gone is None:
            reason += f" · arm held at the {kept['name']} pose: GO before it relaxes"
        reason += jaw
        pv = (nxt.get("preview") if nxt["kind"] == "arm"
              else kept.get("preview") if kept and nxt.get("action") == "close" else None)
        with self._go_lock:
            p = self._stage_slot(t_slot, k)
            if p is None:
                return
            base = {**{key: v for key, v in p.items() if key not in ("preview", "t_keep_until")},
                    "stages": self._stages_done(p, k, outcome),
                    "stage": {"k": k + 1, "n": n, **self._stage_fields(nxt)},
                    "stage_pending": False}
            if self._halt_seq != seq0:
                why = str((getattr(self, "_last_halt", None) or {}).get("why") or "halted")
                self._pixel_proposal = {**base, "state": "denied", "denied_by": "nav_halt",
                                        "deny_reason": f"HALT — {why}"[:160], "t_resp": now}
                log.warning("stage card denied (nav_halt): a halt landed before %s went up",
                            label)
                return
            if gone is not None:
                why = self._keep_gone_text(label, gone, kept_s, g)
                self._pixel_proposal = {**base, "state": "denied", "denied_by": "keep_expired",
                                        "deny_reason": why[:160], "t_resp": now}
                log.warning("stage card denied (keep_expired): %s", why)
                return
            self._pixel_proposal = {
                **base, "state": "proposed", "stage_pending": True,
                "rows": nxt.get("rows") or [], "hold": bool(nxt.get("hold")),
                **({"preview": pv} if pv else {}),
                "route": {**(p.get("route") or {}), "reason": reason},
                "t_stage": now, "t_ping": now,
                **({"t_keep_until": t_keep_until} if t_keep_until is not None else {})}
        self._announce("prop", f"{label}: awaiting approval.", 6.0)
        self._watch_waiting(t_slot, k + 1, kept_tag, t_keep_until,
                            keep_s if keep_s is not None else self.STAGE_KEEP_S)

    def _keep_gone_text(self, label: str, ended: str, kept_s: float, g: dict) -> str:
        jaw = f"; gripper {self._grip_brief(g)}" if g else ""
        if ended == "expired":
            return (f"keep window expired ({kept_s:.0f} s) — the arm goes home slowly; "
                    f"the chain ended at {label}{jaw}")
        return (f"the arm's keep ended ({ended}) — the arm goes home slowly; "
                f"the chain ended at {label}{jaw}")

    def _watch_waiting(self, t_slot, k1: int, kept_tag, t_keep_until, keep_s: float) -> None:
        """Watch the raised card until it resolves: a GO (nav_leg runs the stage under a new
        watcher), a DENY or HALT, the slot moving on — or the keep's end, which DENIES the
        card with the reason and NO drive stop (the arm has relaxed already; a stop would
        freeze the jaws). The drive's word comes first (its job gone: keep_ended 'expired', or
        a stop's result); the facade's own clock past t_keep_until is the backstop. A card
        under no keep (a chain that begins with the jaws) is bounded like a leg card."""
        t0 = time.time()
        while True:
            time.sleep(0.2)
            p = self._pixel_proposal
            stage = p.get("stage") or {}
            if p.get("t") != t_slot or p.get("state") != "proposed" or stage.get("k") != k1:
                return
            label = f"{str(stage.get('name') or '').upper()} {k1}/{stage.get('n')}"
            now = time.time()
            if kept_tag is None:
                if now - t0 > self.LEG_GO_WAIT_S:
                    self._deny_stage(t_slot, k1, "stage_timeout",
                                     f"no GO within {self.LEG_GO_WAIT_S:.0f} s — the chain "
                                     f"ended at {label}")
                    return
                continue
            st = self.drive.state()
            ended, kept_s = None, keep_s
            if st.get("status") == "ok":
                job = st.get("job") or {}
                if not (job.get("type") == "upper_body" and job.get("tag") == kept_tag):
                    lr = st.get("last_result") or {}
                    ours = lr.get("tag") == kept_tag
                    ended = (lr.get("keep_ended") or lr.get("status") or "gone") if ours else (
                        lr.get("status") or "gone")
                    kept_s = (self._num(lr.get("kept_s")) if ours else None) or keep_s
            if (ended is None and t_keep_until is not None
                    and now > t_keep_until + self.KEEP_EXPIRY_GRACE_S):
                ended = "expired"
            if ended is not None:
                g = (st.get("grippers") or {}).get(self._chain_side(t_slot)) or {}
                self._deny_stage(t_slot, k1, "keep_expired",
                                 self._keep_gone_text(label, ended, kept_s, g))
                return

    def _deny_stage(self, t_slot, k1: int, denied_by: str, why: str) -> None:
        """The facade's own deny of a waiting stage card — one atom against the deck's GO."""
        with self._go_lock:
            p = self._pixel_proposal
            if (p.get("t") != t_slot or p.get("state") != "proposed"
                    or (p.get("stage") or {}).get("k") != k1):
                return
            self._pixel_proposal = {**p, "state": "denied", "denied_by": denied_by,
                                    "deny_reason": why[:160], "t_resp": time.time()}
        log.warning("stage card denied (%s): %s", denied_by, why)

    def _run_sidestep(self, t_slot, seq0: int, dy: float) -> dict:
        """The sidestep card's GO: the drive's move_delta with dx 0, the signed
        dy and dtheta_deg 0.0 PRESENT — present is what makes the drive enforce the yaw (a
        rotate-back within YAW_TOL_DEG after the step; absent, a translation is 'just go
        there'), and below FACE_TRAVEL_MIN_M the walk faces the start yaw throughout: a
        strafe. The slot already reads 'approved'; a refusal stamps it as the turn's is
        stamped (denied by the halt, else done_stopped with the drive's word), plus the
        deny_reason every halted card carries. The reply is the turn's shape."""
        r = self._submit_motion(
            seq0, lambda: self.drive.call("move_delta",
                                          {"dx": 0.0, "dy": dy, "dtheta_deg": 0.0}))
        leg = {"turn_deg": 0.0, "n_wp": 0, "length_m": round(abs(dy), 2), "arrived": False}
        if r.get("status") != "ok":
            msg = str(r.get("message") or "sidestep refused")
            halted = bool(r.get("halted"))
            self._stamp_terminal("denied" if halted else "done_stopped",
                                 denied_by="nav_halt" if halted else None,
                                 **({"deny_reason": f"HALT — {msg}"} if halted else {}),
                                 outcome=msg)
            return {"status": "ok", "leg": {**leg, "reason": "sidestep refused"},
                    "execute": {"status": "error", "message": msg}}
        threading.Thread(target=self._watch_sidestep, args=(t_slot, dy), daemon=True).start()
        return {"status": "ok", "leg": {**leg, "reason": "sidestep started"},
                "execute": {"status": "ok", "accepted": r.get("accepted")}}

    def _watch_sidestep(self, t_slot, dy: float) -> None:
        """Follow the sidestep's move_delta to its end and stamp the card: arm at most 2 s
        until the job is active, then at most SIDESTEP_WATCH_S until it is gone; the drive's
        last_result says how — 'arrived' (MoveDeltaJob's word, not 'done') with what it
        measured, else stall / timeout / stopped / halt. Stamps only the slot that still is
        this card, approved (_stamp_stage: the sidestep is a chain of one, no stage key)."""
        t0 = time.time()
        while time.time() - t0 < 2.0:
            st = self.drive.state()
            if st.get("status") == "ok" and st.get("job_active"):
                break
            time.sleep(0.1)
        while time.time() - t0 < self.SIDESTEP_WATCH_S:
            st = self.drive.state()
            if st.get("status") == "ok" and not st.get("job_active"):
                break
            time.sleep(0.15)
        st = self.drive.state()
        lr = (st.get("last_result") or {}) if st.get("status") == "ok" else {}
        word = "left" if dy > 0 else "right"
        err = self._num(lr.get("err_m"))
        tail = f"; {err:.2f} m from the target" if err is not None else ""
        if lr.get("status") == "arrived":
            trav = self._num(lr.get("traveled_m")) or 0.0
            yaw_err = abs(self._num(lr.get("err_yaw_deg")) or 0.0)
            self._stamp_stage(t_slot, 1, "done_arrived", outcome=(
                f"stepped {trav:.2f} m {word} (asked {abs(dy):.2f}); heading held within "
                f"{yaw_err:.1f}°{tail}"))
            return
        self._stamp_stage(t_slot, 1, "done_stopped", outcome=(
            f"sidestep did not finish ({lr.get('status') or 'no result from the drive'}){tail}"))

    def _submit_motion(self, seq0: int, fn) -> dict:
        """The ONE place a planned motion (a leg, a turn) is handed to the
        drive, twice over.

        Dispatching INSIDE _go_lock would put two drive round trips (up to
        ~16 s on a lost reply) inside the very lock _halt_everything takes
        before its drive stop, so a stop could wait on a leg's submission.
        So the epoch is checked under the lock, the lock is RELEASED for the
        I/O, and re-checked after — a halt that landed meanwhile gets a drive
        stop of its own (idempotent) and the motion is reported halted, so
        nothing walks on after a stop verb and no stop ever waits on I/O."""
        with self._go_lock:
            if self._halt_seq != seq0:
                log.warning("motion dropped: a halt landed while it was planned")
                return {"status": "error", "message": "halted before submit",
                        "halted": True}
        r = fn()
        with self._go_lock:
            raced = self._halt_seq != seq0
        if raced:
            self.drive.call("stop")
            log.warning("motion halted: a halt landed during its submission")
            return {"status": "error", "message": "halted during submit",
                    "halted": True, "submitted": r}
        return r

    def _submit_leg(self, waypoints, seq0: int) -> dict:
        """A planned walking leg through the gate (see _submit_motion), handed straight to the
        leg executor: vln_traj_execute is internal, and no socket dispatches it."""
        return self._submit_motion(
            seq0, lambda: self.vln_traj_execute({"waypoints": waypoints, "final": True}))

    def _stamp_terminal(self, state: str, **fields) -> None:
        """An approved slot whose leg never started must not read
        'approved' forever (deck: WALKING; the device's tool keeps waiting; a halt
        cannot deny it): stamp it terminal, under the lock, only if it still
        reads approved."""
        with self._go_lock:
            if self._pixel_proposal.get("state") == "approved":
                self._pixel_proposal = {**self._pixel_proposal, "state": state,
                                        "t_done": time.time(), **fields}

    def _halt_everything(self, why: str) -> dict:
        """One stop verb, one implementation, three callers — the nav_halt
        action, the ext-deadman, and (via nav_halt) the watchdog.

        Composite because the pieces individually were not a stop:
        nav_abandon retired the campaign and FSM but never sent a drive
        stop, so the in-flight leg FINISHED (≤4 m of motion after the
        'stop'); and nothing denied the pending proposal, so a stale GO
        could still approve motion after the halt. Tokenless by design:
        de-escalation is always open, to every caller, forever.
        """
        did = []
        prev = getattr(self, "_last_halt", None)
        if not (isinstance(prev, dict)
                and time.time() - float(prev.get("t", 0)) < 5.0
                and prev.get("why") != str(why)[:160]):
            self._last_halt = {"t": time.time(), "why": str(why)[:160]}
        dr0 = self.drive.call("stop")
        did.append("drive_stop" if (dr0 or {}).get("status") == "ok"
                   else "drive_stop_error")
        with self._go_lock:
            self._halt_seq += 1
            self._stop_campaign(why)
            if self._pixel_proposal.get("state") == "proposed":
                self._pixel_proposal = {**self._pixel_proposal,
                                        "state": "denied",
                                        "denied_by": "nav_halt",
                                        "deny_reason": f"HALT — {why}"[:160],
                                        "t_resp": time.time()}
                did.append("proposal_denied")
        did.append("campaign")
        fsm = getattr(self, "_fsm", None)
        if fsm is not None:
            try:
                fsm.abandon(why)
                did.append("fsm")
            except Exception:  # noqa: BLE001
                log.warning("halt: fsm abandon failed", exc_info=True)
        rk = getattr(self, "_route_keeper", None)
        if rk is not None:
            rk.clear()
            did.append("route")
        dr = self.drive.call("stop")
        did.append("drive_stop2" if (dr or {}).get("status") == "ok"
                   else "drive_stop2_error")
        log.warning("HALT EVERYTHING (%s): %s", why, ",".join(did))
        return {"status": "ok", "did": did, "why": why}

    def nav_campaign(self, params: dict) -> dict:
        """PROPOSE a walk to a MAP-frame goal: goto's (x, y) or walk's waypoints.

        The person's GO (nav_campaign_go) starts a facade-side loop that slices the
        breadcrumbed global corridor (or the agent's own line) into legs of at most
        CAMPAIGN_LEG_M_AGENT for the receding executor until arrival. Every leg after the
        first is its own card; HALT, a DENY or a newer command ends the walk."""
        agent_pts = None
        if params.get("waypoints") is not None:
            try:
                agent_pts = [(float(q[0]), float(q[1])) for q in params["waypoints"]]
            except (TypeError, ValueError, IndexError, KeyError):
                return {"result": "reselect",
                        "reason": "waypoints must be [[x, y], ...] in the map frame"}
            if not 2 <= len(agent_pts) <= self.WALK_MAX_POINTS:
                return {"result": "reselect",
                        "reason": f"give 2..{self.WALK_MAX_POINTS} waypoints "
                                  f"(got {len(agent_pts)})"}
            params = {**params, "x": agent_pts[-1][0], "y": agent_pts[-1][1]}
        try:
            wx, wy = float(params["x"]), float(params["y"])
        except (KeyError, TypeError, ValueError):
            return {"result": "reselect", "reason": "need numeric map x, y"}
        from asena.nav.slam_frame import flu_xy  # noqa: PLC0415
        awx, awy = wx, wy
        wx, wy = flu_xy(wx, wy)
        arrival_m = ARRIVE_RADIUS_M
        timeout_s = self.CAMPAIGN_MAX_S
        try:
            if params.get("arrival_m") is not None:
                arrival_m = min(ARRIVE_RADIUS_MAX_M,
                                max(ARRIVE_RADIUS_M,
                                    float(params["arrival_m"])))
            if params.get("timeout_s") is not None:
                timeout_s = min(self.CAMPAIGN_MAX_S,
                                max(CAMPAIGN_MIN_S,
                                    float(params["timeout_s"])))
        except (TypeError, ValueError):
            return {"result": "reselect",
                    "reason": "arrival_m / timeout_s must be numeric"}
        pend = self._pixel_proposal
        if (pend.get("state") == "proposed"
                and time.time() - float(pend.get("t", 0)) < 900):
            self._pixel_proposal = {**pend, "t_ping": time.time()}
            return {"result": "pending",
                    "reason": "previous proposal still awaiting the operator "
                              "— re-attached to it"}
        px, py, _, pyaw = self._base_pose()
        remaining = math.hypot(wx - px, wy - py)
        if remaining < ARRIVE_RADIUS_M:
            return {"result": "arrived_already",
                    "reason": f"goal is {remaining:.2f} m away — you are "
                              "there. Confirm the target with your EYES "
                              "(pano or observe): a sighting coordinate is "
                              "ranged to ~±1 m."}
        corridor_m = None
        agent_corridor = None
        grid = self._slam_grid() if self._pose_src == "slam" else None
        if agent_pts is not None:
            from asena.nav.map.walls import SELF_CARVE_M  # noqa: PLC0415
            from asena.nav.planner.global_route import (  # noqa: PLC0415
                ROBOT_R_M,
                corridor_clearance,
                densify_polyline,
            )
            d0 = math.hypot(agent_pts[0][0] - px, agent_pts[0][1] - (-py))
            if d0 > self.WALK_START_M:
                return {"result": "reselect",
                        "reason": f"the first waypoint is {d0:.1f} m from where you stand "
                                  f"(map ({px:.2f}, {-py:.2f})) — start the line within "
                                  f"{self.WALK_START_M:.1f} m of yourself"}
            for k, (a, b) in enumerate(zip(agent_pts, agent_pts[1:])):
                d = math.hypot(b[0] - a[0], b[1] - a[1])
                if not self.WALK_MIN_STEP_M <= d <= self.WALK_MAX_STEP_M:
                    return {"result": "reselect",
                            "reason": f"waypoints {k} and {k + 1} are {d:.2f} m apart — keep "
                                      f"{self.WALK_MIN_STEP_M}..{self.WALK_MAX_STEP_M:.0f} m "
                                      "between points"}
            raw_line = [(px, -py)] + list(agent_pts)
            total = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                        for a, b in zip(raw_line, raw_line[1:]))
            if total > self.WALK_MAX_M:
                return {"result": "reselect",
                        "reason": f"the line is {total:.1f} m long — at most "
                                  f"{self.WALK_MAX_M:.0f} m per walk; stop, look, continue"}
            dense = densify_polyline(raw_line, 0.6)
            clr: list = []
            map_warn = ""
            if grid is not None:
                hits, seen, ght, gbase, gres, ghalf = grid
                clr = corridor_clearance(hits, seen, gres, ghalf, dense,
                                         height_dm=ght, base_dm=gbase)
                s_acc = 0.0
                for i, ((qx, qy), c) in enumerate(zip(dense, clr)):
                    if i:
                        s_acc += math.hypot(qx - dense[i - 1][0], qy - dense[i - 1][1])
                    if math.hypot(qx - px, qy - (-py)) <= SELF_CARVE_M + ROBOT_R_M:
                        continue
                    if c < ROBOT_R_M:
                        acc, seg = 0.0, 0
                        for k, (a, b) in enumerate(zip(raw_line, raw_line[1:])):
                            acc += math.hypot(b[0] - a[0], b[1] - a[1])
                            if acc + 1e-6 >= s_acc:
                                seg = k
                                break
                        map_warn = (f"stored map: an obstacle {c:.2f} m from your line at map "
                                    f"({qx:.2f}, {qy:.2f}), segment {seg} — the live scan "
                                    "disagrees or it is stale; execution checks live")
                        break
            live_note = ""
            fl = [(q[0], -q[1]) for q in dense]
            c_, s_ = math.cos(pyaw), math.sin(pyaw)
            body, run = [], 0.0
            for i, (fx, fy) in enumerate(fl[1:], 1):
                run += math.hypot(fx - fl[i - 1][0], fy - fl[i - 1][1])
                if run > self.WALK_LIVE_CHECK_M and len(body) >= 2:
                    break
                rx, ry = fx - px, fy - py
                body.append([round(c_ * rx + s_ * ry, 3), round(-s_ * rx + c_ * ry, 3)])
            if len(body) >= 2:
                _sent, plan = self._plan_chunk(body, ROBOT_R_M)
                dec = str(plan.get("decision") or "")
                n_ok = int(plan.get("safe_prefix_len") or 0)
                at_m = sum(math.hypot(body[i][0] - body[i - 1][0], body[i][1] - body[i - 1][1])
                           for i in range(1, max(1, n_ok)))
                if dec == "blocked" or (dec == "truncated" and at_m < self.WALK_LIVE_MIN_FREE_M):
                    cl = plan.get("clearance_m") or []
                    worst = min(cl) if cl else None
                    return {"result": "reselect",
                            "reason": f"your line is blocked in the LIVE lidar about {at_m:.1f} m "
                                      "along it" + (f" (clearance {worst:.2f} m, the robot needs "
                                                    f"{ROBOT_R_M:.2f})" if worst is not None else "")
                                      + " — look again and draw around it"}
                if dec == "truncated":
                    live_note = (f"live check: clear for the first {at_m:.1f} m, then a near "
                                 "return — the legs re-plan there")
                elif dec == "repaired":
                    live_note = "live check: the local planner will bend the first metres around a near return"
                elif dec in ("no_lidar", "unusable"):
                    live_note = f"live check unavailable ({dec}); every chunk is checked before it moves"
            corridor_m = round(total, 2)
            agent_corridor = {"waypoints": dense, "clearance_m": clr}
            self._publish_corridor(dense, corridor_m)
        if grid is not None and agent_pts is None:
            from asena.nav.planner.global_route import plan_route  # noqa: PLC0415
            hits, seen, ght, gbase, gres, ghalf = grid
            gr = plan_route(hits, seen, gres, ghalf, (px, -py), (wx, -wy),
                            height_dm=ght, base_dm=gbase,
                            walked_xy=(self.lidar.crumbs()
                                       if self.lidar is not None else None))
            if gr["status"] == "goal_blocked":
                if remaining < NEAR_ENOUGH_M:
                    return self._arrived_nearby(remaining, in_wall=True)
                return {"result": "reselect",
                        "reason": "the goal coordinate sits inside a wall "
                                  "with no standable floor within 1.5 m of "
                                  "it — ranging error does this to "
                                  "sightings. Approach VISUALLY: goto or walk "
                                  "to open floor toward it, look (pano or "
                                  "observe), then goto from closer"}
            if (gr["status"] == "ok" and gr.get("snapped_m")
                    and remaining <= gr["snapped_m"] + ARRIVE_RADIUS_M):
                return self._arrived_nearby(       
                    remaining, in_wall=bool(gr.get("goal_in_wall")))
            if gr["status"] == "ok":
                corridor_m = gr["length_m"]
                self._publish_corridor(gr["waypoints"], corridor_m)
            elif remaining > 7.0:
                return {"result": "reselect",
                        "reason": f"no global route ({gr['status']}) and the "
                                  f"goal is {remaining:.1f} m away — explore "
                                  "toward it first"}
        elif agent_pts is None and remaining > 7.0:
            return {"result": "reselect",
                    "reason": "no SLAM map for long-range routing and the "
                              f"goal is {remaining:.1f} m away"}
        _summary = str(params.get("summary") or "").strip()[:160]
        _corr = []
        if agent_pts is not None:
            _corr = [[round(float(q[0]), 2), round(float(q[1]), 2)] for q in raw_line]
        elif grid is not None and gr.get("status") == "ok":
            wps = gr.get("waypoints") or []
            step = max(1, len(wps) // 40)
            _corr = [[round(float(w[0]), 2), round(float(w[1]), 2)] for w in wps[::step]]
            last = [round(float(wps[-1][0]), 2), round(float(wps[-1][1]), 2)] if wps else None
            if last and _corr and _corr[-1] != last:
                _corr.append(last)
        self._pixel_proposal = {
            "status": "ok", "x": 0.0, "y": 0.0,
            "range_m": round(corridor_m or remaining, 2),
            "src": "campaign", "campaign": True,
            "goal_world": [round(awx, 2), round(awy, 2)],
            "arrival_m": round(arrival_m, 2),
            "timeout_s": round(timeout_s, 1),
            "remaining_m": round(remaining, 2), "corridor_m": corridor_m,
            "route": {"status": "campaign",
                      "reason": ((f"agent: {_summary} — " if _summary else "")
                                 + (f"WALK along the agent's own {len(agent_pts)} waypoints, "
                                    f"{corridor_m:.1f} m" if agent_pts is not None else
                                    f"CONTINUOUS walk of ~{corridor_m or remaining:.0f} m")
                                 + " — GO starts it, HALT stops it (arrive "
                                 f"<{arrival_m:.2f} m, budget "
                                 f"{timeout_s:.0f} s)"
                                 + (f" — every leg (up to {self.CAMPAIGN_LEG_M_AGENT:.0f} m) "
                                    "after the first is its own card")
                                 + (f" — {map_warn}" if agent_pts is not None and map_warn else "")
                                 + (f" — {live_note}" if agent_pts is not None and live_note
                                    else "")),
                      "waypoints": _corr,
                      **({"agent_line": len(agent_pts)} if agent_pts is not None else {})},
            **({"agent_corridor": agent_corridor} if agent_corridor is not None else {}),
            "t": time.time(), "state": "proposed"}
        self._announce("prop", "Awaiting approval.", 10.0)
        return {"result": "proposed", "campaign": True,
                "goal": {"x": round(awx, 2), "y": round(awy, 2),
                         "range_m": round(corridor_m or remaining, 2)},
                "goal_world": [round(awx, 2), round(awy, 2)],
                "remaining_m": round(remaining, 2), "corridor_m": corridor_m,
                "route": {"status": "campaign",
                          "reason": self._pixel_proposal["route"]["reason"]},
                "reason": "shadow mode — continuous walk proposed to the "
                          "operator's deck"}

    BESIDE_M = 1.7
    FACE_MIN_DEG = 15.0
    CAMPAIGN_BESIDE_M = 2.0
    LEG_GO_WAIT_S = 120.0
    DOOR_MAX_RUN_M = 1.5
    WALK_MAX_POINTS = 12
    WALK_MAX_M = 12.0
    WALK_MAX_STEP_M = 6.0
    WALK_MIN_STEP_M = 0.3
    WALK_START_M = 1.5
    WALK_LIVE_CHECK_M = 3.5
    WALK_LIVE_MIN_FREE_M = 1.5

    @staticmethod
    def _beside_text(wtxt: str, rem_m: float, facing: bool = True) -> str:
        """The teaching for a leg that ended beside the thing it was aimed at. Relayed to the model verbatim; it must turn 'not at the
        target' into 'this is as close as it gets, now use your eyes' —
        without banning a closer look when one would change the answer.
        `facing` is only claimed when the final turn ran (or was not needed)."""
        face = "and facing it" if facing else "(not facing it — the turn did not run)"
        return (f"{wtxt} — you are beside it {face}: as close as the "
                f"object allows (~{rem_m:.1f} m). If this is your target, use "
                "your eyes here (pano or observe) — count or inspect from where "
                "you stand. If you want to be closer to one specific thing, "
                "nudge toward THAT thing and expect to stop about a metre "
                "short again. If your target is something else, keep going.")

    def _goal_is_object(self, goal_w, rem_m: float) -> bool:
        """Does the SLAM map call the goal's cell an obstacle, with the robot
        within BESIDE_M of it? False without a SLAM grid (the generic 'leg
        done' text stays)."""
        if rem_m > max(self.BESIDE_M, self.CAMPAIGN_BESIDE_M) or self._pose_src != "slam":
            return False
        try:
            grid = self._slam_grid()
            if grid is None:
                return False
            from asena.nav.map.walls import obstacle  # noqa: PLC0415
            hits, seen, ght, gbase, gres, ghalf = grid
            gi = int((goal_w[0] + ghalf) / gres + 1e-6)
            gj = int((-goal_w[1] + ghalf) / gres + 1e-6)
            if not (0 <= gi < hits.shape[0] and 0 <= gj < hits.shape[1]):
                return False
            return bool(obstacle(hits, ght, gbase)[gi, gj])
        except Exception as e:  # noqa: BLE001
            log.debug("beside test skipped: %r", e)
            return False

    def _face_goal(self, goal_w, seq0) -> bool:
        """End a beside-the-object leg FACING the goal: the drive's
        yaw job, under the leg's halt epoch, waited out so the outcome that
        follows describes a robot that has stopped. Returns True when the
        robot faces the goal afterwards (turn done, or none was needed below
        FACE_MIN_DEG); False when the turn was refused, halted or timed out —
        the outcome text then does not claim 'facing'."""
        try:
            px, py, _, yaw = self._base_pose()
            bearing = math.atan2(goal_w[1] - py, goal_w[0] - px)
            err = math.degrees(math.atan2(math.sin(bearing - yaw),
                                          math.cos(bearing - yaw)))
            if abs(err) < self.FACE_MIN_DEG:
                return True
            self._wait_still()
            r = self._submit_motion(
                seq0, lambda: self.drive.call("turn_by", {"degrees": round(err, 1)}))
            if r.get("status") != "ok":
                return False
            t0 = time.time()
            while time.time() - t0 < 2.0:
                st = self.drive.state()
                if st.get("status") == "ok" and st.get("job_active"):
                    break
                time.sleep(0.1)
            while time.time() - t0 < 10.0:
                st = self.drive.state()
                if st.get("status") == "ok" and not st.get("job_active"):
                    lr = st.get("last_result") or {}
                    return str(lr.get("status", "done")) == "done"
                time.sleep(0.15)
            return False
        except Exception as e:  # noqa: BLE001
            log.debug("face-goal turn skipped: %r", e)
            return False

    @staticmethod
    def corridor_body(wps_raw, px: float, py: float, yaw: float) -> list:
        """Global-route waypoints (RAW map frame) -> the robot's BODY frame at
        the FLU pose (px, py, yaw): x forward, y left — the frame every
        decision frame's waypoints use. Pure."""
        c, sn = math.cos(yaw), math.sin(yaw)
        out = []
        for w in wps_raw:
            fx, fy = float(w[0]), -float(w[1])
            dx, dy = fx - px, fy - py
            out.append([round(c * dx + sn * dy, 3), round(-sn * dx + c * dy, 3)])
        return out

    def _publish_corridor(self, wps_raw, length_m) -> None:
        """Draw a pending campaign's global corridor on the SAFETY PLAN panel. Same channel as a leg's decision frame, so the deck merges
        it over the live terrain and strokes it green; no grid rides along
        (the live loop keeps publishing the field). Best-effort — a preview
        must never fail a proposal."""
        try:
            px, py, yaw = self._base_xy_yaw()
            body = self.corridor_body(wps_raw, px, py, yaw)
            if not body:
                return
            info = {"kind": "corridor", "decision": "corridor",
                    "reason": f"global corridor, {float(length_m or 0):.1f} m — "
                              "the first legs of a continuous walk",
                    "original": body, "length_m": round(float(length_m or 0), 2),
                    "n_wp": len(body)}
            self._publish_plan(info, body, render_pose=(px, py, yaw))
        except Exception as e:  # noqa: BLE001
            log.debug("corridor preview skipped: %r", e)

    _go_lock = threading.Lock()
    _halt_seq: int = 0
    _fsm_lock = threading.Lock()

    def nav_campaign_go(self, params: dict) -> dict:
        """Operator GO on a campaign proposal: approve it and start the walk."""
        with self._go_lock:
            prop = self._pixel_proposal
            if prop.get("leg_pending") and prop.get("state") == "proposed":
                self._pixel_proposal = {**prop, "state": "approved", "leg_pending": False,
                                        "approved_by": str(params.get("approved_by",
                                                                      "agent_socket")),
                                        "t_resp": time.time()}
                self._announce("go", f"Leg {prop.get('leg')} approved.", 3.0)
                return {"status": "ok", "campaign": "leg approved", "leg": prop.get("leg")}
            if not (prop.get("campaign") and prop.get("state") == "proposed"):
                return {"status": "error",
                        "message": "no campaign proposal awaiting approval"}
            gw = prop.get("goal_world") or [0.0, 0.0]
            from asena.nav.slam_frame import flu_xy  # noqa: PLC0415
            gx, gy = flu_xy(float(gw[0]), float(gw[1]))
            self._pixel_proposal = {**prop, "state": "approved",
                                    "approved_by": str(params.get(
                                        "approved_by", "agent_socket")),
                                    "t_resp": time.time()}
            self._announce("go", "Starting to move.", 4.0)
            self._stop_campaign("superseded by a new campaign")
            stop_evt = threading.Event()
            self._campaign_stop = stop_evt

            def _runner() -> None:
                st0 = self.drive.state()
                pl0 = (float(st0["path_length"])
                       if isinstance(st0, dict)
                       and st0.get("path_length") is not None else None)
                try:
                    end, why = self._campaign_loop(
                        gx, gy, self._loopback_call, stop_evt,
                        arrival_m=float(prop.get("arrival_m")
                                        or ARRIVE_RADIUS_M),
                        timeout_s=float(prop.get("timeout_s")
                                        or self.CAMPAIGN_MAX_S),
                        corridor=prop.get("agent_corridor"))
                except Exception as e:  # noqa: BLE001
                    end, why = "done_stopped", f"campaign crashed: {e}"
                walked = None
                st1 = self.drive.state()
                if pl0 is not None and isinstance(st1, dict)                     and st1.get("path_length") is not None:
                    walked = max(0.0, float(st1["path_length"]) - pl0)
                wtxt = f"walked {walked:.1f} m — " if walked is not None else ""
                if self._pixel_proposal.get("t") == prop.get("t"):
                    self._pixel_proposal = {
                        **self._pixel_proposal, "state": end,
                        "t_done": time.time(), "outcome": f"{wtxt}{why}"}
                else:
                    log.info("campaign runner ended (%s: %s) after its "
                             "proposal was superseded — not stamping the "
                             "newer slot", end, why)
                if self._campaign_stop is stop_evt:
                    self._campaign_stop = None

            threading.Thread(target=_runner, daemon=True).start()
            return {"status": "ok", "campaign": "started"}

    def _loopback_call(self, action: str, params: dict) -> dict:
        """One nav-port request from the campaign thread — serialized with
        the deck's commands like any other client, so no facade reentrancy.
        Attaches the facade's own token: the campaign was human-approved at
        GO, and its writes must survive the boundary that stops everyone
        else."""
        if not self.nav_port:
            return {"status": "error", "message": "no nav port"}
        tok = getattr(self, "_auth_token", None)
        if tok:
            params = {**params, "token": tok}
        sck = zmq.Context.instance().socket(zmq.REQ)
        sck.setsockopt(zmq.RCVTIMEO, 8000)
        sck.setsockopt(zmq.SNDTIMEO, 2000)
        sck.setsockopt(zmq.LINGER, 0)
        try:
            sck.connect(f"tcp://127.0.0.1:{self.nav_port}")
            sck.send_json({"action": action, "params": params})
            return sck.recv_json()
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "message": str(e)}
        finally:
            sck.close()

    def _await_leg_go(self, k: int, leg_w, remaining: float, stop_evt,
                      corridor=None) -> tuple[bool, str]:
        """Put leg `k` of the running campaign on the person's card and wait for GO or DENY. The campaign's own proposal record flips back to 'proposed'
        with the leg's target and length; nav_campaign_go approves it in place (leg_pending),
        the deck's DENY lands as usual. (ok, why): not ok ends the walk with the reason.

        The record's `t` is its IDENTITY — the agent's poll returns SUPERSEDED on a new `t` and
        the runner stamps the outcome only onto its own `t` — so the card gets its own clock
        (`t_leg`) and `t` stays."""
        px, py, _, _ = self._base_pose()
        d = math.hypot(leg_w[0] - px, leg_w[1] - py)
        with self._go_lock:
            prop = self._pixel_proposal
            corr = [[round(float(w[0]), 2), round(float(w[1]), 2)]
                    for w in (corridor or [])[::max(1, len(corridor or []) // 40)]]
            head = f"leg {k} of the walk: {d:.1f} m"
            self._pixel_proposal = {
                **prop, "state": "proposed", "leg_pending": True, "leg": int(k),
                "x": round(leg_w[0], 2), "y": round(-leg_w[1], 2), "range_m": round(d, 2),
                "leg_target": [round(leg_w[0], 2), round(-leg_w[1], 2)],
                "route": {**(prop.get("route") or {}),
                          "reason": (f"{head}, {remaining:.1f} m left to the goal — GO walks "
                                     "this leg only, DENY ends the walk"),
                          **({"waypoints": corr} if corr else {})},
                "t_leg": time.time(), "t_ping": time.time()}
        self._announce("prop", f"Leg {k}: awaiting approval.", 6.0)
        t0 = time.monotonic()
        while True:
            st = self._pixel_proposal
            if st.get("state") == "denied":
                return False, f"leg {k} denied ({st.get('deny_reason') or 'no reason given'})"
            if st.get("state") == "approved" and not st.get("leg_pending"):
                return True, ""
            if stop_evt.is_set():
                return False, "superseded — a newer command took the drive"
            if time.monotonic() - t0 > self.LEG_GO_WAIT_S:
                with self._go_lock:
                    if self._pixel_proposal.get("leg_pending"):
                        self._pixel_proposal = {**self._pixel_proposal, "leg_pending": False}
                return False, f"leg {k}: no GO within {self.LEG_GO_WAIT_S:.0f} s — the walk ended"
            time.sleep(0.2)

    def _corridor_ahead(self, corridor: dict, pos_raw, idx: int) -> tuple[dict, int]:
        """The agent's corridor from where the robot stands: the nearest not-yet-passed
        point and everything after it, the robot's own spot first — the shape plan_route returns,
        so leg selection reads it the same way. `idx` only grows: a line that bends back past the
        robot is not re-walked."""
        wps = corridor.get("waypoints") or []
        clr = corridor.get("clearance_m") or []
        if not wps:
            return {"status": "no_route", "waypoints": [], "length_m": 0.0}, idx
        k = min(range(idx, len(wps)),
                key=lambda i: math.hypot(wps[i][0] - pos_raw[0], wps[i][1] - pos_raw[1]))
        rest = [list(w) for w in wps[k + 1:]] or [list(wps[-1])]
        pts = [[round(float(pos_raw[0]), 3), round(float(pos_raw[1]), 3)]] + rest
        cl = ([clr[k]] + list(clr[k + 1:] or [clr[-1]])) if len(clr) == len(wps) else []
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        return {"status": "ok", "waypoints": pts, "clearance_m": cl,
                "length_m": round(length, 2)}, k

    def _campaign_loop(self, gx: float, gy: float, call, stop_evt,
                       arrival_m: float = ARRIVE_RADIUS_M,
                       timeout_s: float | None = None,
                       corridor: dict | None = None) -> tuple[str, str]:
        """(end_state, why). The walk itself: corridor -> leg -> tick -> next.

        All nav WRITES go through ``call``; poses/grids are read directly
        (same read paths every thread already uses). Ends on: arrival,
        nearby-unstandable goal, no-progress (two ~zero-metre legs — covers
        a disarmed drive too), emergency, abandonment, stop_evt, timeout."""
        from asena.nav.planner.global_route import plan_route  # noqa: PLC0415
        t0 = time.monotonic()
        _sx = _sy = None
        last_xy = None
        stalled = 0
        best_remaining = None
        losing = 0
        leg_no = 0
        corr_idx = 0
        seq0 = int(self._halt_seq)
        while not stop_evt.is_set():
            if self._ext_deadman_tripped():
                self._halt_everything("operator link lost — no deck/agent "
                                      f"traffic for {self.EXT_DEADMAN_S:.0f} s")
                return "done_stopped", "operator link lost (deadman)"
            if time.monotonic() - t0 > min(timeout_s or self.CAMPAIGN_MAX_S,
                                            self.CAMPAIGN_MAX_S):
                return "done_stopped", "campaign time limit reached"
            px, py, _, pyaw = self._base_pose()
            if _sx is None:
                _sx, _sy = px, py
            remaining = math.hypot(gx - px, gy - py)
            if remaining < max(ARRIVE_RADIUS_M,
                               min(arrival_m, ARRIVE_RADIUS_MAX_M)):
                return "done_arrived", ("at the goal coordinate. Confirm the "
                                        "target with your EYES (pano or "
                                        "observe); a sighting is ranged to "
                                        "~±1 m.")
            if (remaining <= self.CAMPAIGN_BESIDE_M
                    and self._goal_is_object((gx, gy), remaining)):
                facing = self._face_goal((gx, gy), seq0)
                return "done_arrived", self._beside_text("arrived", remaining, facing)
            if best_remaining is None or remaining < best_remaining - 0.3:
                best_remaining, losing = remaining, 0
            elif last_xy is not None and remaining > best_remaining + 1.0:
                losing += 1
                if losing >= 2:
                    return "done_stopped", (
                        f"walking AWAY from the goal: {remaining:.1f} m left, "
                        f"was {best_remaining:.1f} m two legs ago — the local "
                        "planner is boxed in here (glass, clutter) and every "
                        "leg starts by backing out. Halted; look around (pano "
                        "or observe), then goto again or walk a line you can "
                        "see out.")
            if last_xy is not None:
                if math.hypot(px - last_xy[0], py - last_xy[1]) < 0.15:
                    stalled += 1
                    if stalled >= 2:
                        moved = math.hypot(px - _sx, py - _sy)
                        if moved < 0.35:
                            return "done_stopped", (
                                f"no progress: {moved:.2f} m from where "
                                "the walk started, after two legs of "
                                "<0.15 m each — blocked, halted, or the "
                                "drive is disarmed")
                        return "done_stopped", (
                            f"stopped {remaining:.2f} m short of the goal "
                            f"at ({px:.2f}, {-py:.2f}) after two legs of "
                            f"<0.15 m each — but it DID move {moved:.2f} m "
                            "from the start, so this is not a dead drive: "
                            "the last stretch is likely too tight, or the "
                            "goal sits somewhere unstandable. Look before "
                            "re-issuing.")
                else:
                    stalled = 0
            last_xy = (px, py)
            leg_w = (gx, gy)
            grid = self._slam_grid() if self._pose_src == "slam" else None
            gr = None
            if corridor is not None:
                gr, corr_idx = self._corridor_ahead(corridor, (px, -py), corr_idx)
            elif grid is not None:
                hits, seen, ght, gbase, gres, ghalf = grid
                gr = plan_route(hits, seen, gres, ghalf,
                                (px, -py), (gx, -gy),
                                height_dm=ght, base_dm=gbase,
                                walked_xy=(self.lidar.crumbs()
                                           if self.lidar is not None
                                           else None))
            if gr is not None:
                if corridor is None and gr["status"] == "goal_blocked":
                    if remaining < NEAR_ENOUGH_M:
                        return ("done_arrived",
                                self._arrived_nearby(remaining,
                                                     in_wall=True)["reason"])
                    return "done_stopped", ("goal now sits inside a wall with "
                                            "no standable floor within 1.5 m")
                if (corridor is None and gr["status"] == "ok" and gr.get("snapped_m")
                        and remaining <= gr["snapped_m"] + ARRIVE_RADIUS_M):
                    return ("done_arrived",               
                            self._arrived_nearby(
                                remaining,
                                in_wall=bool(gr.get("goal_in_wall")))["reason"])
                if gr["status"] == "ok":
                    from asena.nav.planner.global_route import leg_target_clear  # noqa: PLC0415
                    lx, ly = leg_target_clear(gr["waypoints"],
                                              gr.get("clearance_m"),
                                              self.CAMPAIGN_LEG_M_AGENT,
                                              max_run_m=self.DOOR_MAX_RUN_M)
                    leg_w = (lx, -ly)
                elif remaining > 7.0:
                    return "done_stopped", "lost the global route"
            leg_no += 1
            if leg_no > 1:
                tw = time.monotonic()
                ok, why = self._await_leg_go(
                    leg_no, leg_w, remaining, stop_evt,
                    corridor=(gr.get("waypoints") if gr is not None and gr.get("status") == "ok"
                              else None))
                t0 += time.monotonic() - tw
                if not ok:
                    return "done_stopped", why
            r = call("nav_set_goal",
                     {"x": leg_w[0], "y": leg_w[1], "frame": "odom"})
            if r.get("status") != "ok":
                return "done_stopped", f"goal refused: {r.get('message')}"
            while not stop_evt.is_set():
                if time.monotonic() - t0 > min(
                        timeout_s or self.CAMPAIGN_MAX_S,
                        self.CAMPAIGN_MAX_S):
                    return "done_stopped", "campaign time limit reached"
                if self._ext_deadman_tripped():
                    self._halt_everything("operator link lost — no deck/agent "
                                          f"traffic for "
                                          f"{self.EXT_DEADMAN_S:.0f} s")
                    return "done_stopped", "operator link lost (deadman)"
                tr = call("nav_tick", {"execute": True})
                fsm = (tr or {}).get("fsm") or {}
                if fsm.get("state") == "emergency":
                    lg = self.last_guard or {}
                    return "done_stopped", (f"stopped mid-walk "
                                            f"({lg.get('reason', 'operator '
                                            'or HALT')})")
                if fsm.get("state") == "arrived":
                    if leg_w == (gx, gy):
                        return "done_arrived", ("at the goal coordinate. Confirm "
                                                "the target with your EYES "
                                                "(pano or observe); a sighting is "
                                                "ranged to ~±1 m.")
                    break
                if not fsm.get("goal"):
                    last = str(fsm.get("last") or "")
                    if not last:
                        hist = fsm.get("history") or []
                        last = str(hist[-1]) if hist else ""
                    if "no progress" in last:
                        return "done_stopped", "no progress — blocked"
                    if "abandon" in last and "arriv" not in last:
                        return "done_stopped", f"abandoned ({last[:80]})"
                    break
                time.sleep(0.3)
        why = getattr(stop_evt, "why", None)
        return "done_stopped", (f"stopped: {why}" if why else
                                "superseded — a newer command took the drive")

    SLAM_MAP_FRESH_S = 8.0

    _lidar_floor_lock = threading.RLock()
    _lidar_floor_revision = 0
    _lidar_floor_active = False
    FLOOR_KEEP_NEAR_M = 1.5
    FLOOR_CAPTURE_TIMEOUT_S = 6.0
    FLOOR_CAPTURE_SPAN_S = 1.5
    FLOOR_CAPTURE_SETTLE_S = 0.3
    FLOOR_STREAM_GAP_S = 3.0

    @staticmethod
    def _floor_source(meta: dict) -> tuple:
        return (meta.get("src"), meta.get("frame"), bool(meta.get("rpy")),
                meta.get("_stream_epoch"))

    def _floor_status_data(self) -> dict:
        import copy
        with self._lidar_floor_lock:
            data = self.__dict__.setdefault("_lidar_floor", {
                "state": "uncalibrated", "message": "Stand still, HALT to disarm, then align.",
                "values": None, "fit": {}, "run_id": None,
            })
            return copy.deepcopy(data)

    @staticmethod
    def _floor_stationary(st: dict) -> np.ndarray:
        """Fresh drive telemetry, disarmed, with no job and no measured motion.

        Zero yaw rate is valid; missing/NaN telemetry is not evidence of rest.
        The returned pose detects slow motion that stays under a speed gate.
        """
        if (not isinstance(st, dict) or st.get("status") != "ok"
                or st.get("armed") is not False or st.get("job_active") is not False):
            raise ValueError("Stand still and press HALT to disarm before aligning.")
        od = st.get("odom") or {}
        try:
            age = float(od["age_s"])
            velocity = np.asarray(od["velocity"], float)
            pose = np.r_[np.asarray(od["position"], float), np.asarray(od["rpy"], float)]
            yaw_rate = float(od["yaw_speed"])
            valid = (od.get("fresh") is True and 0 <= age <= 0.5
                     and velocity.shape == (3,) and pose.shape == (6,)
                     and np.isfinite(np.r_[velocity, pose, yaw_rate, age]).all())
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Fresh, finite body odometry is required for floor alignment.")
        if np.linalg.norm(velocity) > 0.035 or abs(yaw_rate) > 0.05:
            raise ValueError("Robot is moving; keep it stationary throughout alignment.")
        return pose

    def _floor_values_for_scan(self, meta: dict, age: float = 0.0) -> tuple[dict | None, int]:
        self._floor_status_data()
        invalid = False
        with self._lidar_floor_lock:
            data = self._lidar_floor
            revision = self._lidar_floor_revision
            if data["values"] is not None:
                t = float(meta.get("t", 0.0))
                prev = float(data.get("last_scan_t", t))
                source = self._floor_source(meta)
                if (source[-1] is not None and data["source"][-1] is not None
                        and source[-1] < data["source"][-1]):
                    raise ValueError("LiDAR snapshot belongs to a previous stream session")
                invalid = (not np.isfinite([t, age]).all()
                           or (source[-1] is None and t - prev > self.FLOOR_STREAM_GAP_S)
                           or age > self.FLOOR_STREAM_GAP_S or source != data.get("source"))
                if not invalid:
                    data["last_scan_t"] = max(prev, t)
            if not invalid:
                values = data["values"]
                return (dict(values) if values is not None else None), revision
        if invalid:
            self._invalidate_floor_alignment(revision)
        return self._floor_values_for_scan(meta, age)

    def _retire_floor_plans(self, stop_motion: bool = False) -> None:
        with self._go_lock:
            self._halt_seq += 1
            if self._pixel_proposal.get("state") == "proposed":
                self._pixel_proposal = {**self._pixel_proposal, "state": "denied",
                                        "denied_by": "floor_alignment",
                                        "deny_reason": "Floor calibration changed; propose again."}
        self._pose_frame_changed = True
        if stop_motion:
            try:
                st = self.drive.state() or {}
            except Exception as exc:  # noqa: BLE001
                st = {"status": "error", "message": str(exc)}
            unknown = st.get("status") != "ok"
            if unknown or st.get("job_active") or getattr(self, "_campaign_stop", None) is not None:
                try:
                    self._halt_everything("LiDAR floor calibration lost")
                except Exception as exc:  # noqa: BLE001
                    log.warning("floor calibration lost: the stop could not be sent: %s", exc)

    def _floor_keep_near_after_clear(self) -> bool:
        """Whether the clear a floor calibration change asks for may keep the near memory: not
        when a FULL clear is already pending (the anchor frame changed, or RESET MAP), which it
        would otherwise turn into a partial one."""
        if getattr(self, "_tmap_clear_pending", False):
            return bool(getattr(self, "_tmap_keep_near_pending", False))
        return True

    def _invalidate_floor_alignment(self, revision: int) -> None:
        lock = self._tmap_lock
        if lock is not None and not lock.acquire(timeout=self._tmap_lock_timeout):
            raise ValueError("Terrain map busy while invalidating stale floor calibration")
        try:
            with self._lidar_floor_lock:
                if revision != self._lidar_floor_revision:
                    return
                self._lidar_floor.update(values=None, state="uncalibrated", fit={},
                                         message="LiDAR stream changed or restarted; align again.")
                self._lidar_floor_revision += 1
                self._tmap_keep_near_pending = self._floor_keep_near_after_clear()
                self._tmap_clear_pending, self._tmap_t = True, 0.0
                self._last_plan, self._last_cloud = {}, None
                self._decision_t = 0.0
        finally:
            if lock is not None:
                lock.release()
        self._retire_floor_plans(stop_motion=True)

    def lidar_floor_status(self) -> dict:
        got = self.lidar.latest() if self.lidar is not None else None
        if got is not None:
            self._floor_values_for_scan(got[0], got[2])
        return {"status": "ok", "alignment": self._floor_status_data()}

    def lidar_floor_align(self) -> dict:
        import uuid
        try:
            self._floor_stationary(self.drive.state())
            if self.lidar is None:
                raise ValueError("No LiDAR feed configured.")
            if self._campaign_stop is not None:
                raise ValueError("HALT the active navigation campaign before aligning.")
        except (ValueError, TypeError) as exc:
            return {"status": "error", "message": str(exc),
                    "alignment": self._floor_status_data()}
        with self._lidar_floor_lock:
            self._floor_status_data()
            if self._lidar_floor_active:
                return {"status": "error", "message": "Floor alignment is already running."}
            self._lidar_floor_active = True
            self._lidar_floor.update(state="collecting",
                                     message="Collecting fresh stationary scans…",
                                     run_id=uuid.uuid4().hex[:12])
        threading.Thread(target=self._lidar_floor_worker, daemon=True,
                         name="lidar-floor-align").start()
        return {"status": "ok", "alignment": self._floor_status_data()}

    def _lidar_floor_worker(self) -> None:
        start = time.time()
        deadline = time.monotonic() + self.FLOOR_CAPTURE_TIMEOUT_S
        samples, source = [], None
        last_t = -math.inf
        try:
            from asena.nav.geometry.floor_alignment import fit_floor_alignment

            initial = self._floor_stationary(self.drive.state())

            def check_pose() -> np.ndarray:
                current = self._floor_stationary(self.drive.state())
                angles = (current[3:] - initial[3:] + math.pi) % (2 * math.pi) - math.pi
                if (np.linalg.norm(current[:3] - initial[:3]) > 0.04
                        or np.max(np.abs(angles)) > math.radians(1.5)):
                    raise ValueError("Robot posture changed during capture; stand still and retry.")
                return current

            last_meta = None

            while time.monotonic() < deadline:
                current = check_pose()
                got = self.lidar.latest() if self.lidar is not None else None
                if got is not None:
                    meta, pts, age = got
                    t = float(meta.get("t", 0.0))
                    window = float(meta.get("window_s", 0.1))
                    if (not np.isfinite([t, age, window]).all() or window < 0
                            or age > 0.5 or not -0.1 <= time.time() - t <= 0.5):
                        raise ValueError("LiDAR is stale or has invalid timestamps; "
                                         "retry with a live feed.")
                    this_source = self._floor_source(meta)
                    if source is not None and source != this_source:
                        raise ValueError("LiDAR source changed during capture; retry.")
                    if t < last_t:
                        raise ValueError("LiDAR timestamps restarted during capture; retry.")
                    if (t - last_t >= 0.12
                            and t - window >= start + self.FLOOR_CAPTURE_SETTLE_S):
                        if len(pts) < self.MIN_RAW_RETURNS:
                            raise ValueError("Too few LiDAR returns to calibrate safely.")
                        source, last_t = this_source, t
                        stride = max(1, math.ceil(len(pts) / 12000))
                        last_meta = dict(meta)
                        sample_meta = dict(meta)
                        if not sample_meta.get("rpy"):
                            sample_meta["rpy"] = [float(v) for v in current[3:6]]
                            sample_meta["rpy_source"] = "drive"
                        samples.append((sample_meta, pts[::stride].copy()))
                        if (len(samples) >= 8
                                and t - samples[0][0]["t"] >= self.FLOOR_CAPTURE_SPAN_S):
                            break
                time.sleep(0.05)
            else:
                raise ValueError("Not enough fresh distinct scans; check LiDAR and retry.")
            with self._lidar_floor_lock:
                self._lidar_floor.update(state="fitting",
                                         message="Fitting and validating the floor…")
            result = fit_floor_alignment(samples)
            if result.get("status") != "ok":
                raise ValueError(result.get("message", "No trustworthy floor found."))
            def validate_commit() -> dict:
                check_pose()
                got = self.lidar.latest()
                final_t = float(got[0].get("t", 0)) if got is not None else 0.0
                if (got is None or not np.isfinite([final_t, got[2]]).all()
                        or final_t < last_t or got[2] > 0.5
                        or not -0.1 <= time.time() - final_t <= 0.5):
                    raise ValueError("LiDAR stopped during fitting; calibration was not applied.")
                if self._floor_source(got[0]) != source:
                    raise ValueError("LiDAR source changed during fitting; retry.")
                return got[0]

            self._apply_floor_alignment(result, last_meta, validate=validate_commit)
        except Exception as exc:
            log.warning("floor alignment refused: %s", exc)
            with self._lidar_floor_lock:
                self._floor_status_data()
                self._lidar_floor.update(state="failed", message=str(exc))
        finally:
            with self._lidar_floor_lock:
                self._lidar_floor_active = False

    def _apply_floor_alignment(self, result: dict, meta: dict, *, validate=None) -> None:
        lock = self._tmap_lock
        if lock is not None and not lock.acquire(timeout=self._tmap_lock_timeout):
            raise ValueError("Terrain map is busy; calibration was not applied. Retry.")
        try:
            self._floor_stationary(self.drive.state())
            if validate is not None:
                meta = validate()
            with self._lidar_floor_lock:
                self._floor_status_data()
                self._lidar_floor.update(
                    state="aligned", message="Floor aligned for live navigation and LiDAR view.",
                    values=dict(result["values"]), fit=dict(result.get("fit", {})),
                    applied_t=time.time(), last_scan_t=float(meta["t"]),
                    source=self._floor_source(meta))
                self._lidar_floor_revision += 1
                self._tmap_keep_near_pending = self._floor_keep_near_after_clear()
                self._tmap_clear_pending, self._tmap_t = True, 0.0
                self._last_plan, self._last_cloud = {}, None
                self._decision_t = 0.0
        finally:
            if lock is not None:
                lock.release()
        self._retire_floor_plans()

    def _obstacle_cloud(self, meta: dict, pts):
        """One place the extrinsic is chosen, so check and execute agree."""
        from dataclasses import replace

        from asena.nav.map.lidar_obstacles import (
            LidarExtrinsic,
            ObstacleParams,
            obstacle_cloud,
        )
        values, revision = self._floor_values_for_scan(meta)
        values = values or {}
        extr = LidarExtrinsic(**{**values, "flip_y": meta.get("frame") != "flu"})
        cloud = obstacle_cloud(pts, extr, ObstacleParams(), meta.get("rpy"))
        return replace(cloud, calibration_revision=revision)

    def _floor_configure_terrain(self, tmap, meta: dict, yaw: float = 0.0) -> None:
        """Called under the map lock, after the cloud revision is checked."""
        from asena.nav.map.lidar_obstacles import _IMU_PITCH_SIGN, LidarExtrinsic, rot_rpy

        with self._lidar_floor_lock:
            values = self._lidar_floor["values"]
            if values is None:
                height, lo, hi = self.SENSOR_H, self.FOV_MIN_DEG, self.FOV_MAX_DEG
                tmap.stood_radius_m = None
                tmap.sensor_up_world = None
            else:
                height, lo, hi = values["tz"], -51.0, 6.0
                rpy = meta.get("rpy") or None
                level = (rot_rpy(float(rpy[0]), _IMU_PITCH_SIGN * float(rpy[1]))
                         if rpy is not None else np.eye(3))
                sensor_up = level @ LidarExtrinsic(**values).rotation()[:, 2]
                tmap.sensor_up_world = rot_rpy(0., 0., yaw) @ sensor_up
                tmap.stood_radius_m = min(1.5, max(0.0,
                    (self.SENSOR_H - tmap.min_obstacle)
                    / math.tan(math.radians(-self.FOV_MIN_DEG))))
            tmap.sensor_height, tmap.fov_min_deg, tmap.fov_max_deg = height, lo, hi
            tmap.decay_after_s = self.MEM_DECAY_S

    CLOUD_MAX_AGE_S = 0.5
    MIN_RAW_RETURNS = 1000
    CHECK_BLOCK_MIN = 2

    def vln_traj_check(self, params: dict) -> dict:
        """The route check: a feasibility verdict for body-frame waypoints against the live
        lidar sweep. COMMANDS NOTHING, EVER. Internal — no socket dispatches it; nav_tick's
        route keeper calls it on the committed remainder before it keeps walking a route.

        Fail-closed by construction: a stale, missing or sparse cloud returns
        ``usable=false`` with ``blocked=true``, because with the coverage test
        collapsed for a 360 deg sensor an empty obstacle set is indistinguishable
        from a clear lane.
        """
        from asena.nav.geometry.trajectory import Pose2D
        from asena.nav.map.lidar_obstacles import ObstacleParams
        from asena.nav.map.occupancy import build_occupancy
        from asena.nav.map.occupancy import check_path as grid_check
        from asena.nav.planner.feasibility import check_trajectory

        wps = params.get("waypoints") or []
        if not wps:
            return {"status": "error", "message": "no waypoints"}
        if self.lidar is None:
            return {"status": "error",
                    "message": "facade started without --lidar-pub"}

        def unusable(reason: str, extra: dict | None = None) -> dict:
            return {"status": "ok", "usable": False, "blocked": True,
                    "reason": reason, **(extra or {})}

        got = self.lidar.latest()
        if got is None:
            return unusable("no cloud received yet")
        meta, pts, age = got
        if age > self.CLOUD_MAX_AGE_S:
            return unusable(f"cloud stale ({age:.2f}s)", {"cloud_age_s": round(age, 3)})
        if len(pts) < self.MIN_RAW_RETURNS:
            return unusable(f"only {len(pts)} raw returns",
                            {"cloud_age_s": round(age, 3)})

        op = ObstacleParams()
        cloud = self._obstacle_cloud(meta, pts)

        poses = [Pose2D(float(w[0]), float(w[1]),
                        float(w[2]) if len(w) > 2 else 0.0) for w in wps]
        v = check_trajectory(
            poses, cloud.xy,
            covered_headings=[0.0], hfov_rad=2 * math.pi,
            agent_radius=float(params.get("agent_radius", AGENT_RADIUS_M)),
            max_range=op.max_range, block_min=self.CHECK_BLOCK_MIN)
        radius = float(params.get("agent_radius", AGENT_RADIUS_M))
        grid = build_occupancy(cloud.xy, res=0.05, half=op.max_range)
        gv = grid_check(grid, poses, agent_radius=radius)
        blocked = v.first_block_index is not None
        return {"status": "ok", "usable": True,
                "blocked": blocked,
                "grid_blocked": not gv.all_clear,
                "agree": blocked == (not gv.all_clear),
                "verdict": v.to_dict(), "grid": gv.to_dict(),
                "cloud": cloud.to_dict(),
                "cloud_age_s": round(age, 3), "frame": meta.get("frame", "?"),
                "levelled": bool(meta.get("rpy"))}

    @staticmethod
    def _cloud_to_anchor(pts, anchor: dict,
                         cur: tuple[float, float, float]):
        """Obstacle points from the CURRENT body frame into the ANCHOR frame.

        Takes and returns an ``asena.nav.geometry.frames.Framed``: the input must be
        BODY-framed (enforced, not assumed) and the output is re-tagged ANCHOR
        exactly where the arithmetic happens, so the claim sits beside its
        justification.

        The waypoints are expressed relative to the pose the camera frame was
        taken at; the cloud is a sweep taken now. Checking one against the other
        without this is a silent frame error the size of whatever the robot
        covered during inference — which on a walking G1 is comparable to
        agent_radius, so it can both pass a chunk that clips and block one that
        does not.

            p_anchor = R(yaw_cur - yaw_anchor) @ p_cur
                       + R(-yaw_anchor) @ (t_cur - t_anchor)
        """
        from asena.nav.geometry import frames

        xy = pts.require(frames.BODY)
        xa, ya, yawa = float(anchor["x"]), float(anchor["y"]), float(anchor["yaw"])
        xc, yc, yawc = cur
        d = math.atan2(math.sin(yawc - yawa), math.cos(yawc - yawa))
        cd, sd = math.cos(d), math.sin(d)
        ca, sa = math.cos(-yawa), math.sin(-yawa)
        dx, dy = xc - xa, yc - ya
        ox, oy = ca * dx - sa * dy, sa * dx + ca * dy
        if len(xy) == 0:
            return pts.retag(frames.ANCHOR)
        out = np.empty_like(xy)
        out[:, 0] = cd * xy[:, 0] - sd * xy[:, 1] + ox
        out[:, 1] = sd * xy[:, 0] + cd * xy[:, 1] + oy
        return frames.Framed(out, frames.ANCHOR)

    def _plan_chunk(self, wps: list, agent_radius: float,
                    anchor: dict | None = None,
                    anchor_dated: bool = False) -> tuple[list, dict]:
        """check -> repair -> truncate, all in the WAYPOINTS' frame.

        The order is the safety argument, but it rests on a precondition that
        used to be unstated: the grid and the waypoints must be in the SAME
        frame. Re-verifying a repair against the same grid catches a failed
        optimiser; it cannot catch a displaced grid, because the repair and its
        verification are then wrong in identical ways and agree with each other.

        So the cloud is transformed into the anchor frame first, and REPAIR IS
        GATED on that having been possible. The two degrade differently under a
        frame error and it is not a close call: truncation only ever REMOVES
        motion, and every waypoint it keeps is one the model chose from the real
        image; repair MOVES waypoints laterally into space no correct check ever
        looked at, once per chunk, biased in whatever direction the robot is
        travelling. repair.py's own rationale says a spurious correction hands
        the model an observation sequence it never produced and compounds across
        chunks — that is exactly what a frame error would drive.
        """
        from asena.nav.map.occupancy import build_occupancy, check_path
        from asena.nav.planner.bspline import smooth_path
        from asena.nav.planner.repair import repair_trajectory

        info: dict = {"original": [[round(float(v), 3) for v in w] for w in wps]}
        got = self.lidar.latest() if self.lidar else None
        if got is None:
            info["decision"] = "no_lidar"
            return wps, info
        meta, pts, age = got
        if age > self.CLOUD_MAX_AGE_S or len(pts) < self.MIN_RAW_RETURNS:
            info["decision"] = "unusable"
            info["reason"] = (f"cloud {age:.2f}s old" if age > self.CLOUD_MAX_AGE_S
                              else f"only {len(pts)} returns")
            return [], info

        cloud = self._obstacle_cloud(meta, pts)
        self._last_cloud = cloud

        from asena.nav.geometry import frames

        pts_f = cloud.framed()
        wp_frame = frames.BODY
        registered = True
        if anchor is not None:
            cur = self._base_xy_yaw()
            pts_f = self._cloud_to_anchor(pts_f, anchor, cur)
            wp_frame = frames.ANCHOR
            dx, dy = cur[0] - float(anchor["x"]), cur[1] - float(anchor["y"])
            info["anchor_delta_m"] = round(math.hypot(dx, dy), 3)
            info["anchor_delta_deg"] = round(math.degrees(abs(math.atan2(
                math.sin(cur[2] - float(anchor["yaw"])),
                math.cos(cur[2] - float(anchor["yaw"]))))), 1)
            registered = bool(anchor_dated)
        info["registered"] = registered
        info["frame"] = wp_frame

        grid = None
        if self._tmap is not None and self._tmap_lock is not None:
            render = ((float(anchor["x"]), float(anchor["y"]), float(anchor["yaw"]))
                      if anchor is not None else self._base_xy_yaw())
            if self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                try:
                    fresh = (time.time() - self._tmap_t) <= self.MAP_MAX_AGE_S
                    if fresh:
                        grid = self._tmap.to_occupancy(render, half=3.5, res=0.05)
                    else:
                        info["map_age_s"] = round(time.time() - self._tmap_t, 2)
                finally:
                    self._tmap_lock.release()
            else:
                log.warning("_plan_check: tmap_lock timeout — falling back to sweep")
        if grid is None:
            grid = build_occupancy(pts_f.require(wp_frame), res=0.05, half=3.5)
            info["grid_source"] = "sweep"
        else:
            info["grid_source"] = "memory"
        info["grid"] = grid
        poses = np.asarray([[float(w[0]), float(w[1]),
                             float(w[2]) if len(w) > 2 else 0.0] for w in wps])

        here = float(grid.clearance(np.array([[0.0, 0.0]]))[0])
        v = check_path(grid, poses[:, :2], agent_radius=agent_radius,
                       here_clearance_m=here)
        info["here_clearance_m"] = round(here, 3)
        info["clearance_m"] = [round(c, 3) for c in v.clearance_m]
        if v.all_clear:
            info["decision"] = "clear"
            return wps, info

        if not registered:
            info["repair"] = {"skipped": "frames not registered"}
            rep = None
        else:
            rep = repair_trajectory(poses, grid, agent_radius=agent_radius)
            info["repair"] = rep.to_dict()
        if rep is not None and rep.ok:
            info["decision"] = "repaired"
            out = [[float(a), float(b), float(t)] for a, b, t in rep.poses]

            try:
                sm = smooth_path(grid, [(p[0], p[1]) for p in out],
                                 agent_radius=agent_radius)
                if sm.applied:
                    cand = np.array(sm.waypoints, float)
                    if check_path(grid, cand, agent_radius=agent_radius).all_clear:
                        yaw = out[-1][2]
                        out = [[float(x), float(y), 0.0] for x, y in cand]
                        out[-1][2] = yaw
                        info["smoothed"] = sm.reason
                    else:
                        info["smoothed"] = "re-check failed after smoothing"
                else:
                    info["smoothed"] = f"not applied: {sm.reason}"
            except Exception as exc:              # noqa: BLE001
                info["smoothed"] = f"error: {exc}"

            info["repaired"] = [[round(float(a), 3), round(float(b), 3),
                                 round(float(t), 4)] for a, b, t in out]
            return out, info

        n = int(v.safe_prefix_len)
        info["decision"] = "truncated" if n else "blocked"
        info["safe_prefix_len"] = n
        return [[float(w[0]), float(w[1])] for w in wps[:n]], info

    LIVE_PLAN_HZ = 10.0
    SENSOR_H = 1.2412
    FOV_MIN_DEG = -52.4
    FOV_MAX_DEG = 12.9
    MEM_DECAY_S = 0.8

    MAP_MAX_AGE_S = 1.0
    DECISION_HOLD_S = 4.0
    GUARD_HZ = 20.0
    REROUTE_MAX_PER_CHUNK = 2
    REROUTE_MIN_GAP_S = 2.0
    STOP_ATTEMPTS = 3
    GUARD_ENABLED = True
    REROUTE_MAX_DEV_M = 1.0
    REROUTE_ENDPOINT_TOL_M = 0.25

    GUARD_PREVIEW_MAX_AGE_S = 90.0

    def _start_live_plan(self, hz: float) -> None:
        """Stream the occupancy field continuously, decision or not.

        WHY THIS IS NOT JUST "THE PLAN PANEL, FASTER". The panel is titled
        SAFETY PLAN, and a grid drawn there is easily read as "checked, and
        fine". Between chunks nothing has been checked at all — so every frame
        published here carries kind="live" and NO trajectory, and the viewer is
        expected to say so. Showing live geometry is useful; letting it look
        like a verdict is not.

        Computed HERE rather than in the viewer on purpose: _publish_plan's
        docstring already argues it, and the argument holds harder for a live
        feed — a viewer-side grid built from a different cloud snapshot agrees
        with the checker most of the time and diverges exactly when something
        moved.
        """
        if hz <= 0 or self.lidar is None or self._plan_pub is None:
            return
        import threading

        from asena.nav.map.lidar_obstacles import ObstacleParams
        from asena.nav.map.occupancy import build_occupancy
        from asena.nav.map.terrain_map import LocalTerrainMap
        from asena.nav.planner import inflight

        period = 1.0 / hz

        import threading as _th
        self._tmap_lock = _th.Lock()
        self._tmap_lock_timeout = 2.0

        def loop() -> None:
            op = ObstacleParams()
            tmap = LocalTerrainMap(
                half_extent_m=op.max_range, res_m=0.05,
                step_height_m=0.06, max_obstacle_m=op.band_hi,
                min_obstacle_m=op.band_lo,
                min_hits=1, decay_after_s=self.MEM_DECAY_S,
                sensor_range_m=op.max_range, self_radius_m=0.0,
                assume_ground_z=0.0,
                sensor_height_m=self.SENSOR_H,
                fov_min_deg=self.FOV_MIN_DEG, fov_max_deg=self.FOV_MAX_DEG)
            self._tmap = tmap
            next_t = time.monotonic()
            while True:
                now = time.monotonic()
                next_t = now + period if next_t < now - period else next_t + period
                time.sleep(max(0.0, next_t - now))
                if now - getattr(self, "_live_skip_t", 0.0) > 30.0 \
                        and getattr(self, "_live_skip", None):
                    self._live_skip_t = now
                    log.warning("live plan starved 30s+: %s", self._live_skip)
                try:
                    got = self.lidar.latest()
                    if got is None:
                        self._live_skip = "no lidar frames received yet"
                        continue
                    meta, pts, age = got
                    if age > self.CLOUD_MAX_AGE_S:
                        self._live_skip = f"cloud stale ({age:.1f}s)"
                        continue
                    if len(pts) < self.MIN_RAW_RETURNS:
                        self._live_skip = f"too few returns ({len(pts)})"
                        continue
                    cloud = self._obstacle_cloud(meta, pts)
                    now = time.time()

                    px, py, pyaw, dated = self._pose_at_age(age)
                    if dated:
                        if not self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                            log.warning("live loop: tmap_lock timeout on update — skipping tick")
                            continue
                        try:
                            if (getattr(cloud, "calibration_revision", 0)
                                    != self._lidar_floor_revision):
                                continue
                            if self._tmap_clear_pending:
                                keep = ((px, py), self.FLOOR_KEEP_NEAR_M) if getattr(
                                    self, "_tmap_keep_near_pending", False) else None
                                tmap.clear(keep_near=keep)
                                self._tmap_clear_pending = False
                                self._tmap_keep_near_pending = False
                                log.warning("terrain map cleared: pose or floor "
                                            "calibration changed%s",
                                            " (near memory kept)" if keep else "")
                            self._floor_configure_terrain(tmap, meta, pyaw)
                            tmap.update(
                                np.column_stack([cloud.xy, cloud.z]).astype(np.float64),
                                (px, py, pyaw), t=now)
                            bxy, bh, bage = tmap.blocked_points((px, py, pyaw), t=now)
                            self._tmap_t = now
                        finally:
                            self._tmap_lock.release()
                        grid = build_occupancy(bxy, res=0.05, half=op.max_range)
                        planes = (np.ascontiguousarray(grid.state).tobytes()
                                  + _plane_u8(bxy, bh, grid.n, grid.half, grid.res, 100.0)
                                  + _plane_u8(bxy, bage, grid.n, grid.half, grid.res, 10.0))
                        extra = {"memory": True, "n_remembered": int((bage > 0.5).sum()),
                                 "mem_decay_s": self.MEM_DECAY_S, "planes": 3}
                    else:
                        grid = build_occupancy(cloud.xy, res=0.05, half=op.max_range)
                        planes = (np.ascontiguousarray(grid.state).tobytes()
                                  + _height_raster(cloud, grid.n, grid.half, grid.res))
                        extra = {"memory": False, "n_remembered": 0, "planes": 2}

                    guard_info = None
                    reroute = None
                    gg = None
                    try:
                        last = self._last_plan or {}
                        wps = [(float(w[0]), float(w[1]))
                               for w in (last.get("enforced") or last.get("original") or [])]
                        chunk_age = now - float(last.get("t") or 0.0)
                        if wps and dated and chunk_age <= self.GUARD_PREVIEW_MAX_AGE_S:
                            rp = last.get("render_pose") or [px, py, pyaw]
                            if not self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                                log.warning("live loop: tmap_lock timeout on guard preview — skipping")
                            else:
                                try:
                                    gg = tmap.to_occupancy(
                                        (float(rp[0]), float(rp[1]), float(rp[2])),
                                        half=3.5, res=0.05)
                                finally:
                                    self._tmap_lock.release()
                        if gg is not None:
                            st_prev = inflight.GuardState()
                            for _ in range(inflight.TRIP_TICKS):
                                gv = inflight.guard_step(
                                    st_prev, _PREVIEW_JOB, gg, wps, tag="preview",
                                    agent_radius=AGENT_RADIUS_M)
                            guard_info = {
                                "action": gv.action, "reason": gv.reason,
                                "chunk_age_s": round(chunk_age, 1),
                                "n_chunk": len(wps),
                                "mode": "preview",
                                "hz": round(hz, 1),
                                "inflight_hz": self.GUARD_HZ,
                                "block_xy": (list(gv.block_xy) if gv.block_xy is not None
                                             else None),
                                "block_dist_m": (None if gv.block_dist_m == float("inf")
                                                 else round(gv.block_dist_m, 2)),
                                "min_clearance_m": (None if gv.min_clearance_m == float("inf")
                                                    else round(gv.min_clearance_m, 3))}
                            if gv.action == inflight.ACT_STOP:
                                guard_info["stop_kind"] = (
                                    "blind" if gv.reason.startswith("map")
                                    else "imminent")
                            if gv.action == inflight.ACT_REPLAN:
                                reroute, why = self._reroute_why(
                                    gg, wps, AGENT_RADIUS_M, gv)
                                if not reroute:
                                    guard_info["action"] = inflight.ACT_STOP
                                    guard_info["stop_kind"] = "no_detour"
                                    guard_info["reason"] = f"{gv.reason} — {why}"
                    except Exception:                  # noqa: BLE001
                        guard_info = None

                    m = {"kind": "live", "t": now,
                         "guard_on": bool(self.guard_enabled),
                         "guard": guard_info, "reroute": reroute,
                         "cloud_age_s": round(age, 3),
                         "grid_n": grid.n, "grid_res": grid.res,
                         "grid_half": grid.half,
                         "frame": meta.get("frame", "?"),
                         **extra, **cloud.to_dict()}
                    with self._pub_lock:
                        self._plan_pub.send_multipart(
                            [b"plan", json.dumps(m, default=float).encode(),
                             planes], zmq.NOBLOCK)
                    self._live_skip = None
                except zmq.Again:
                    pass
                except Exception as e:            # noqa: BLE001
                    self._live_skip = f"tick failed: {type(e).__name__}: {e}"
                    log.debug("live plan tick failed", exc_info=True)

        def _guarded() -> None:
            """Restart loop() on crash so a single bad tick can't kill the stream.

            The loop is a daemon thread: an unhandled exception kills it silently
            and the plan panel goes blank with no log output and no indication
            that anything is wrong. Observed in the field: the facade log showed
            only `get_state` probe replies while the live plan thread was dead.
            The guard re-launches loop() after a 2 s pause (long enough for a
            transient resource conflict to clear, short enough to be invisible).
            """
            while True:
                try:
                    loop()
                except Exception:   # noqa: BLE001
                    log.error("live plan loop crashed — restarting in 2 s",
                              exc_info=True)
                    time.sleep(2.0)

        threading.Thread(target=_guarded, daemon=True).start()
        log.info("live occupancy stream at %.1f Hz", hz)

    def _start_guard(self, wps: list, render_pose, agent_radius: float,
                     tag: str | None = None) -> None:
        """Watch a chunk while it executes; cancel if the path becomes blocked.

        THE GAP THIS ADDRESSES. Without it the pre-submit check is the only
        obstacle check. During execution the drive server has no lidar
        awareness at all — its only abort reasons are "client heartbeat lost"
        and "odometry stale" — so a person stepping in front of a walking robot
        is seen by the terrain map, drawn on the deck, and acted on by nothing.
        The robot keeps going until it physically stalls (up to 7 s, and only
        AFTER contact), a human hits the e-stop, or the chunk finishes. In this
        release the guard is OBSERVE-ONLY (guard_enabled): it records and draws,
        and it stops nothing.

        The decision logic lives in asena.nav.planner.inflight, pure and unit-tested;
        this is only the thread, the map render, and the stop call.

        `stop` and not `estop`: this is the gentle end of the stop chain, it
        cancels the job and leaves the robot standing. The e-stop remains a
        human's to press, and nothing here touches SONIC.
        """
        if not (self.GUARD_ENABLED and wps and self._tmap is not None):
            return
        import threading as _th

        prev, stop = self._guard_stop, _th.Event()
        self._guard_stop = stop
        if prev is not None:
            prev.set()

        from asena.nav.planner import inflight
        from asena.nav.planner.inflight import GuardState, guard_step

        def loop() -> None:
            nonlocal wps, tag
            st = GuardState()
            last_rr = 0.0
            period = 1.0 / self.GUARD_HZ
            while not stop.is_set():
                time.sleep(period)
                try:
                    ds = self.drive.state()
                except Exception:                      # noqa: BLE001
                    break
                grid, ok = None, False
                try:
                    if self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                        try:
                            ok = (time.time() - self._tmap_t) <= self.MAP_MAX_AGE_S
                            if ok:
                                grid = self._tmap.to_occupancy(render_pose,
                                                               half=3.5, res=0.05)
                        finally:
                            self._tmap_lock.release()
                    else:
                        log.warning("guard: tmap_lock timeout"); ok = False
                except Exception:                      # noqa: BLE001
                    grid, ok = None, False

                v = guard_step(st, ds, grid, wps, tag=tag,
                               agent_radius=agent_radius, map_ok=ok)

                if v.trip and not self.guard_enabled:
                    self.last_guard = {"tripped": True, "action": "observed",
                                       "would": ("replan" if v.action ==
                                                 inflight.ACT_REPLAN
                                                 else "stop"),
                                       "disabled": True, "reason": v.reason,
                                       "t": time.time()}
                    log.warning("IN-FLIGHT GUARD (DISABLED): would have %s — %s",
                                v.action, v.reason)
                    st.blocked_ticks = 0
                    continue

                if (v.trip and v.action == inflight.ACT_REPLAN
                        and tag.count("-rr") < self.REROUTE_MAX_PER_CHUNK
                        and time.monotonic() - last_rr >= self.REROUTE_MIN_GAP_S):
                    here = inflight.point_at(
                        wps, inflight.chunk_progress(ds, wps))
                    new = self._reroute(grid, wps, agent_radius, v, here)
                    if new is not None:
                        try:
                            if stop.is_set():
                                break
                            da = self._anchor_for_drive(render_pose[0], render_pose[1],
                                                        render_pose[2])
                            rr = (self.drive.call("follow_path", {
                                      "waypoints": new, "tag": f"{tag}-rr", "anchor": da})
                                  if da is not None else
                                  {"status": "error",
                                   "message": "reroute anchor (SLAM) not registrable: "
                                              "no fresh SLAM pose"})
                        except Exception as exc:      # noqa: BLE001
                            rr = {"status": "error", "message": str(exc)}
                        if rr.get("status") == "ok":
                            self.last_guard = {
                                "tripped": True, "action": "rerouted",
                                "reason": v.reason, "n_wp": len(new),
                                "block_dist_m": round(v.block_dist_m, 2),
                                "ticks": st.ticks, "t": time.time()}
                            log.warning("IN-FLIGHT GUARD: %s — rerouted (%d wp)",
                                        v.reason, len(new))
                            self._guard_events.append("replan")
                            wps, tag = new, f"{tag}-rr"
                            st.blocked_ticks = 0
                            last_rr = time.monotonic()
                            continue
                    log.warning("IN-FLIGHT GUARD: %s — no reroute, stopping",
                                v.reason)

                if v.trip:
                    self._guard_events.append(
                        "stop" if v.action == inflight.ACT_STOP else "replan")
                    log.warning("IN-FLIGHT GUARD: %s — cancelling", v.reason)
                    if stop.is_set():
                        break
                    stopped, err = False, ""
                    for _ in range(self.STOP_ATTEMPTS):
                        try:
                            r = self.drive.call("stop", {}) or {}
                            if r.get("status") == "ok":
                                stopped = True
                                break
                            err = str(r.get("message") or r)
                        except Exception as exc:       # noqa: BLE001
                            err = str(exc)
                        log.error("guard stop failed (%s) — retrying", err)
                        time.sleep(period)
                    if stopped:
                        try:
                            if (self.drive.state() or {}).get("job_active"):
                                stopped, err = False, "job still active"
                        except Exception as exc:       # noqa: BLE001
                            stopped, err = False, f"unconfirmed: {exc}"
                    self.last_guard = {
                        "tripped": True,
                        "action": "stopped" if stopped else "STOP FAILED",
                        "reason": v.reason,
                        "min_clearance_m": round(v.min_clearance_m, 3),
                        "n_remaining": v.n_remaining,
                        "block_dist_m": round(v.block_dist_m, 2),
                        "ticks": st.ticks, "t": time.time(),
                        **({} if stopped else {"stop_error": err})}
                    if not stopped:
                        log.error("IN-FLIGHT GUARD COULD NOT STOP THE JOB (%s) "
                                  "— chunk is running unguarded", err)
                    break
                if v.done:
                    self.last_guard = {"tripped": False, "reason": v.reason,
                                       "ticks": st.ticks, "t": time.time()}
                    break

        def _watched() -> None:
            """Run the guard, then hand back this thread's drive socket.

            A guard thread is created per chunk, so without this each chunk
            leaves a REQ connection for the GC to notice eventually. Also fails
            CLOSED: if the loop raises, the operator is told the chunk went
            unwatched rather than the record freezing on the previous verdict.
            """
            try:
                loop()
            except Exception:                       # noqa: BLE001
                log.exception("IN-FLIGHT GUARD crashed — chunk is UNWATCHED")
                self.last_guard = {"tripped": False, "unwatched": True,
                                   "reason": "guard crashed — chunk unwatched",
                                   "t": time.time()}
            finally:
                self.drive._c.close_thread_socket()

        self._guard_thread = _th.Thread(target=_watched, daemon=True)
        self._guard_thread.start()

    def _reroute_why(self, grid, wps: list, agent_radius: float,
                     v, start_xy=(0.0, 0.0)) -> tuple[list | None, str]:
        """A bounded detour to the SAME endpoint, plus WHY when there is none.

        `start_xy` is where the ROBOT is, in the grid's frame — not the origin.
        The grid is rendered at the chunk's anchor, and by the time the guard
        trips the robot can bedup to a whole chunk past it, so planning from
        (0, 0) produces a detour whose first leg walks BACKWARDS to where the
        chunk started. That went unnoticed while the reroute was submitted with
        no anchor, because the drive server then re-based the whole path onto
        the current pose and the two errors partly cancelled. Anchoring the
        submit correctly is what exposes this one; they are a matched pair.

        The human gate approved an endpoint, not a polyline, so nudging the
        route around a pedestrian preserves the operator's intent while
        arriving somewhere else does not. Two bounds enforce that, and failing
        either means stop and hand the problem up rather than improvise:

          * the new path must END where the chunk was going
          * it must not stray further than REROUTE_MAX_DEV_M from the original

        Without them the guard becomes a general planner holding motion
        authority nobody granted it.

        THE REASON IS PART OF THE ANSWER. These two failures look identical on
        a panel and mean opposite things to the operator:

          * "the endpoint is occupied" — someone is standing where the chunk
            was going to finish. NO detour can exist; the bound is irrelevant.
          * "the detour is too wide" — a way around exists, but not inside the
            approved envelope. Now the bound is the thing to look at.

        Reporting the second when it was the first sends whoever is debugging
        to inspect REROUTE_MAX_DEV_M, which is exactly the wrong place. Observed
        live: reach 1.0 m with a person standing 1.0 m ahead is the first case,
        every time, and reads as a planner that refuses to go around people.
        """
        from asena.nav.planner.astar import MAX_WP, STEP_M, plan_to_goal
        from asena.nav.planner.bspline import smooth_path

        if not wps:
            return None, "no path to reroute"

        goal = (float(wps[-1][0]), float(wps[-1][1]))
        start_xy = (float(start_xy[0]), float(start_xy[1]))
        need = (math.hypot(goal[0] - start_xy[0], goal[1] - start_xy[1])
                + self.REROUTE_MAX_DEV_M)
        r = plan_to_goal(grid, goal, agent_radius=agent_radius,
                         start_xy=start_xy,
                         max_wp=max(MAX_WP, int(math.ceil(need / STEP_M)) + 1))
        if not r.ok or not r.waypoints:
            return None, f"the endpoint is unreachable ({r.status})"
        path = smooth_path(grid, r.waypoints,
                           agent_radius=agent_radius).waypoints

        end = path[-1]
        miss = math.hypot(end[0] - goal[0], end[1] - goal[1])
        if miss > self.REROUTE_ENDPOINT_TOL_M:
            return None, (f"the endpoint itself is blocked (nearest free point "
                          f"is {miss:.2f} m off it) — aim past the obstacle")
        orig = np.array([(float(w[0]), float(w[1])) for w in wps])
        dev = max(float(np.min(np.linalg.norm(orig - np.array(p), axis=1)))
                  for p in path)
        if dev > self.REROUTE_MAX_DEV_M:
            return None, (f"the only way around strays {dev:.2f} m, past the "
                          f"{self.REROUTE_MAX_DEV_M} m detour bound")
        return [[round(float(x), 3), round(float(y), 3)]
                for x, y in path], ""

    def _reroute(self, grid, wps: list, agent_radius: float, v,
                 start_xy=(0.0, 0.0)) -> list | None:
        """The detour only. See `_reroute_why` for the reason it failed."""
        return self._reroute_why(grid, wps, agent_radius, v, start_xy)[0]

    def _publish_plan(self, info: dict, sent: list,
                      render_pose=None) -> dict:
        """Ship the decision AND the grid it was made from, then drop the grid.

        The panel must show the field the checker actually used. Rebuilding a
        grid viewer-side from a different cloud snapshot would draw a picture
        that agrees with the verdict most of the time — and disagrees exactly
        when something moved, which is when an operator is looking.
        """
        self._decision_t = time.time()
        info.setdefault("t", self._decision_t)
        grid = info.pop("grid", None)
        render_pose = render_pose or info.pop("_render_pose", None) \
            or self._base_xy_yaw()
        info["render_pose"] = [round(float(v), 4) for v in render_pose]
        info["enforced"] = [[round(float(v), 3) for v in w] for w in sent]
        if self._plan_pub is None:
            return info
        try:
            meta = {k: v for k, v in info.items()}
            meta["t"] = time.time()
            meta["kind"] = "decision"
            if grid is not None:
                meta["grid_n"] = grid.n
                meta["grid_res"] = grid.res
                meta["grid_half"] = grid.half
            body = (np.ascontiguousarray(grid.state).tobytes()
                    if grid is not None else b"")
            if grid is not None:
                hp = ap = None
                try:
                    if self._tmap is not None and self._tmap_lock is not None:
                        if self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                            try:
                                fresh = (time.time() - self._tmap_t) <= self.MAP_MAX_AGE_S
                                if fresh:
                                    bxy, bh, bage = self._tmap.blocked_points(
                                        render_pose, t=time.time())
                                    hp = _plane_u8(bxy, bh, grid.n, grid.half,
                                                   grid.res, 100.0)
                                    ap = _plane_u8(bxy, bage, grid.n, grid.half,
                                                   grid.res, 10.0)
                            finally:
                                self._tmap_lock.release()
                        else:
                            log.warning("_publish_plan: tmap_lock timeout")
                except Exception:                      # noqa: BLE001
                    hp = ap = None
                if hp is None and self._last_cloud is not None:
                    hp = _height_raster(self._last_cloud, grid.n, grid.half,
                                        grid.res)
                if hp is not None:
                    body += hp
                    if ap is not None:
                        body += ap
            with self._pub_lock:
                self._plan_pub.send_multipart(
                    [b"plan", json.dumps(meta, default=float).encode(), body],
                zmq.NOBLOCK)
        except zmq.Again:
            pass
        except Exception:                         # noqa: BLE001
            log.debug("plan publish failed", exc_info=True)
        return info

    def _anchor_for_drive(self, x, y, yaw, frame: str | None = None,
                          st: dict | None = None) -> dict | None:
        """A pose in the facade's frame as the drive's follow_path wants its `anchor`: in LEG
        ODOMETRY. A SLAM-anchored pose (the lane runs) is rotated and
        translated with the two estimators' CURRENT poses, read at the same instant so drift
        between the frames cancels: dθ = odom.yaw − slam.yaw, p_odom = odom + R(dθ)(p − slam),
        yaw_odom = yaw + dθ. A leg-frame pose passes through. None when a SLAM pose cannot be
        registered right now (no fresh SLAM pose, or no odometry): the caller refuses rather than
        handing the drive a pose it would read in the wrong frame."""
        frame = frame or self._pose_src or "leg"
        if frame != "slam":
            return {"x": round(float(x), 4), "y": round(float(y), 4),
                    "yaw": round(float(yaw), 5)}
        slam = self._slam_fresh()
        st = st if isinstance(st, dict) else self.drive.state()
        odom = (st or {}).get("odom") or {}
        pos = odom.get("position") or []
        if slam is None or len(pos) < 2:
            return None
        dth = _wrap(float(odom.get("yaw", 0.0)) - float(slam[2]))
        dx, dy = float(x) - float(slam[0]), float(y) - float(slam[1])
        c, sn = math.cos(dth), math.sin(dth)
        return {"x": round(float(pos[0]) + c * dx - sn * dy, 4),
                "y": round(float(pos[1]) + sn * dx + c * dy, 4),
                "yaw": round(_wrap(float(yaw) + dth), 5)}

    TRAJ_MAX_LEN_M = 6.0
    TRAJ_MAX_WPS = 16

    def vln_traj_execute(self, params: dict) -> dict:
        """The leg executor: one planned chunk via follow_path, returning after submit.
        waypoints = [[x, y(, th_rad)]...] body-frame at the anchor pose (default: the current
        pose); a chunk sent while another walks SPLICES (receding horizon). Internal — no socket
        dispatches it: every leg reaches it through _submit_leg, behind the GO verbs' token and
        the halt epoch."""
        wps = params.get("waypoints") or []
        had_yaw = any(len(w) > 2 for w in wps)
        if not wps:
            return {"status": "error", "message": "no waypoints"}
        err = self.drive.guard()
        if err:
            return {"status": "error", "message": err}

        plan: dict = {"decision": "off"}
        if self.lidar is not None and params.get("enforce", True):
            a = params.get("anchor")
            wps, plan = self._plan_chunk(
                wps, float(params.get("agent_radius", AGENT_RADIUS_M)),
                anchor=a if isinstance(a, dict) else None,
                anchor_dated=bool(params.get("anchor_dated", False)))
            plan = self._publish_plan(plan, wps)
            self._last_plan = plan
            if not wps:
                log.warning("chunk refused: %s", plan.get("decision"))
                return {"status": "blocked", "plan": plan,
                        "message": plan.get("reason", plan["decision"])}
            if plan["decision"] != "clear":
                log.info("chunk %s (%d wps)", plan["decision"], len(wps))
        triplets = []
        length = 0.0
        px, py = 0.0, 0.0
        for wp in wps[: self.TRAJ_MAX_WPS]:
            x, y = float(wp[0]), float(wp[1])
            length += math.hypot(x - px, y - py)
            if length > self.TRAJ_MAX_LEN_M:
                log.info("vln_traj_execute: clamped chunk at %.1f m "
                         "(%d of %d wps)", self.TRAJ_MAX_LEN_M,
                         len(triplets), len(wps))
                break
            th = float(wp[2]) if (had_yaw and len(wp) > 2) else None
            triplets.append([round(x, 4), round(y, 4)]
                            + ([round(math.degrees(th), 1)] if th is not None
                               else []))
            px, py = x, y
        if triplets and not params.get("final") and len(triplets[-1]) > 2:
            triplets[-1] = triplets[-1][:2]

        if not triplets:
            return {"status": "error", "message": "chunk empty after clamp"}
        self._chunk_seq += 1
        req = {"waypoints": triplets,
               "tag": f'{params.get("tag", "vla")}#{self._chunk_seq}'}
        anchor = params.get("anchor")
        anchor_frame = "none"
        if isinstance(anchor, dict):
            anchor_frame = str(anchor.get("frame") or self._pose_src or "leg")
            drive_anchor = self._anchor_for_drive(
                anchor["x"], anchor["y"], anchor["yaw"], anchor_frame)
            if drive_anchor is None:
                msg = ("chunk anchor is a SLAM-frame pose and no fresh SLAM pose is available "
                       "to register it to the drive's odometry — re-capture and re-plan")
                log.warning("chunk %s refused: %s", req["tag"], msg)
                return {"status": "error", "message": msg, "plan": plan}
            req["anchor"] = drive_anchor
        r = self.drive.call("follow_path", req)
        if r.get("status") != "ok":
            log.warning("follow_path refused chunk %s: %s (anchor %s, frame %s)",
                        req["tag"], r.get("message") or r.get("status"),
                        req.get("anchor"), anchor_frame)
            return r
        guard_note = "started"
        guard_radius = float(params.get("agent_radius", AGENT_RADIUS_M))
        try:
            self._start_guard(
                [(float(w[0]), float(w[1])) for w in triplets],
                ((float(anchor["x"]), float(anchor["y"]), float(anchor["yaw"]))
                 if isinstance(anchor, dict) else self._base_xy_yaw()),
                guard_radius,
                tag=req["tag"]) or None
            if not self.GUARD_ENABLED:
                guard_note = "disabled"
            elif self._tmap is None:
                guard_note = "no map — chunk is UNWATCHED"
        except Exception as exc:                       # noqa: BLE001
            guard_note = f"failed to start ({exc}) — chunk is UNWATCHED"
            log.error("in-flight guard did not start: %s", exc)
        acc = r.get("accepted") or {}
        out = {"status": "ok", "guard": guard_note, "anchor_frame": anchor_frame,
               "spliced": bool(r.get("spliced")),
               "path_len_m": acc.get("path_len_m"),
               "waypoints_sent": len(triplets), "plan": plan}
        return out

    def dispatch(self, action: str, params: dict) -> dict:
        if action == "lidar_floor_status":
            return self.lidar_floor_status()
        if action == "lidar_floor_align":
            return self.lidar_floor_align()
        if action == "ping":
            dr = self.drive.call("ping")
            ob = self.obs.call("ping")
            return {"pong": True, "drive": dr.get("status") == "ok",
                    "obs": ob.get("status") == "ok" or bool(ob.get("pong"))}
        if action == "get_state":
            return self.get_state()
        if action == "pano":
            return self.obs.call(action, params or {})
        if action == "slam_grid_raw":
            got = (getattr(self.lidar, "slam_map", lambda: None)()
                   if self.lidar else None)
            if got is None:
                return {"status": "error",
                        "message": "no slam map on the wire yet"}
            meta, planes, age = got
            st = self.dispatch("get_state", {})
            return {"status": "ok", "n": int(meta["n"]),
                    "res_m": float(meta["res"]),
                    "half_m": float(meta["half"]),
                    "age_s": round(float(age), 2),
                    "planes_b64": base64.b64encode(planes).decode(),
                    "plane_order": ["hits", "seen", "height_dm", "base_dm"],
                    "map_pose": st.get("map_pose")}
        if action == "stop":
            return self.drive.call("stop")
        if action == "nav_halt":
            return self._halt_everything(str(params.get("why", "nav_halt")))
        if action == "nudge":
            return self.nudge(params)
        if action == "nav_campaign":
            return self.nav_campaign(params)
        if action == "nav_campaign_go":
            return self.nav_campaign_go(params)
        if action == "say":
            return self.drive.call("say", params or {})
        if action == "listen":
            secs = max(2.0, min(15.0, float((params or {}).get("seconds", 6))))
            if self._listen.get("running"):
                return {"status": "error",
                        "message": "already listening — poll listen_result"}
            self._listen = {"running": True, "t0": time.time(),
                            "seconds": secs, "result": None}

            def _run() -> None:
                r = self.drive.call("listen", {"seconds": secs},
                                    rcv_ms=8000)
                if r.get("status") == "ok" and r.get("listening"):
                    deadline = time.time() + secs + 75
                    while time.time() < deadline:
                        time.sleep(1.0)
                        r = self.drive.call("listen_result", {},
                                            rcv_ms=8000)
                        if not (r.get("status") == "ok"
                                and r.get("listening")):
                            break
                self._listen = {**self._listen, "running": False,
                                "result": r, "t_done": time.time()}

            threading.Thread(target=_run, daemon=True).start()
            return {"status": "ok", "listening": True, "seconds": secs,
                    "message": f"listening for {secs:.0f}s — poll "
                               "listen_result (the facade stays responsive; "
                               "HALT still works)"}
        if action == "listen_result":
            st = dict(self._listen)
            if st.get("running"):
                return {"status": "ok", "listening": True,
                        "elapsed_s": round(time.time() - st["t0"], 1)}
            if st.get("result") is None:
                return {"status": "error", "message": "nothing was listening"}
            return {"status": "ok", "listening": False, **st["result"]}
        if action == "reset_map":
            self._tmap_clear_pending = True
            self._tmap_keep_near_pending = False
            if self.lidar is not None:
                self.lidar.clear_crumbs()
            if self._route_keeper is not None:
                self._route_keeper.clear()
            if self._fsm is not None:
                self._fsm.abandon("map reset")
            self._guard_events.clear()
            self.last_guard = None
            return {"status": "ok", "cleared": ["terrain_map", "trajectory",
                                                "route", "goal", "guard"]}
        if action == "nav_plan_goal":
            from asena.nav.planner.astar import plan_to_goal

            try:
                gx = float(params.get("x"))
                gy = float(params.get("y"))
            except (TypeError, ValueError):
                return {"status": "error", "message": "need numeric x, y"}
            if self._tmap is None or self._tmap_lock is None:
                return {"status": "error",
                        "message": "no terrain map — is --live-plan-hz on?"}
            if not self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                return {"status": "error", "message": "map lock timeout"}
            max_wp = max(1, min(int(params.get("max_wp", 8)), 64))
            goal_d = math.hypot(float(params.get("x", 0.0) or 0.0),
                                float(params.get("y", 0.0) or 0.0))
            half_default = max(3.5, min(6.0, goal_d + 1.0))
            half = max(2.0, min(float(params.get("half", half_default)), 6.0))
            try:
                age = time.time() - self._tmap_t
                grid_or_err = ({"status": "error", "message": f"map stale by {age:.1f}s"}
                               if age > self.MAP_MAX_AGE_S
                               else self._tmap.to_occupancy(self._base_xy_yaw(),
                                                            half=half, res=0.05))
            finally:
                self._tmap_lock.release()
            if isinstance(grid_or_err, dict):
                return grid_or_err
            grid = grid_or_err
            agent_radius = float(params.get("agent_radius", AGENT_RADIUS_M))

            r = plan_to_goal(grid, (gx, gy), agent_radius=agent_radius,
                             max_wp=max_wp)
            pulled = 0.0
            while not r.ok and goal_d - pulled > 1.5:
                pulled += 0.5
                f = (goal_d - pulled) / goal_d
                r = plan_to_goal(grid, (gx * f, gy * f),
                                 agent_radius=agent_radius, max_wp=max_wp)
            if pulled and r.ok:
                r = dataclasses.replace(r, status=f"{r.status} (aim pulled "
                                        f"in {pulled:.1f} m)")

            info = {"kind": "goal",
                    "t": time.time(),
                    "decision": r.status,
                    "reason": ("" if r.ok else r.status),
                    "grid": grid,
                    "original": [[round(float(x), 3), round(float(y), 3)]
                                  for x, y in r.waypoints],
                    "clearance_m": [round(r.min_clearance_m, 3)],
                    "n_obstacles": int((grid.state == 1).sum()),
                    "goal_yaw": r.goal_yaw,
                    "length_m": round(r.length_m, 3),
                    "truncated": bool(r.truncated),
                    "full_length_m": round(r.full_length_m, 3),
                    "nodes": r.nodes_expanded}
            sent = [[round(float(x), 3), round(float(y), 3)]
                    for x, y in r.waypoints]
            info = self._publish_plan(info, sent,
                                      render_pose=self._base_xy_yaw())
            self._last_plan = info
            return {"status": "ok", "plan": info, "result": {
                "status": r.status, "waypoints": sent,
                "length_m": round(r.length_m, 3),
                "truncated": bool(r.truncated),
                "full_length_m": round(r.full_length_m, 3),
                "min_clearance_m": round(r.min_clearance_m, 3),
                "pulled_m": round(pulled, 2),
                "nodes_expanded": r.nodes_expanded}}
        if action == "nav_leg":
            from asena.nav.planner.one_shot import LEG_MAX_M, plan_leg

            try:
                gx, gy = float(params["x"]), float(params["y"])
            except (KeyError, TypeError, ValueError):
                return {"status": "error", "message": "nav_leg needs x, y"}
            seq0 = int(self._halt_seq)
            cur_ub = self._pixel_proposal
            src_ub = str(cur_ub.get("src") or "")
            if (src_ub in self._CARD_WORDS and cur_ub.get("state") == "proposed"
                    and params.get("stamp")):
                a_what, _, adj = self._CARD_WORDS[src_ub]
                gx0 = float(params.get("x", 0.0) or 0.0)
                gy0 = float(params.get("y", 0.0) or 0.0)
                if math.hypot(gx0, gy0) > 0.05 or abs(float(params.get("turn_deg", 0) or 0)) > 0.5:
                    return {"status": "error",
                            "message": f"the pending proposal is {a_what}; DISMISS it "
                                       "before walking somewhere"}
                t_slot = cur_ub.get("t")
                with self._go_lock:
                    cur2 = self._pixel_proposal
                    if cur2.get("t") != t_slot or cur2.get("state") != "proposed":
                        return {"status": "error",
                                "message": f"the {adj} proposal changed before GO"}
                    err = self._go_names_this_card(cur2, params)
                    if err:
                        log.warning("GO refused: %s", err)
                        return {"status": "error", "message": err}
                    k = int((cur2.get("stage") or {}).get("k") or 1)
                    now = time.time()
                    self._pixel_proposal = {
                        **cur2, "state": "approved",
                        "approved_by": str(params.get("approved_by", "agent_socket")),
                        "t_resp": now,
                        **({"stage_pending": False,
                            "stages": [{**s, "t_resp": now} if s.get("k") == k else s
                                       for s in cur2.get("stages") or []]}
                           if "stage" in cur2 else {})}
                if src_ub == "sidestep":
                    self._stop_campaign("sidestep took over")
                    self._wait_still()
                    return self._run_sidestep(t_slot, seq0,
                                              float(cur2.get("sideways_m") or 0.0))
                if src_ub == "gripper":
                    self._stop_campaign("gripper motion took over")
                elif k == 1:
                    self._stop_campaign("upper-body motion took over")
                    self._wait_still()
                return self._run_stage(t_slot, k, seq0)
            if str(params.get("frame", "body")) == "odom":
                px, py, yaw = self._base_xy_yaw()
                c, s_ = math.cos(-yaw), math.sin(-yaw)
                dx, dy = gx - px, gy - py
                gx, gy = c * dx - s_ * dy, s_ * dx + c * dy
            self._stop_campaign("nav_leg took over")
            if self._fsm is not None and self._fsm.to_dict().get("goal"):
                self._fsm.abandon("nav_leg took over — one commander at a time")
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                log.warning("nav_leg: abandoned the receding FSM campaign "
                            "(its goal predated this leg)")
            turn = float(params.get("turn_deg") or 0.0)
            if abs(turn) >= 2.0 and math.hypot(gx, gy) < 0.05:
                self._wait_still()
                r = self._submit_motion(
                    seq0, lambda: self.drive.call("turn_by", {"degrees": turn}))
                if r.get("status") != "ok":
                    if params.get("stamp"):
                        self._stamp_terminal(
                            "denied" if r.get("halted") else "done_stopped",
                            denied_by="nav_halt" if r.get("halted") else None,
                            outcome=str(r.get("message", "turn refused")))
                    return {"status": "ok",
                            "leg": {"turn_deg": turn, "n_wp": 0,
                                    "length_m": 0.0, "arrived": False,
                                    "reason": "turn refused"},
                            "execute": {"status": "error",
                                        "message": r.get("message",
                                                         "turn refused")}}
                if params.get("stamp"):
                    if self._pixel_proposal.get("state") == "proposed":
                        self._pixel_proposal = {**self._pixel_proposal,
                                                "state": "approved",
                                                "approved_by": str(params.get(
                                                    "approved_by",
                                                    "agent_socket")),
                                                "t_resp": time.time()}

                    def _watch_turn(t0=time.time()) -> None:
                        while time.time() - t0 < 2.0:
                            st = self.drive.state()
                            if st.get("status") == "ok" and st.get("job_active"):
                                break
                            time.sleep(0.1)
                        while time.time() - t0 < 12.0:
                            st = self.drive.state()
                            if st.get("status") == "ok" and not st.get("job_active"):
                                break
                            time.sleep(0.15)
                        self._pixel_proposal = {
                            **self._pixel_proposal, "state": "done_arrived",
                            "t_done": time.time(),
                            "outcome": f"turned {turn:+.0f}° in place."}

                    threading.Thread(target=_watch_turn, daemon=True).start()
                return {"status": "ok",
                        "leg": {"turn_deg": turn, "n_wp": 0, "length_m": 0.0,
                                "arrived": False,
                                "reason": f"turn {turn:+.0f}° in place"},
                        "execute": {"status": "ok"}}
            cap = float(params.get("max_m", LEG_MAX_M))
            waited = self._wait_still()
            gp = self.dispatch("nav_plan_goal", {"x": gx, "y": gy,
                                                 "max_wp": 24})
            res = (gp.get("result") or {}) if gp.get("status") == "ok" else {}
            leg = plan_leg(res.get("waypoints") or [], (gx, gy), max_m=cap,
                           plan_status=str(res.get("status")
                                           or gp.get("message") or "error"))
            out = {"status": "ok", "leg": {
                "n_wp": len(leg.waypoints), "length_m": round(leg.length_m, 2),
                "remaining_m": round(leg.remaining_m, 2),
                "capped": leg.capped, "arrived": leg.arrived,
                "settle_wait_s": round(waited, 2),
                "reason": leg.reason}}
            if leg.arrived or not leg.ok:
                if params.get("stamp"):
                    self._stamp_terminal("done_arrived" if leg.arrived else "done_stopped",
                                         outcome=str(leg.reason))
                return out
            if not params.get("execute"):
                out["waypoints"] = [[round(w[0], 3), round(w[1], 3)]
                                    for w in leg.waypoints]
                return out
            _p0x, _p0y, _, _p0yaw = self._base_pose()
            goal_w = (_p0x + math.cos(_p0yaw) * gx - math.sin(_p0yaw) * gy,
                      _p0y + math.sin(_p0yaw) * gx + math.cos(_p0yaw) * gy)
            leg_capped = bool(leg.capped)
            ex = self._submit_leg(leg.waypoints, seq0)
            out["execute"] = {"status": ex.get("status"),
                              "message": ex.get("message"),
                              "guard": ex.get("guard")}
            if params.get("stamp") and ex.get("status") != "ok":
                self._stamp_terminal(
                    "denied" if ex.get("halted") else "done_stopped",
                    denied_by="nav_halt" if ex.get("halted") else None,
                    outcome=str(ex.get("message") or "leg refused"))
            if params.get("stamp") and ex.get("status") == "ok":
                if self._pixel_proposal.get("state") == "proposed":
                    self._pixel_proposal = {**self._pixel_proposal,
                                            "state": "approved",
                                            "approved_by": str(params.get(
                                                "approved_by",
                                                "agent_socket")),
                                            "t_resp": time.time()}
                rem = float(leg.remaining_m)

                leg_t0 = time.time()
                leg_len = float(leg.length_m)
                _st0 = self.drive.state()
                pl_base = (float(_st0["path_length"])
                           if isinstance(_st0, dict)
                           and _st0.get("path_length") is not None else None)
                _od0 = (_st0.get("odom") or {}) if isinstance(_st0, dict) else {}
                log.info("leg start: slam_pose=%s odom_pos=%s odom_yaw=%.1fdeg "
                         "goal_body=(%.2f,%.2f)",
                         [round(v, 2) for v in self._base_pose()[:2]] +
                         [round(math.degrees(self._base_pose()[3]), 1)],
                         [round(float(v), 2)
                          for v in (_od0.get("position") or [0, 0, 0])[:2]],
                         math.degrees(float(_od0.get("yaw") or 0.0)),
                         gx, gy)

                def _watch_leg(rem_m: float = rem,
                               planned_m: float = leg_len) -> None:
                    t0 = time.monotonic()
                    end = "done_stopped"
                    why = "leg watcher timed out"
                    short = False
                    beside = False
                    pl0 = pl_base
                    while time.monotonic() - t0 < 45.0:
                        st = self.drive.state()
                        if st.get("status") != "ok":
                            why = "drive link lost mid-leg"
                            break
                        if pl0 is None and st.get("path_length") is not None:
                            pl0 = float(st["path_length"])
                        walked = (max(0.0, float(st.get("path_length") or 0.0)
                                      - pl0) if pl0 is not None else None)
                        wtxt = (f"moved {walked:.1f} m"
                                if walked is not None else "moved")
                        if not st.get("job_active"):
                            lr = (st.get("last_result") or {})
                            if str(lr.get("status")) == "done":
                                end = "done_arrived"
                                on_obj = (rem_m > 0.35
                                          and self._goal_is_object(goal_w, rem_m))
                                if on_obj and not leg_capped:
                                    beside = True
                                    facing = self._face_goal(goal_w, seq0)
                                    why = self._beside_text(wtxt, rem_m, facing)
                                elif rem_m > 0.35:
                                    short = True
                                    why = (f"{wtxt} — leg done; ~{rem_m:.1f} m "
                                           "of the route remains and you are "
                                           "NOT at the target. Re-observe "
                                           "before acting or claiming "
                                           "progress."
                                           + (" The goal cell itself is an "
                                              "object on the map — expect the "
                                              "next leg to stop short of it."
                                              if on_obj else ""))
                                else:
                                    why = f"{wtxt} — arrived."
                            else:
                                g = self.last_guard or {}
                                of = (f"{wtxt} of {planned_m:.1f} m planned"
                                      if walked is not None else wtxt)
                                if (g.get("tripped")
                                        and float(g.get("t") or 0) >= leg_t0):
                                    why = (f"{of} — guard stop: "
                                           f"{g.get('reason', 'tripped')}. "
                                           "Re-observe before acting.")
                                else:
                                    why = (f"{of} — stopped (operator or "
                                           "HALT). Re-observe before acting.")
                            break
                        time.sleep(0.2)
                    self._guard_events.clear()
                    if self._pixel_proposal.get("state") == "approved":
                        self._pixel_proposal = {**self._pixel_proposal,
                                                "state": end, "outcome": why,
                                                "leg_short": short,
                                                "beside": beside,
                                                "t_done": time.time()}

                threading.Thread(target=_watch_leg, daemon=True,
                                 name="leg-watch").start()
            return out

        if action in ("nav_set_goal", "nav_state", "nav_abandon", "nav_tick"):
            from asena.nav.planner.nav_fsm import C_PLAN, C_STOP, NavFSM, Situation

            with self._fsm_lock:
                if self._fsm is None:
                    self._fsm = NavFSM()
            seq0 = self._halt_seq

            if action == "nav_state":
                return {"status": "ok", "fsm": self._fsm.to_dict(),
                        "guard": self.last_guard,
                        "pose_src": self._pose_src}
            if action == "nav_abandon":
                self._stop_campaign("nav_abandon")
                self._fsm.abandon(str(params.get("reason", "abandoned")))
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                return {"status": "ok", "fsm": self._fsm.to_dict()}
            if action == "nav_set_goal":
                try:
                    gx, gy = float(params["x"]), float(params["y"])
                except (KeyError, TypeError, ValueError):
                    return {"status": "error", "message": "need numeric x, y"}
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                if str(params.get("frame", "body")) == "body":
                    px, py, yaw = self._base_xy_yaw()
                    c, s_ = math.cos(yaw), math.sin(yaw)
                    gx, gy = px + c * gx - s_ * gy, py + s_ * gx + c * gy
                self._pose_frame_changed = False
                self._fsm.set_goal((gx, gy))
                return {"status": "ok", "fsm": self._fsm.to_dict()}

            if self._pose_frame_changed:
                self._pose_frame_changed = False
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                if self._fsm.s.goal_xy is not None:
                    self._fsm.abandon("pose anchor frame changed "
                                      "(slam lane toggled) — re-propose")
            st = self.drive.state()
            fx, fy, _ = self._base_xy_yaw(st)
            ev = None
            while True:
                try:
                    e = self._guard_events.popleft()
                except IndexError:
                    break
                ev = "stop" if (ev == "stop" or e == "stop") else e
            job_on = bool(st.get("job_active")) if isinstance(st, dict) else False
            sit = Situation(pose_xy=(float(fx), float(fy)),
                            job_active=job_on,
                            guard_action=ev,
                            plan_ok=params.get("plan_ok"))
            cmd = self._fsm.step(sit)
            out = {"status": "ok", "command": cmd.action, "reason": cmd.reason,
                   "fsm": self._fsm.to_dict()}
            if (self._pixel_proposal.get("state") == "approved"
                    and not self._pixel_proposal.get("campaign")):
                fsm_now = self._fsm.to_dict()
                done = None
                if fsm_now.get("state") == "arrived":
                    done = ("done_arrived", "arrived at the goal")
                elif fsm_now.get("state") == "emergency" or cmd.action == C_STOP:
                    done = ("done_stopped",
                            "local planner stop en route — the endpoint is "
                            "blocked (obstacle)")
                elif (fsm_now.get("state") == "wait_target"
                      and fsm_now.get("goal") is None):
                    done = ("done_stopped",
                            fsm_now.get("last") or "goal abandoned")
                if done:
                    self._pixel_proposal = {**self._pixel_proposal,
                                            "state": done[0],
                                            "outcome": done[1],
                                            "t_done": time.time()}
                    self._announce("done",
                                   "Arrived." if done[0] == "done_arrived"
                                   else "Stopping here.", 4.0)

            if cmd.action == C_STOP:
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                out["stop"] = self.drive.call("stop", {})
                return out
            if cmd.action == C_PLAN and params.get("execute"):
                px, py, yaw = self._base_xy_yaw()
                dx, dy = cmd.goal_xy[0] - px, cmd.goal_xy[1] - py
                c, s_ = math.cos(-yaw), math.sin(-yaw)
                gp = self.dispatch("nav_plan_goal",
                                   {"x": c * dx - s_ * dy,
                                    "y": s_ * dx + c * dy,
                                    "max_wp": 24})
                res = (gp.get("result") or {}) if gp.get("status") == "ok" else {}
                wps = res.get("waypoints") or []
                out["plan"] = {"status": res.get("status", gp.get("message")),
                               "n_wp": len(wps)}
                if not wps:
                    self._fsm.step(Situation(pose_xy=sit.pose_xy, plan_ok=False))
                    out["fsm"] = self._fsm.to_dict()
                    return out
                from asena.nav.planner.route_keeper import RouteKeeper
                if self._route_keeper is None:
                    self._route_keeper = RouteKeeper()
                cf, sf = math.cos(yaw), math.sin(yaw)
                fresh_odom = [(px + cf * w[0] - sf * w[1],
                               py + sf * w[0] + cf * w[1]) for w in wps]
                rem_odom = self._route_keeper.remaining((px, py))
                rem_clear = None
                if len(rem_odom) >= 2:
                    rem_body = [[c * (wx - px) - s_ * (wy - py),
                                 s_ * (wx - px) + c * (wy - py)]
                                for wx, wy in rem_odom]
                    chk = self.vln_traj_check({"waypoints": rem_body,
                                               "final": True})
                    rem_clear = (bool(chk.get("usable"))
                                 and not chk.get("blocked"))
                chosen_odom, switched, why = self._route_keeper.decide(
                    (px, py), fresh_odom, rem_clear)
                out["route"] = why
                if switched:
                    wps = [[round(w[0], 3), round(w[1], 3)] for w in wps]
                else:
                    wps = [[round(c * (wx - px) - s_ * (wy - py), 3),
                            round(s_ * (wx - px) + c * (wy - py), 3)]
                           for wx, wy in chosen_odom]
                wps = wps[:8]
                ex = self._submit_leg(wps, seq0)
                ok = ex.get("status") == "ok"
                out["execute"] = {"status": ex.get("status"),
                                  "guard": ex.get("guard")}
                self._fsm.step(Situation(pose_xy=sit.pose_xy, plan_ok=ok,
                                         job_active=ok))
                out["fsm"] = self._fsm.to_dict()
            return out

        if action == "pixel_proposal":
            return {"status": "ok", "proposal": self._pixel_proposal,
                    "lane": self._lane()}
        if action == "set_lane":
            return self.set_lane(params or {})
        if action == "nav_upper_body_pose":
            st = self.drive.state() if self.drive is not None else {}
            if st.get("status") != "ok":
                return {"status": "error", "message": "drive unreachable"}
            return {"status": "ok", "upper_body_pose": st.get("upper_body_pose"),
                    "upper_body_hold": st.get("upper_body_hold")}
        if action == "nav_upper_body":
            if params.get("stages") is not None:
                return self._propose_chain(params)
            rows = params.get("rows") or []
            err = self._check_rows(rows)
            if err:
                return {"status": "error", "message": err}
            pv, why = _valid_preview(params.get("preview"))
            if why:
                return {"status": "error", "message": f"preview refused: {why}"}
            dmax = max((abs(float(a) - float(b)) for r in rows[1:]
                        for a, b in zip(r[1:], rows[0][1:])), default=0.0)
            cur = self._pixel_proposal
            if cur.get("state") == "proposed":
                return {"result": "pending", "reason": "previous proposal still awaiting the "
                                                      "operator — re-attached to it"}
            hold = bool(params.get("hold", False))
            summary = str(params.get("summary") or "")[:160]
            route = {"status": "upper_body",
                     "reason": (f"upper body: {len(rows)} rows over {float(rows[-1][0]):.1f} s, "
                                f"largest joint move {math.degrees(dmax):.0f}°"
                                + (", hold the final pose" if hold else "")
                                + (f" — {summary}" if summary else "")),
                     "waypoints": [], "length_m": 0.0}
            self._chain = None
            self._pixel_proposal = {
                "status": "ok", "x": 0.0, "y": 0.0, "range_m": 0.0, "turn_deg": 0.0,
                "src": "upper_body", "route": route, "rows": rows, "hold": hold,
                "t": time.time(), "state": "proposed",
                **({"preview": pv} if pv else {})}
            self._announce("prop", "Awaiting approval.", 10.0)
            return {"result": "proposed",
                    "route": {"status": "upper_body", "reason": route["reason"]},
                    "reason": "shadow mode — upper-body motion proposed to the operator's deck"}
        if action == "nav_gripper":
            return self.nav_gripper(params or {})
        if action == "pixel_proposal_respond":
            if not self._pixel_proposal:
                return {"status": "error", "message": "no proposal pending"}
            decision = str(params.get("decision", "deny"))
            if decision not in ("deny", "clear"):
                return {"status": "error",
                        "message": f"decision '{decision}' not allowed"}
            expect = params.get("expect_state")
            with self._go_lock:
                cur = self._pixel_proposal.get("state")
                if expect is not None and cur != expect:
                    return {"status": "error", "error": "state_changed",
                            "message": f"proposal is {cur!r}, not {expect!r} — "
                                       "nothing changed",
                            "proposal": self._pixel_proposal}
                reason = str(params.get("reason") or "").strip()[:300]
                self._pixel_proposal = ({} if decision == "clear" else
                                        {**self._pixel_proposal, "state": "denied",
                                         "denied_by": str(params.get(
                                             "denied_by", "agent_socket")),
                                         **({"deny_reason": f"operator DECLINED: {reason}"}
                                            if reason else {}),
                                         "t_resp": time.time()})
            return {"status": "ok", "proposal": self._pixel_proposal}
        return {"status": "error", "message": f"unknown action '{action}'"}


PREVIEW_KEYS = ("kind", "v", "side", "w", "h", "calib_id", "text", "target_px", "grip_px",
                "tip_px", "wrist_px", "jaw_open", "jaw_closed", "approach", "width_mm",
                "waist_moved_deg", "cam")
PREVIEW_CAM_KEYS = ("t", "waist", "quat")
PREVIEW_POINTS = ("target_px", "grip_px", "tip_px", "wrist_px")
PREVIEW_LINES = ("jaw_open", "jaw_closed", "approach")
PREVIEW_TEXT_MAX = 120
PREVIEW_LINE_MAX = 16
PREVIEW_BYTES_MAX = 4096
PREVIEW_FRAME_MAX = 8192


def _valid_preview(pv) -> tuple[dict | None, str]:
    """(the block to store, "") for a preview of PREVIEW_KEYS' shape, (None, "") for none (absent
    or null), else (None, why not). The stored block is a copy through JSON, equal to what came:
    nothing the device sent later mutates the record."""
    if pv is None:
        return None, ""
    if not isinstance(pv, dict):
        return None, "it must be an object"
    extra = sorted(str(k)[:24] for k in pv if k not in PREVIEW_KEYS)
    if extra:
        return None, f"unknown key(s) {', '.join(extra[:4])}"
    missing = [k for k in PREVIEW_KEYS if k not in pv]
    if missing:
        return None, f"missing key(s) {', '.join(missing[:4])}"
    try:
        body = json.dumps(pv, allow_nan=False)
    except ValueError:
        return None, "every number must be finite"
    except TypeError:
        return None, "it must be plain JSON"
    if len(body.encode()) > PREVIEW_BYTES_MAX:
        return None, f"{len(body.encode())} bytes of JSON (at most {PREVIEW_BYTES_MAX})"

    def num(x) -> bool:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return False
        try:
            return math.isfinite(x)
        except OverflowError:
            return False

    if pv["kind"] != "grasp":
        return None, "kind must be 'grasp'"
    if pv["v"] != 1 or not isinstance(pv["v"], int) or isinstance(pv["v"], bool):
        return None, "v must be 1"
    if pv["side"] not in ("left", "right"):
        return None, "side must be 'left' or 'right'"
    w, h = pv["w"], pv["h"]
    for k, x in (("w", w), ("h", h)):
        if not (isinstance(x, int) and not isinstance(x, bool) and 0 < x <= PREVIEW_FRAME_MAX):
            return None, f"{k} must be the frame's size in pixels (1..{PREVIEW_FRAME_MAX})"
    for k in ("calib_id", "text"):
        if not isinstance(pv[k], str) or len(pv[k]) > PREVIEW_TEXT_MAX:
            return None, f"{k} must be text of at most {PREVIEW_TEXT_MAX} characters"

    def pixel(p) -> bool:
        return (isinstance(p, (list, tuple)) and len(p) == 2 and num(p[0]) and num(p[1])
                and -w <= p[0] <= 2 * w and -h <= p[1] <= 2 * h)

    for k in PREVIEW_POINTS:
        if pv[k] is not None and not pixel(pv[k]):
            return None, (f"{k} must be null or [u, v]: numbers within a frame's width and "
                          "height of the frame")
    for k in PREVIEW_LINES:
        line = pv[k]
        if not isinstance(line, (list, tuple)) or len(line) > PREVIEW_LINE_MAX:
            return None, f"{k} must be a list of at most {PREVIEW_LINE_MAX} [u, v] points"
        if not all(pixel(p) for p in line):
            return None, (f"{k}'s points must be [u, v]: numbers within a frame's width and "
                          "height of the frame")
    if pv["width_mm"] is not None and not (num(pv["width_mm"]) and pv["width_mm"] >= 0):
        return None, "width_mm must be null or a width >= 0"
    if not (num(pv["waist_moved_deg"]) and 0 <= pv["waist_moved_deg"] <= 360):
        return None, "waist_moved_deg must be an angle in degrees (0..360)"
    cam = pv["cam"]
    if not isinstance(cam, dict) or tuple(sorted(cam)) != tuple(sorted(PREVIEW_CAM_KEYS)):
        return None, "cam must be {t, waist, quat}: the camera pose the marks were drawn for"
    if not (num(cam["t"]) and 0 <= cam["t"] < 1e11):
        return None, "cam.t must be a time (seconds)"
    waist = cam["waist"]
    if not (isinstance(waist, (list, tuple)) and len(waist) == 3
            and all(num(x) and -7 <= x <= 7 for x in waist)):
        return None, "cam.waist must be the three waist joints in radians"
    quat = cam["quat"]
    if quat is not None and not (isinstance(quat, (list, tuple)) and len(quat) == 4
                                 and all(num(x) and -1.001 <= x <= 1.001 for x in quat)):
        return None, "cam.quat must be null or a unit quaternion [w, x, y, z]"
    return json.loads(body), ""


def _probe_send(sock, identity, delimiter, msg: dict) -> None:
    """Send a ROUTER reply. Falls back to send_json for legacy REP callers.
    ``default=str`` so a numpy scalar in a reply cannot kill the serving
    thread."""
    body = json.dumps(msg, default=str).encode()
    if identity is not None:
        sock.send_multipart([identity, delimiter or b"", body])
    else:
        sock.send(body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--socket", default="ipc:///tmp/asena-g1-nav.sock",
                    help="the agent socket (ZMQ REP): the device server's "
                         "facade_main points here")
    ap.add_argument("--socket-tcp", type=int, default=0,
                    help="ALSO bind the agent socket on "
                         "tcp://<--socket-tcp-bind>:<port> (loopback by "
                         "default). Same REP socket, same poll loop, second "
                         "doorway.")
    ap.add_argument("--drive", default="tcp://127.0.0.1:5562",
                    help="SONIC drive server endpoint (tcp://127.0.0.1:5562 on "
                         "the Thor; the twin's drive on :5662)")
    ap.add_argument("--lidar-pub", default="",
                    help="Mid-360 obstacle feed, e.g. 127.0.0.1:5561 "
                         "(backends/g1_real/stream/stream_server.py --lidar). Enables "
                         "the lidar checks (the leg ladder, the route check, the "
                         "live plan); without it the facade has no geometry and "
                         "a check returns an error.")
    ap.add_argument("--socket-tcp-bind", default="127.0.0.1",
                    help="interface for --socket-tcp (default loopback: only "
                         "processes ON the robot may propose motion)")
    ap.add_argument("--probe-port", type=int, default=5566,
                    help="read-only probe endpoint for the device and the deck "
                         "(0 disables). Commands nothing: see PROBE_OK.")
    ap.add_argument("--nav-port", type=int, default=0,
                    help="TCP port for nav write commands (nav_set_goal, nav_tick, "
                         "nav_abandon, nav_state). 0 disables. ROUTER socket — "
                         "concurrent callers are fine but only the viewer should "
                         "connect to this port.")
    ap.add_argument("--live-plan-hz", type=float, default=NavFacade.LIVE_PLAN_HZ,
                    help="stream the occupancy field continuously at this rate "
                         "(0 = only publish when a chunk is actually planned). "
                         "Live frames carry kind=live and NO trajectory: the "
                         "panel must not imply a verdict that was never made.")
    ap.add_argument("--plan-pub", type=int, default=5565,
                    help="port to PUB every check/repair/truncate decision on, "
                         "with the grid it was made from, for the deck's "
                         "plan panel. 0 disables. Publish-only: nothing here "
                         "can be commanded, and a subscriber that goes away "
                         "cannot stall the request path.")
    ap.add_argument("--auth-token-file", default="",
                    help="capability token gating the ESCALATION verbs "
                         "(TOKEN_REQUIRED) at every socket boundary. Absent flag or missing "
                         "file = gating disabled (sim/dev). The real stack "
                         "passes ~/.asena/gate_token.")
    ap.add_argument("--ext-deadman-s", type=float, default=0.0,
                    help="halt a running campaign when NO external caller "
                         "(deck/watchdog/device on the main+probe sockets) "
                         "has been heard for this many seconds — the Thor "
                         "stops itself when the operator link is lost. "
                         "0 disables (sim default); the real stack passes 5.")
    ap.add_argument("--stream-host", default="127.0.0.1",
                    help="the stream server's host: it runs on the same "
                         "machine (the supervisor passes 127.0.0.1)")
    ap.add_argument("--stream-port", type=int, default=0,
                    help="the stream server's PUB port (0 = 5561; its REP is "
                         "one below it; the Thor's facade unit passes 5571)")
    args = ap.parse_args()

    facade = NavFacade(args.drive, stream_host=args.stream_host,
                       stream_port=args.stream_port, lidar_pub=args.lidar_pub,
                       plan_pub_port=args.plan_pub,
                       live_plan_hz=args.live_plan_hz)
    import uuid as _uuid
    facade._boot_id = _uuid.uuid4().hex[:10]
    facade._start_live_plan(getattr(facade, "_live_plan_hz", 0.0))
    facade.nav_port = args.nav_port
    facade.EXT_DEADMAN_S = float(args.ext_deadman_s)
    facade._ext_last_req = time.monotonic()
    tok = None
    if args.auth_token_file:
        try:
            tok = Path(args.auth_token_file).expanduser() \
                .read_text().strip() or None
        except OSError:
            tok = None
        if not tok:
            log.error("--auth-token-file %s is missing or empty: REFUSING "
                      "TO START. Run `just groot-up` (step 0 creates the "
                      "token), or drop the flag for an ungated dev run.",
                      args.auth_token_file)
            raise SystemExit(2)
    facade._auth_token = tok
    facade.drive.token = tok
    log.info("escalation gating: %s", "ON" if tok else "off (no token)")

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.bind(args.socket)
    if args.socket_tcp:
        sock.bind(f"tcp://{args.socket_tcp_bind}:{args.socket_tcp}")
        log.info("agent socket also on tcp://%s:%d%s", args.socket_tcp_bind,
                 args.socket_tcp,
                 "" if args.socket_tcp_bind.startswith("127.") else
                 "  — NETWORK-EXPOSED full-authority socket (an exception to the loopback rule)")

    probe = None
    if args.probe_port:
        probe = ctx.socket(zmq.REP)
        probe.bind(f"tcp://0.0.0.0:{args.probe_port}")
        log.info("read-only probe endpoint on tcp://0.0.0.0:%d %s",
                 args.probe_port, sorted(PROBE_OK))

    nav_sock = None
    if args.nav_port:
        nav_sock = ctx.socket(zmq.ROUTER)
        nav_sock.bind(f"tcp://0.0.0.0:{args.nav_port}")
        log.info("nav write endpoint on tcp://0.0.0.0:%d %s",
                 args.nav_port, sorted(NAV_WRITE))

    def _mark_link(params: dict) -> None:
        if params.pop(LINK_MARK, None):
            facade._ext_last_req = time.monotonic()

    def _dispatch(action: str, params: dict, tag: str) -> dict:
        t0 = time.monotonic()
        try:
            reply = facade.dispatch(action, params)
        except Exception as exc:  # noqa: BLE001
            log.warning("dispatch %s failed: %s", action, exc)
            reply = {"status": "error", "message": f"{action}: {exc}"}
        if "status" not in reply:
            reply["status"] = "ok"
        log.info("%s=%s %.0fms", tag, action, (time.monotonic() - t0) * 1000)
        return reply

    def _serve_nav() -> None:
        """The deck's WRITE port: GO, HALT, the floor fit — every one
        of them must answer within the deck's 2.5 s even while the agent's
        socket is mid-action. Every frame that arrives gets one reply,
        whatever is in it: this thread must never die."""
        while True:
            try:
                frames = nav_sock.recv_multipart()
            except Exception as exc:  # noqa: BLE001
                log.warning("nav recv failed: %s", exc)
                continue
            try:
                _nid, _empty2, raw = frames[0], frames[1], frames[2]
            except Exception:  # noqa: BLE001
                log.warning("nav frame malformed: %d parts", len(frames))
                continue
            try:
                req = json.loads(raw)
                if (not isinstance(req, dict)
                        or not isinstance(req.get("action", ""), str)
                        or not isinstance(req.get("params", {}) or {}, dict)):
                    raise ValueError("malformed request")
            except Exception:  # noqa: BLE001
                try:
                    _probe_send(nav_sock, _nid, _empty2,
                                {"status": "error", "message": "malformed request"})
                except Exception as exc:  # noqa: BLE001
                    log.warning("nav reply failed: %s", exc)
                continue
            action = req.get("action", "")
            params = req.get("params", {}) or {}
            _mark_link(params)
            if action not in NAV_WRITE:
                _probe_send(nav_sock, _nid, _empty2,
                            {"status": "error",
                             "message": f"not a nav-write action: {action}"})
            elif (ref := check_auth(action, params,
                                    facade._auth_token)) is not None:
                _probe_send(nav_sock, _nid, _empty2, ref)
            else:
                try:
                    reply = _dispatch(action, params, "nav")
                except Exception as exc:  # noqa: BLE001
                    reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
                try:
                    _probe_send(nav_sock, _nid, _empty2, reply)
                except Exception as exc:  # noqa: BLE001
                    log.warning("nav reply failed: %s", exc)

    def _serve_rep(cur, tag: str, allow: frozenset | None) -> None:
        """A REP socket (the agent's, or the read-only probe). Every request
        gets exactly one reply, whatever happens: a REP left in 'must send'
        would take the port down with it."""
        while True:
            try:
                raw = cur.recv()
            except Exception as exc:  # noqa: BLE001
                log.warning("%s recv failed: %s", tag, exc)
                try:
                    cur.send_json({"status": "error", "message": "malformed request"})
                except Exception:  # noqa: BLE001
                    time.sleep(0.05)
                continue
            reply: dict
            try:
                req = json.loads(raw)
                if (not isinstance(req, dict)
                        or not isinstance(req.get("action", ""), str)
                        or not isinstance(req.get("params", {}) or {}, dict)):
                    reply = {"status": "error", "message": "malformed request"}
                else:
                    action = req.get("action", "")
                    params = req.get("params", {}) or {}
                    _mark_link(params)
                    if allow is not None and action not in allow:
                        reply = {"status": "error",
                                 "message": f"{action!r} is not a read-only probe "
                                            f"action; allowed: {sorted(allow)}"}
                    else:
                        ref = check_auth(action, params, facade._auth_token)
                        reply = ref if ref is not None else _dispatch(action, params, tag)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s handling failed: %s", tag, exc)
                reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
            try:
                cur.send_json(reply, default=str)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s reply failed: %s", tag, exc)
                try:
                    cur.send_json({"status": "error", "message": "reply not serialisable"})
                except Exception:  # noqa: BLE001
                    pass

    log.info("G1 nav facade on %s (drive=%s stream=%s:%d)",
             args.socket, args.drive, args.stream_host, args.stream_port or 5561)
    if nav_sock is not None:
        threading.Thread(target=_serve_nav, name="nav-write", daemon=True).start()
    if probe is not None:
        threading.Thread(target=_serve_rep, args=(probe, "probe", PROBE_OK),
                         name="probe", daemon=True).start()
    _serve_rep(sock, "action", None)

if __name__ == "__main__":
    main()
