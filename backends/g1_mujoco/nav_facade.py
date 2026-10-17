#!/usr/bin/env python3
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
#: Actions the read-only probe endpoint will serve. Everything else is refused
#: by name. All of these plan, check or report; none reaches the drive server.
PROBE_OK = frozenset({"nav_upper_body",   # PROPOSES an upper-body motion; no authority
                      "nav_gripper",   # PROPOSES one jaw motion as a card; no authority
                      "nav_upper_body_pose",   # reads the commanded arm pose
                      "set_lane",   # the device's lane beacon (gates arm and jaw cards); expires
                      "nav_plan_goal",
                      "get_state", "nav_state", "lidar_floor_status",
                      "pixel_proposal",
                      # operator verdict on a shadow proposal — clears/denies
                      # a plan; commands no motion.
                      "pixel_proposal_respond",
                      # nudge PROPOSES an atomic micro-motion: same
                      # shadow pipeline, same zero authority until GO.
                      # nav_campaign PROPOSES a continuous walk;
                      # starting it is nav_campaign_go on the WRITE port.
                      "nudge", "nav_campaign",
                      # the ticked equirect — a pure read, zero motion authority
                      "pano",
                      # the async listen's result poll — a pure read
                      "listen_result",
                      # the raw SLAM grid planes for agent-written skill
                      # code (an LLM cannot read a million points; the
                      # numpy in a skill it writes can) — a pure read
                      "slam_grid_raw"})
NAV_WRITE = frozenset({
    "nav_set_goal", "nav_tick", "nav_abandon", "nav_state", "nav_leg",
    # starts an APPROVED continuous campaign — motion authority,
    # so it lives here with the other GO paths.
    "nav_campaign_go",
    # The composite stop: campaign + FSM + DRIVE STOP +
    # proposal deny in one verb, tokenless — de-escalation is always open.
    # Deliberately NOT on the read-only probe: it changes state, loudly.
    "nav_halt",
    "reset_map",   # RESET WORLD's map wipe; token-gated
    "lidar_floor_align",  # changes the obstacle geometry; operator-only, no motor commands
})

# ---- capability-token boundary (the critical-finding fix) -----
#
# Every facade socket binds 0.0.0.0 and the main socket has no allowlist, so
# before this boundary ANY LAN process — including a workspace skill written
# by the agent — could send nav_set_goal, which the facade explicitly treats
# as the operator's approval of a pending proposal. The rule that fixes it:
# ESCALATION IS AUTHENTICATED; DE-ESCALATION IS ALWAYS OPEN. Anything that
# starts motion or removes a brake needs the human-held token
# (~/.asena/gate_token on the Thor + the deck browser's sessionStorage —
# nowhere else); every stop/read/brake-arming verb stays open to every
# caller, forever. Enforced at the socket recv loops in main(), NOT in
# dispatch() — internal calls (nav_leg -> vln_traj_execute) are unaffected
# and the property is structural per socket. No token file configured =
# gating disabled (sim/dev unchanged).
#: Marks a request as originating from the operator's side (the deck browser,
#: the watchdog), the only evidence that the operator link is alive. Thor-local
#: pollers must never set it — see the deadman stamp in main().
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

#: campaign arrival ring: the FLOOR is a collision property (tighter means
#: walking nearer whatever stopped the plan) and the agent may only loosen
#: it, up to the ceiling; a person sets both
ARRIVE_RADIUS_M = 0.35
ARRIVE_RADIUS_MAX_M = 1.5
#: the shortest campaign budget an agent may set — below this a walk cannot
#: even clear one leg and every campaign reads as a timeout
CAMPAIGN_MIN_S = 30.0
#: "Beside the target" IS arrival, within this ring, when the goal's own spot
#: cannot be stood on. A hunted/remembered coordinate is the OBJECT — a box
#: ray ranged by lidar/MoGe to ~±1 m — so the point itself is often inside
#: the thing (or the wall it hangs on). Without this, `remaining < 0.35`
#: could never fire: the local planner pulls every leg goal back to free
#: space and goto twitches micro-legs at the leg cap (wandering back and
#: forth near the object). 1.2 m = robot
#: radius + a typical object half-extent + ranging slack, and it is close
#: enough that the target must be in view — which is the real terminal test.
NEAR_ENOUGH_M = 1.2
#: how much later than a jaw command a gripper telemetry frame must be stamped (t_wall, the
#: service's publish time) before a jaw stage is judged off it: the drive writes
#: grippers.<side>.last_command the moment the service REPLIES (1-3 ms after the request, on the
#: link's worker thread), while the motion state rides the service's NEXT publish (PUB_EVERY 4 at
#: LOOP_HZ 200: up to 20 ms later). One publish period plus margin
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
            # Per-call deadline. One timeout has to cover both "walk this whole
            # chunk" and "what is your pose", and sizing it for the walk means a
            # status query against a DOWN drive server holds the facade's single
            # REP socket for the full 15 s. Everything else queues behind it —
            # including vln_traj_check, so the collision checker goes offline
            # because something asked for odometry. Cheap calls say so.
            #
            # Safe to mutate now: this socket belongs to this thread alone.
            s.setsockopt(zmq.RCVTIMEO, self._rcv if rcv_ms is None else rcv_ms)
            s.send_json({"action": action, "params": params or {}})
            return s.recv_json()
        except zmq.ZMQError as exc:
            # REQ is broken after a timeout — this thread reconnects next call.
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

    #: The facade's copy of the capability token: the drive
    #: gates its escalation verbs too, and the facade's own motion relays
    #: (follow_path, turn_by — all human-approved upstream) must pass.
    token: str | None = None

    def call(self, action: str, params: dict | None = None,
             rcv_ms: int | None = None) -> dict:
        p = dict(params or {})
        if self.token:
            p.setdefault("token", self.token)
        return self._c.call(action, p, rcv_ms=rcv_ms)

    #: A live drive server answers get_state in ~1 ms; anything past this is a
    #: dead server, not a slow one.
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

    #: Class-level so a partially-built instance still behaves. Tests construct
    #: this via __new__ and inject frames, which is the right shape for a test
    #: of the crop maths — it should not have to know that a resolution lease
    #: exists. Defaults here also mean "never leased" is the correct start state
    #: rather than an accident.
    _rep_addr = ""
    _lease_at = 0.0

    #: Recent DECODED panos, keyed by the stream meta `seq` (both the X5 and
    #: Theta publishers stamp it): a second pano call on the same frame does
    #: not decode the JPEG again.
    #:
    #: SIZE, HONESTLY: these are numpy uint8 arrays, not the JPEGs. One X5
    #: frame (2880x1440x3) is ~12 MB and a Theta 4K one ~22 MB, so the ring
    #: costs ~50 MB (X5) to ~90 MB (Theta) — not the 2.8 MB an earlier
    #: comment claimed by counting compressed bytes. That is
    #: affordable on the Thor (decoding a 4K JPEG is ~80 ms), but it is real
    #: memory and the bound must stay small.
    _PANO_RING_MAX = 3

    def __init__(self, host: str, pub_port: int = 5561, rep_port: int = 5560):
        import collections
        import json
        import threading
        self._json = json
        self._pano_ring: collections.OrderedDict[int, np.ndarray] = \
            collections.OrderedDict()
        # The resolution lease is held here because THIS is the object that
        # knows an observation was actually served.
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
                except Exception:  # noqa: BLE001 — timeout/transient: keep listening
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
                    # Every publish path in stream_server.py stamps "t", so an
                    # unstamped frame means an unknown producer — and a frame
                    # whose age cannot be established is not evidence about now.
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

    #: Re-assert at most this often. The lease outlives it by 3x, so a slow
    #: chunk never lets the camera fall back mid-run.
    LEASE_EVERY_S = 5.0
    LEASE_S = 15.0
    #: A frame older than this is not evidence about now. The Theta publishes
    #: at 10/s (2K) or 5/s (4K), so this is ~5 frames of slack.
    FRAME_MAX_AGE_S = 1.0
    #: How long a 2K->4K switch may take. MEASURED at 10.7 s on this rig:
    #: gstreamer tears the pipeline down and renegotiates with the camera, and
    #: nothing is published in between.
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
            # The FIRST lease of a run flips the camera to 4K, which restarts
            # the gstreamer pipeline and publishes nothing for ~10.7 s
            # (measured). Record that a switch is in flight so the next
            # observation WAITS for a fresh frame instead of serving the last
            # 2K frame from before the gap — a view the robot may already
            # have walked out of.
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
            # The full equirect, downscaled, with F/R/B/L heading ticks — no
            # agent-facing raw pano existed before. Fresh+lease
            # path: a pano is an observation like any other.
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
            # eu = (lon/2pi + 0.5)(w-1), +lon = image right: F center,
            # R at 3/4, L at 1/4, B split across both edges.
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
    # Same indexing as asena.nav.map.occupancy._ij: rows = x, cols = y.
    i = np.clip(((cloud.xy[:, 0] + half) / res).astype(np.int32), 0, n - 1)
    j = np.clip(((cloud.xy[:, 1] + half) / res).astype(np.int32), 0, n - 1)
    cm = np.clip(np.rint(cloud.z * 100.0), 1, 255).astype(np.uint8)
    flat = i * n + j
    # np.maximum.at, not fancy assignment: duplicate cells must keep the TALLEST
    # return, and plain out[flat] = cm keeps whichever happens to be last.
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
        # A BOUNDED QUEUE, not CONFLATE. Conflate is the natural fit — this tap
        # only ever wants the newest sweep — but ZMQ_CONFLATE does not support
        # multi-part messages, and the feed sends [topic, meta, payload]. Setting
        # it aborted the process from inside libzmq:
        #     Assertion failed: !_more (src/fq.cpp:80)
        # intermittently, taking the facade down with no Python traceback.
        #
        # RCVHWM=4 gets the property that mattered: the default 1000 over
        # ~320 KB messages is a ~320 MB ceiling if another load starves this
        # thread, and a backlog would also defeat CLOUD_MAX_AGE_S, since `age`
        # measures time since RECEIPT. The loop below drains to the newest.
        def _new_sub():
            s = zmq.Context.instance().socket(zmq.SUB)
            s.setsockopt(zmq.RCVTIMEO, 1000)
            s.setsockopt(zmq.RCVHWM, 4)
            s.subscribe(b"lidar")
            # SLAM pose: published by the slam-lane bridge on the
            # same wire. Optional by construction — absent while
            # stream_server owns the sensor, present when the SLAM lane does.
            s.subscribe(b"slam_pose")
            # SLAM global grid (hits+seen+height planes, ~0.5 Hz): the global
            # router's map and the agent's raw grid (slam_grid_raw).
            s.subscribe(b"slam_map")
            s.connect(endpoint if "://" in endpoint else f"tcp://{endpoint}")
            return s

        sub = _new_sub()
        self._slam: tuple[float, float, float, float] | None = None  # x,y,yaw,t
        self._slam_map: tuple[dict, bytes, float] | None = None  # meta,planes,t
        # BREADCRUMBS (RAW frame): everywhere the robot's centre has actually
        # BEEN this SLAM session. Proof of walkability the global planner can
        # trust past its own inflation: at 0.2 m planning cells + 0.35 m
        # dilation, every ~0.9 m doorway closes — so the return from the
        # elevator run could not route back through the door the
        # robot had just WALKED through, and A* gambled a 42.7 m hook through
        # unseen space instead. ~0.15 m spacing, bounded to ~900 m of track.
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
                except Exception:  # noqa: BLE001 — timeout/transient: keep listening
                    # REBUILD ON SILENCE (StreamTap's lesson): ZMQ
                    # does not reliably resubscribe when the publisher
                    # PROCESS was replaced — observed live: a facade started
                    # before the SLAM lane never received a frame and the
                    # map read "stale by <epoch>" forever. 10 s of silence
                    # -> fresh socket; free when the wire is genuinely idle.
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
                    # ZMQ subscriptions are PREFIX matches: subscribing
                    # "slam_pose" also delivers slam_pose_fast (50 Hz), whose
                    # EMPTY payload used to fall through here and overwrite
                    # the latest sweep — the live plan loop then saw 0 returns
                    # forever (the blank safety-plan panel of every SLAM-lane
                    # session). Only exact "lidar" updates the sweep.
                    continue
                # Drain to the newest sweep. With a bounded HWM this is at most
                # a few frames, and it is what CONFLATE would have done if it
                # could carry multipart. Slam poses in the backlog still land.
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
                    elif t2 == b"lidar":   # exact: prefix-matched strays skip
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
    #: Optional collaborators, declared at class level because ABSENT IS A
    #: VALID STATE for each: the facade runs without --lidar-pub (no geometry,
    #: so checks return an error instead of a guess) and without --plan-pub (no
    #: panel listening). Tests also build this via __new__ with a fake drive,
    #: and a test of waypoint-angle conversion should not have to know that a
    #: lidar exists to stay green.
    lidar = None
    _plan_pub = None
    _pub_lock = threading.Lock()   # class default so a bare instance is safe
    #: Shared terrain map. Written by the live-plan thread, READ by the
    #: REP thread inside _plan_chunk, hence the lock: a scatter-write
    #: mid-read would hand the checker a torn grid, and the checker is
    #: the thing that decides whether the robot moves.
    _tmap = None
    _tmap_lock = None
    _tmap_lock_timeout = 2.0   # seconds; acquire() uses this throughout
    _tmap_t = 0.0
    _decision_t = 0.0
    #: One-shot guard event for the FSM to consume. Set by the guard
    #: thread, cleared on read, so a single trip is acted on once and
    #: not re-litigated on every subsequent tick.
    #: Guard -> nav_tick handoff. A DEQUE, not an attribute, because
    #:
    #:     ev, self._guard_event = self._guard_event, None
    #:
    #: is LOAD_ATTR then STORE_ATTR with nothing pinning the GIL between them.
    #: A trip landing in that window is discarded permanently — and the guard
    #: writes its event once and immediately breaks, so there is no retry. The
    #: consequence is not a missing log line: the guard has ALREADY cancelled
    #: the job, so the next nav_tick sees job_active=False from S_EXEC, NavFSM
    #: returns C_PLAN, and with execute=True the facade replans and walks back
    #: at the obstacle the guard just stopped for.
    #:
    #: append() and popleft() on a deque are atomic under the GIL, so the
    #: handoff needs no lock. maxlen bounds it if nav_tick is never called.
    _guard_events = collections.deque(maxlen=16)
    _chunk_seq = 0
    #: Set to retire the previous guard the instant a new chunk is submitted.
    _guard_stop = None
    _fsm = None
    #: RouteKeeper — the committed route the executor is walking.
    _route_keeper = None
    _guard_thread = None
    last_guard = None
    #: Newest check/repair/truncate decision, for the deck's plan panel.
    _last_plan: dict = {}
    #: The card record: the latest proposal awaiting the person's GO (or its outcome).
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
        # The guard's ON flag (_GUARD_ON_FLAG) is RETIRED: a leftover
        # /tmp/asena_guard_on from an older install must not resurrect the
        # guard on a restart. Observed, logged, removed — never honored.
        self._retire_guard_flag(self._GUARD_ON_FLAG)
        #: THE RULE THIS FILE OBEYS: a ZMQ socket belongs to exactly one thread.
        #: Violating it does not raise — it aborts the process (see _Client).
        #:
        #: REQ clients (self.drive, self.obs) enforce this themselves: _Client
        #: hands each thread its own socket, so they are safe to call from the
        #: main loop, the live-plan thread and the guard thread alike.
        #:
        #: self._plan_pub is the one exception, because a PUB cannot be bound
        #: twice on one port. It is therefore the only shared socket, and the
        #: only thing _pub_lock protects.
        self.drive = DriveMotion(drive_endpoint)
        self.lidar = LidarTap(lidar_pub) if lidar_pub else None
        #: Serialises the ONLY socket two threads must genuinely share. The
        #: critical section is a single non-blocking send_multipart — no nested
        #: locks, no I/O wait — so it cannot deadlock and holds for microseconds.
        self._pub_lock = threading.Lock()
        self._guard_events = collections.deque(maxlen=16)
        if plan_pub_port:
            # SNDHWM 2 + NOBLOCK: a stalled panel drops plans rather than
            # applying backpressure to the thing deciding whether to move.
            self._plan_pub = zmq.Context.instance().socket(zmq.PUB)
            self._plan_pub.setsockopt(zmq.SNDHWM, 2)
            self._plan_pub.setsockopt(zmq.LINGER, 0)
            self._plan_pub.bind(f"tcp://0.0.0.0:{plan_pub_port}")
            self._live_plan_hz = float(live_plan_hz)
        # observations: the robot's sensor stream — the stream server's 360
        # camera on the Thor (loopback): its PUB at stream_port, its REP one below
        self.obs = RealObs(stream_host or "127.0.0.1",
                           pub_port=stream_port or 5561,
                           rep_port=(stream_port or 5561) - 1)
        self._path_total = 0.0  # cumulative travelled distance (m)

    # ---- state ----
    def get_state(self) -> dict:
        """Agent-style pose + drive readiness (position/heading contract kept)."""
        st = self.drive.state()
        if st.get("status") != "ok":
            return st
        odom = st.get("odom") or {}
        pos = odom.get("position", [0.0, 0.0, 0.79])
        # The AGENT's pose of record, in ITS frame (the raw SLAM map
        # frame). "position"/"heading" below stay leg-odom — the deck
        # and drive metering read those — but an agent that does arithmetic
        # with odom numbers against map-frame memory coordinates gets nonsense.
        # Consumers that speak to the agent must prefer this.
        map_pose = None
        slam = self._slam_fresh()
        if slam is not None:
            map_pose = {"position": [round(slam[0], 3), round(-slam[1], 3)],
                        "heading_deg": round(math.degrees(-slam[2]), 1)}
        # Travelled metres: the DRIVE's odometer when it publishes one — it
        # sees every job. The facade-side accumulator only counted paths run
        # with wait=True, and one-shot legs (the only way the robot
        # walks) run wait=False: a finished 30 m mission read 0.0 m and
        # task_complete's travel guard rejected the success at the finish
        # line.
        drive_pl = st.get("path_length")
        return {
            "position": [float(pos[0]), float(pos[1]),
                         float(pos[2]) if len(pos) > 2 else 0.79],
            "heading": round(math.degrees(float(odom.get("yaw", 0.0))), 2),
            "map_pose": map_pose,
            "path_length": (round(float(drive_pl), 3) if drive_pl is not None
                            else round(self._path_total, 3)),
            # the FRAME's identity: SLAM's frame is fixed for one facade
            # boot and changes at the next. Anchor state stamped with this
            # can tell "a re-check failed in the SAME frame" (keep the
            # anchor) from "an anchor from an older frame" (stale, clear).
            "boot_id": self._boot_id or "?",
            # the most recent composite stop, so a HALT that fired BETWEEN
            # operator tool calls reaches the operator's next reply (the
            # decoration) instead of being discoverable only by noticing
            # the robot stopped moving
            "last_halt": getattr(self, "_last_halt", None),
            "armed": st.get("armed"), "job_active": st.get("job_active"),
            "sonic_started": st.get("sonic_started"),
            "anchor_err_deg": st.get("anchor_err_deg"),
            "odom_fresh": odom.get("fresh"),
            # Health fields the operator/watchdog steer by:
            # SoC was buried in odom.bms and dropped here — the ONE consumer
            # of "should I wrap up?" couldn't see it. None-safe: the sim twin
            # publishes no bms and the floor is inert there by construction.
            "soc": (odom.get("bms") or {}).get("soc"),
            "battery_floor": st.get("battery_floor"),
            "guard_enabled": self.guard_enabled,
            # camera health (real rig only): the blind-run monitor and the
            # checkpoint engine's freshness validation read this. getattr
            # twice — sim render clients have no health(), and __new__-built
            # test facades have no obs at all.
            "camera": (self.obs.health()
                       if hasattr(getattr(self, "obs", None), "health")
                       else None),
            # drive job summary passthrough: the trajectory backend's
            # pipelined splice trigger + the agent UI's path map read this
            "job": st.get("job"),
            # HOW the last job ended, not just that it did. "stopped" means
            # someone with stop authority cancelled it — the in-flight guard
            # or an operator — and a caller that walks a sequence of chunks must
            # tell that apart from a chunk completing, or it plans again and
            # keeps walking toward whatever stopped it.
            "last_result": st.get("last_result"),
            # the drive's gripper telemetry, passed through as it came:
            # the device's state line, the deck's gripper row and nav_gripper's early
            # refusals read the snapshot here. {} when the drive serves no gripper (started
            # without --grippers), so a drive without grippers shows nothing new.
            "grippers": st.get("grippers") or {},
        }

    #: Which estimator anchors the world frame right now: "leg" (drive odom)
    #: or "slam" (arise_slam via the slam-lane bridge). Sticky
    #: with loud switching: a frame change invalidates every world-indexed
    #: memory, so the switch clears the terrain map and abandons the goal
    #: rather than silently mixing frames.
    _pose_src: str | None = None
    _tmap_clear_pending = False
    _pose_frame_changed = False
    POSE_SLAM_FRESH_S = 1.0

    #: Deadband hold on the SLAM pose. slam_pose is a MEASUREMENT — ±1-2 cm
    #: and a few tenths of a degree of noise, stepped at every mapping fix —
    #: where leg odom was an integration (frozen-smooth at rest). Without the
    #: hold, the terrain map re-anchors on that noise every tick and the
    #: whole remembered world shimmers in the safety-plan render. Below-threshold deltas keep
    #: the held pose; real motion exceeds the threshold every tick and
    #: follows continuously. Thresholds sit at the noise floor, under one
    #: 0.05 m grid cell.
    _slam_hold: tuple[float, float, float] | None = None
    HOLD_XY_M = 0.03
    HOLD_YAW_RAD = 0.014  # ~0.8 deg

    def _slam_fresh(self) -> tuple[float, float, float] | None:
        if self.lidar is None:
            return None
        got = getattr(self.lidar, "slam_pose", lambda: None)()
        if got is None or got[3] > self.POSE_SLAM_FRESH_S:
            self._slam_hold = None    # lane gone: don't hold a stale pose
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
            # frame CHANGE mid-session: remembered cells and the FSM goal are
            # indexed in the old frame — ghosts now. Clear via flags (the live
            # loop owns the tmap lock; nav_tick owns the FSM) — never inline.
            self._tmap_clear_pending = True
            self._tmap_keep_near_pending = False  # a frame change: nothing is kept
            self._pose_frame_changed = True
            self._stop_campaign("pose anchor flipped")
            if self.lidar is not None:      # breadcrumbs are frame-indexed too
                self.lidar.clear_crumbs()
            # THE FRAME CHANGED: a new boot_id, so any anchor measured
            # against the old frame reads as stale.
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
        # SLAM anchor: same source as _base_pose, so the terrain
        # map's cells and the planner's goals share one frame. Back-dating
        # still uses the odom TWIST — velocity is frame-local and the odom
        # yaw-rate is the best 500 Hz signal either way.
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

    #: Speak the NAV STATE MACHINE's transitions — "Awaiting approval.",
    #: "Starting to move.", "Arrived." OFF by default: standing
    #: next to the robot you can already see all three, and hearing every
    #: intermediate step of every leg turns the voice into background noise,
    #: which is the fastest way to stop hearing the lines that matter.
    #:
    #: The MECHANISM stays and so do the alerts that are not
    #: intermediate steps: the drive still says "Battery low" and "Halting."
    #: Flip this to True to get the narration back.
    ANNOUNCE_NAV_STATE = False

    #: THE IN-FLIGHT GUARD'S MOTION AUTHORITY. False = OBSERVE-ONLY: it
    #: watches at 20 Hz, computes and records verdicts (last_guard, the plan
    #: lane, the flight recorder) — and never acts.
    #:
    #: DEFAULT OFF, BY DECISION. The guard's false-trip
    #: history (motion-smeared sweeps, one-cell grid noise, its own arm
    #: through the band) cost more walks than its true trips saved, and the
    #: operator is physically present with the e-stop for every run.
    #: The standing brakes with the guard off: the drive's own aborts
    #: (heartbeat, stale odom), physical stall, and the human. There is NO
    #: re-enable path: no socket verb turns it on, and the old /tmp
    #: flag is retired at startup. Tests that exercise the
    #: guard's acting machinery set this attribute directly, in-process.
    guard_enabled = False

    #: Persistence for the NON-DEFAULT state. With observe-only as the
    #: default, it is turning the guard ON that must survive a unit restart
    #: (the first version persisted OFF, and every deploy restart silently
    #: re-enabled the guard on an operator who had turned it off). /tmp on
    #: purpose: a reboot clears the flag and lands back on the default.
    _GUARD_ON_FLAG = "/tmp/asena_guard_on"

    #: Stillness gate for PLANNING moments (not for the receding loop, which
    #: replans mid-walk by design). v/yaw thresholds mirror the drive's own
    #: SETTLE_V/SETTLE_VYAW; the extra hold is the lidar batch window (~0.6 s
    #: at 10 Hz), so the sweep the plan sees postdates the motion.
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
                break                        # fail open: no drive, no wait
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

    #: One nudge step's ceiling. Anything longer is TRAVEL and belongs to
    #: goto/walk, where the receding pipeline earns its keep.
    NUDGE_MAX_M = 1.0
    #: ...and its floor.
    NUDGE_MIN_M = 0.25
    #: the sidestep's floor and ceiling (provisional until the gait is measured): at or below the drive's ARRIVE_TOL_M (0.10 m) move_delta starts in its rotate
    #: phase and steps nothing, so 0.12 m is the honest floor; past 0.30 m a lateral move is
    #: a WALK (planned, corridor-checked on a fresh sweep) — this one is checked on map memory
    SIDESTEP_MIN_M = 0.12
    SIDESTEP_MAX_M = 0.30
    #: the sidestep watcher's bound (the drive's own JOB_TIMEOUT_S is 25 s)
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
            # PURE TURN: no translation to check — a standing rotation the
            # in-flight guard watches like any job. Still rides the gate.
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
        self._wait_still()                 # same smear gate as every proposal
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
        self._wait_still()                 # the strip is read in a still robot's pose
        px, py, yaw = self._base_xy_yaw()
        min_clear, n_unknown, why = self._lateral_strip(dy, (px, py, yaw))
        if why:
            return {"result": "reselect", "reason": why}
        word = "LEFT" if dy > 0 else "RIGHT"
        # the strafe's endpoint: body (0, dy) in the pose the strip was read in, to the agent
        # frame (y negated) the way _await_leg_go writes leg_target
        wx, wy = px - math.sin(yaw) * dy, py + math.cos(yaw) * dy
        # ±4° is the drive's YAW_TOL_DEG (the rotate-back after the step); 0.55 m the lidar's
        # blind sphere (refs/sensors.md) — the strip is map memory, so the person looks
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
        # EVERY CELL THE STRIP CROSSES, TO THE EXACT ENDPOINT: the
        # samples are body y = 0, each cell edge the strip crosses, and the endpoint itself. A
        # fixed 0.05 m grid from 0 toward dy stopped one cell short of a rightward endpoint
        # (−0.12 m sampled to −0.10: the cell holding −0.12 was never read, and an occupied
        # cell there passed as 0.36 m of clearance where the endpoint had 0.32) and, rounding
        # the count, overshot a leftward one into a cell the strip never reaches. Indexed as
        # corridor_clearance indexes the walk's line (global_route.py): an edge sample sits ON
        # a cell boundary (the half is a whole number of cells), and a bare truncation lands
        # 2.15/0.05 = 42.999… one cell short of the obstacle at 0.15 m — the 1e-6 nudge puts a boundary sample in the upper cell,
        # deterministically; the clip keeps it in the grid; a cell is read once (the endpoint
        # shares the last edge's cell, or has its own)
        res, span = float(grid.res), abs(dy)
        edges = [i * res for i in range(1, int(math.floor(span / res + 1e-9)) + 1)]
        if not edges or span - edges[-1] > 1e-9:
            edges.append(span)
        n = grid.n
        i0 = min(max(int(grid.half / grid.res + 1e-6), 0), n - 1)      # x = 0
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
        # an obstacle-free window is the EDT's 1e3 sentinel (occupancy._edt: finite, not inf):
        # the map can only vouch for the window it rendered, so the card and the record say
        # 'clear 2.00 m', never a kilometre
        min_clear = min(float(clear[j]), float(grid.half))
        if min_clear < AGENT_RADIUS_M:
            word = "LEFT" if dy > 0 else "RIGHT"
            return min_clear, n_unknown, (
                f"the strip to your {word} is blocked in the map: {min_clear:.2f} m of clearance "
                f"at {abs(ys[j]):.2f} m (the robot needs {AGENT_RADIUS_M:.2f} m)")
        return min_clear, n_unknown, ""

    # ---- the campaign: goto's and walk's walk ---------------------------------
    #: One walk's ceiling — a bound on a runaway campaign, not a distance
    #: policy (arrive/no-progress/abandon all end it sooner).
    CAMPAIGN_MAX_S = 240.0
    #: The corridor slice of one leg: each card approves one leg of at most this
    #: length. The person's check every 2 m is the walk's safety, not a speed knob; the
    #: drive walks the leg in <= 2 m chunks, each re-planned from the SLAM pose, and
    #: HALT is live throughout.
    CAMPAIGN_LEG_M_AGENT = 2.0
    nav_port: int | None = None
    _campaign_stop = None       # threading.Event of the ACTIVE campaign

    def _stop_campaign(self, why: str) -> None:
        ev = self._campaign_stop
        if ev is not None and not ev.is_set():
            # the WHY used to go only to the log — the loop exited via the
            # bare event and reported "superseded", so a human pressing
            # HALT read back to the operator as an unrelated command
            # taking the drive. It does now, verbatim — ON THE EVENT
            # ITSELF: a shared instance slot let a dying superseded loop
            # consume the ACTIVE campaign's halt reason, reviving the
            # exact "superseded" disguise this exists to remove.
            ev.why = why
            ev.set()
            log.warning("campaign stopped: %s", why)

    #: Thor-side external-traffic deadman: while a campaign
    #: walks, silence from every OPERATOR-SIDE caller for this many
    #: seconds means the operator link is gone: halt everything. Fed ONLY by
    #: requests carrying the LINK_MARK marker (the viewer's browser-driven
    #: relays on any socket, the watchdog's polls) — Thor-local pollers and
    #: the campaign's own loopback REQs carry no mark and feed nothing, so
    #: a walk cannot keep itself alive and a Thor-side poll loop cannot
    #: keep a dead link looking live.
    #: 0 disables (the sim default); the real stack passes --ext-deadman-s.
    #: one value per facade process — the frame identity for anchors
    _boot_id: str = ""

    EXT_DEADMAN_S = 0.0
    _ext_last_req = 0.0

    def _ext_deadman_tripped(self) -> bool:
        return (self.EXT_DEADMAN_S > 0
                and time.monotonic() - self._ext_last_req > self.EXT_DEADMAN_S)

    #: in-flight listen (the relay is async so the REP loop stays free)
    _listen: dict = {}
    _auth_token: str | None = None   # set by main() from --auth-token-file

    #: seconds a lane assertion stays valid without being re-asserted (the device server
    #: re-asserts every 30 s; if it dies, the beacon goes silent and the arm and jaw cards are
    #: refused)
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

    # ---- stage chains and jaw cards -------------------------------------------
    #
    # nav_upper_body(stages) turns ONE agent call into one card per stage on ONE slot t, the
    # way a walk raises one card per leg: after an arm stage the drive KEEPS the final pose
    # for a bounded window while the next card waits, so a reach, a close and a lift are
    # three human GOs with no thinking time inside the hold. The chain's full stages (rows,
    # previews) live in the private store below, not on the record: 5×64×18 floats would
    # ride every 1 Hz poll and every /nav/proposal write. The record carries the CURRENT
    # stage (rows/hold/preview mirror it) plus light stage fields of its own — never
    # leg/leg_pending, which nav_campaign_go approves unchecked and the deck labels
    # 'WALK leg k' — so a stage-less card's record stays byte-identical to a plain arm card's.
    #: {t, stages, hold, summary} of the chain whose card holds the slot, keyed by t: a runner
    #: reads it only for the card whose t matches. None between chains; lazy (__new__ facades).
    _chain: dict | None = None
    #: stages per chain: an open, a pre-grasp, a slide in, a close, a lift, a carry home — the
    #: open is the chain's own first card (the jaws rest nearly closed)
    STAGE_MAX = 6
    #: the join belt between consecutive ARM stages (= the drive's UB_START_TOL, which gates a
    #: splice over the kept pose); the device checks 0.02 rad before it proposes
    STAGE_JOIN_TOL_RAD = 0.3
    #: the keep the facade ASKS for after every arm stage but the last; the drive clamps it to
    #: its own cap (UB_KEEP_MAX_S) and echoes what it granted — the card's countdown reads the
    #: drive's keep_left_s, never this number
    STAGE_KEEP_S = 30.0  # 15 s let two cards expire under a lagging deck; drive cap 30
    #: the watcher's backstop past the drive's own keep end before the waiting card is denied
    KEEP_EXPIRY_GRACE_S = 2.0
    #: how long a gripper stage may take to settle: the whole stroke at ~14 mm/s plus the
    #: service's per-direction deadline
    GRIP_WAIT_S = 12.0
    GRIPPER_SIDES = ("right", "left")   # both YAM grippers
    #: open/close ride the drive's token-gated `gripper` verb; release is its tokenless
    #: `gripper_release` — the drive's verb set has no 'release'
    GRIPPER_ACTIONS = ("open", "close", "release")
    #: the service's states while the jaws move — a gripper stage has not settled in any
    GRIP_MOTION_STATES = ("HOMING", "CALIBRATING", "MOVING", "GRASPING", "RELEASING")
    #: where each jaw action leaves the jaws when it went through — the outcomes, by action: a
    #: close stalls on the object (HOLDING) or on nothing (EMPTY), open and release end READY.
    #: A stage that SETTLED anywhere else after the service took its command is a stop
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
            raw = st.get("action")          # a jaw stage is naturally called by its action
        name = " ".join(str(raw or "").split())[:24]   # the card's word: REACH 1/3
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
            # the drive seeds the next play from the KEPT pose and slews at UB_MAX_RATE: a
            # join outside the belt would snap the arm with the object in the jaws, and the
            # drive's own row-0 gate refuses it after the previous stage already played
            devs = [abs(float(b) - float(a))
                    for a, b in zip(prev["rows"][-1][1:], nxt["rows"][0][1:])]
            j = max(range(len(devs)), key=devs.__getitem__)
            if devs[j] > self.STAGE_JOIN_TOL_RAD:
                return {"status": "error",
                        "message": (f"stage {nxt['k']} ({nxt['name']}) must start where stage "
                                    f"{prev['k']} ({prev['name']}) ends: joint {j} is "
                                    f"{devs[j]:.2f} rad off (belt {self.STAGE_JOIN_TOL_RAD} rad)")}
        # the tool's hold rides the wire on the last arm stage, and only when the chain ENDS on
        # it: a chain that ends on the jaws (a present, then a release) ends its keep through
        # upper_body_release, which parks nothing — the arms relax after a hand-off — so a hold
        # there could never take effect, and the wire, the record and the card ('hold the final
        # pose') must not claim one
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
            # the link's own words for a service that never spoke or fell silent (STALE_S)
            return {"status": "error",
                    "message": (f"the {side} gripper service is not answering (no fresh "
                                "telemetry): the person starts it (just "
                                "groot-gripper-service motion)")}
        if state == "FAULT":
            fault = g.get("fault") or g.get("reason") or "latched until a person resets it"
            return {"status": "error",
                    "message": f"{side} gripper FAULT: {fault} — a person resets it, then homes"}
        if action != "release" and not g.get("homed"):
            # the angle is tracked only while enabled: home after every enable
            return {"status": "error",
                    "message": (f"the {side} gripper is not homed — the person homes it each "
                                "session (just groot-gripper home)")}
        if action == "close" and state == "HOLDING":
            return {"status": "error", "message": "already holding — release first"}
        text = self._stage_text({"kind": "gripper", "action": action, **nums})
        # 'CLOSE at 0.50 Nm (expect ~36 mm)', 'OPEN to 80 mm', 'RELEASE — open fully'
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

    # ---- the stage runner and its watcher -------------------------------------
    #
    # nav_leg's GO on an arm, jaw or sidestep card runs ONE stage through _run_stage and hands
    # it to _watch_stage, which either raises the next stage's card on the same t or stamps the
    # chain's end. The stage-less arm card is a chain of one and keeps its texts
    # verbatim; the standalone jaw card (nav_gripper) is a one-stage chain synthesized from its
    # own record; a chain's stages come from the private store.
    #: the words of a card's GO and DISMISS texts by src: what the pending proposal IS, the
    #: motion's name in the GO reply, the adjective in 'the … proposal changed before GO'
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
        # a stage number is an INTEGRAL number and t_stage a finite one (int() would read 2.7
        # as stage 2 and True as stage 1, both a 'match'); a bool, a fraction, a
        # word or a non-number is unreadable — never a match, named '?'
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
            # equality on a wall-clock stamp that rode JSON to the deck and back (both sides
            # print the shortest round-trip repr, so it comes back the same double)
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
        # THE KEEP THIS STAGE WORKS UNDER: the most recent arm stage before it in the chain
        # (none for a stage-less card, a standalone jaw card, a chain's first arm stage or a
        # chain that begins with the jaws). It must STILL be keeping at this GO — the card said
        # 'GO before it relaxes'. The waiting watcher denies the card when the keep ends, but
        # only on its next poll; a GO landing in that window (the deck's countdown is the
        # drive's keep_left_s aged on the browser's clock, up to a status poll old)
        # reads 'proposed' and passes
        # nav_leg's atom. An arm stage would then play from SONIC's relaxed idle; a jaw stage
        # would close (or open) on an arm SONIC is relaxing — the object grasped or dropped on
        # a moving arm. The belt is the same for both (the drive's `over` closes the round
        # trip for the arm stages; the gripper verb has no such field).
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
                # the drive not answering is NOT the keep gone: denied with the drive's word,
                # as a lost reply at the submit is — never as 'keep_expired' (the keep may
                # well be running; the reason must not say it ended)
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
            # `over` names the kept job this stage splices over: the drive refuses the motion
            # unless that job is STILL keeping, under its own lock (the check above is a belt
            # across two processes — a keep expiring in the round
            # trip would have played the lift as a fresh job from relaxed arms), and the tag
            # names the chain: a stale submit never splices over
            # another chain's arm kept under the same stage name and number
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
        # when the drive answered: what a jaw stage's watcher dates the telemetry against
        # (_watch_jaws). A release rides no last_command — the drive fires it in the background
        # at its reply — so its time is the facade's own clock: the facade, the drive and the
        # gripper service all run on the Thor, so it and the frames' t_wall read the same wall
        # clock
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
        # the watcher carries this GO's halt epoch: the next card is raised only under it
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
        t_seen = None   # the facade's clock at the first poll that showed OUR last_command judged
        t_ack = None    # a release: the wall time the service acknowledged OUR fire
        seen_since_ack = False
        while time.time() - t0 < self.GRIP_WAIT_S:
            g = self._grip_snap(side)
            t_poll = time.time()    # whatever the drive relayed in `g` happened before this
            if g:
                state = str(g.get("state") or "")
                if state0 is None:
                    state0, frozen0 = state, bool(g.get("frozen"))
                moving = state in self.GRIP_MOTION_STATES
                seen_motion = seen_motion or moving
                if action == "release":
                    # a hold still HOLDING but frozen SINCE the first poll: a stop came before
                    # the tap ran (the service supersedes it by its seq) — settled, a stop. A
                    # freeze the first poll already showed is older than the tap: the release
                    # (which unfreezes) has not run yet, so wait for what it does
                    froze = bool(g.get("frozen")) and not frozen0
                    after_tap = seen_motion or self._jaws_postdate(g, t_cmd)
                    if not moving and after_tap and (state in ("FROZEN", "FAULT") or froze):
                        return g, None, None
                    lf = g.get("last_fire") or {}
                    if (t_ack is None and lf.get("action") == "release"
                            and (seq is None or lf.get("seq") == seq)):
                        t_ack = self._num(lf.get("t_ack"))
                    if t_ack is not None:
                        # a motion state is 'seen since the ack' only off a frame that POSTDATES
                        # it: the poll that first shows t_ack may still carry
                        # a frame published before it — jaws already moving under an operator's
                        # verb when the service acknowledged the release — and, counted, the
                        # next non-moving frame (that verb's HOLDING, stamped within
                        # JAW_POSTDATE_S of the ack, the release not applied yet) was judged the
                        # settle one frame early: a 'stop' over a release that then opened them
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
                        # last_command.t is the link's QUEUE time (the put, link.py submit()),
                        # not the reply's: a command that waited in the link's worker queue — an
                        # operator's verb ahead of it, a previous one waiting out its 2 s
                        # SUBMIT_TIMEOUT_S, the service blocked in an enable — has PRE-command
                        # frames stamped well past t + JAW_POSTDATE_S, and a poll landing in the
                        # ≤20 ms between the reply and the next publish judged the close off
                        # one. The reply precedes the first poll that showed it, so the frames
                        # are dated against the later of the two stamps — at no cost: the
                        # satisfying frame is the next poll's either way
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
                # a plain arm card: a chain of one, its texts verbatim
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
                # a service that fell silent after the accept: its last frame stands, never
                # postdating the command, so the watcher rightly never settles — but the text
                # named only the last state, the same words as slow jaws ('did not settle within
                # 2 s (READY)' off a snapshot reading stale True); the remedy is nav_gripper's own
                # pre-check text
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
                # a deck STOP or the drive's halt tier landed after the service accepted the
                # command (last_command stays 'ok'; the jaws freeze damped), or a FAULT latched:
                # a stop, not an outcome — the device maps done_arrived to 'ARRIVED: …', so a
                # halted close would have read as a success to the agent (a standalone close
                # stopped 0.25 s in would end done_arrived 'FROZEN right — halt:
                # the motion was stopped', chain B's stopped release the same and still sent
                # upper_body_release; a close ended OFF by the kill tier read 'ARRIVED: OFF
                # right at no width (kill)' — see _jaws_stopped). No chain-end release here:
                # the stop ended the keep
                self._stamp_stage(t_slot, k, "done_stopped", outcome=(
                    f"{label}: {stopped}" + ("; the chain ended" if chain else "")))
                return
            outcome = self._grip_line(g)
        if k < n:
            self._raise_next(t_slot, k, outcome, seq0)
            return
        if chain and st["kind"] == "gripper":
            # only while the slot still is this card: a newer card that already played with
            # hold=True during the jaws' settle time would otherwise have its parked hold
            # un-parked by a release that is not its own
            with self._go_lock:
                if self._stage_slot(t_slot, k) is None:
                    return
            # `over` NAMES THE KEEP THIS RELEASE ENDS: the slot check above and the RPC are two
            # steps, and a newer card's arm job that reached its keep in between had that keep
            # ended by the unconditional release, its card still approved. The drive ends a
            # keep only if a keeping job carries the tag of the arm stage the jaws worked under
            # (else released False and nothing is touched) — and the tag names THIS chain. A
            # chain with no arm stage before its jaws has no keep of its own to end: nothing is
            # sent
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
        # the arm whose pose the next card waits under: the most recent arm stage before it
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
            # a drive that did not answer: no countdown to show, the backstop still bounds it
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
                # THE HALT'S AUTHORITY, NOT A CARD SAYING 'GO BEFORE IT RELAXES': a halt landing
                # between this watcher's drive read and now saw the card 'approved' and denied
                # nothing, while its stop ended the keep; raised, the card would take a GO
                # (nav_leg reads the epoch AFTER the bump, so the gate passes) and run the next
                # stage on a drive the halt stopped — a gripper stage closing the jaws on a
                # relaxed arm. Denied here as the halt's atom denies a waiting card; the flip
                # below never happens under a moved epoch.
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
            return (f"keep window expired ({kept_s:.0f} s) — the arm relaxed to SONIC's idle; "
                    f"the chain ended at {label}{jaw}")
        return (f"the arm's keep ended ({ended}) — the arm relaxed to SONIC's idle; "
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
            # the halt's own drive stop may have preceded this submission —
            # stop again, after it, so the leg that slipped in is killed too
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
        # the record the operator's next tool reply reads (the decoration):
        # a halt BETWEEN operator calls must not be discoverable only by
        # noticing the robot stopped moving. Never OVERWRITE a fresh
        # record with a different why: the agent's own
        # "device halt()" landing 2 s after a human's deck HALT replaced
        # it, and the own-verb filter then swallowed the human's press
        # forever.
        prev = getattr(self, "_last_halt", None)
        if not (isinstance(prev, dict)
                and time.time() - float(prev.get("t", 0)) < 5.0
                and prev.get("why") != str(why)[:160]):
            self._last_halt = {"t": time.time(), "why": str(why)[:160]}
        # THE PHYSICAL STOP FIRST, BEFORE ANY LOCK: a stop
        # is idempotent and must never wait on a lock another thread holds
        # across I/O. The second stop after the lock section orders after
        # any leg whose submission was already in flight.
        dr0 = self.drive.call("stop")
        did.append("drive_stop" if (dr0 or {}).get("status") == "ok"
                   else "drive_stop_error")
        # under the GO lock: the state flip + campaign stop must be atomic
        # against a concurrent nav_campaign_go (the deck's GO arrives on the
        # nav thread), or a walk starts right AFTER this halt finishes
        with self._go_lock:
            self._halt_seq += 1
            self._stop_campaign(why)
            # THE AUTHORITY FLIP IS ONE ATOM: the nav thread
            # dispatches nav_campaign_go beside the agent socket's thread, so a
            # halt whose campaign-stop and proposal-deny were separate
            # steps raced its check-then-approve — GO could land between
            # them and a walk started milliseconds AFTER the halt
            # finished. Under the shared lock, either GO completed first
            # (its new stop event is what _stop_campaign sets) or this
            # deny lands first (GO then reads 'denied' inside the same
            # lock and refuses). The physical stops (fsm/drive) stay
            # outside: idempotent de-escalations must not wait on a lock.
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
            except Exception:  # noqa: BLE001 — a stop must never half-fail
                log.warning("halt: fsm abandon failed", exc_info=True)
        rk = getattr(self, "_route_keeper", None)
        if rk is not None:
            rk.clear()
            did.append("route")
        dr = self.drive.call("stop")          # again: after the lock section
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
        agent_pts = None                        # the agent's own line (walk)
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
        wx, wy = flu_xy(wx, wy)                 # agent/map frame -> FLU
        # THE EFFORT KNOBS: the agent may DECIDE effort — how close counts as
        # arrived, how long to keep trying — inside HUMAN-FIXED safety
        # bounds it can never touch. arrival_m may only LOOSEN (the 0.35
        # floor is a collision property: closer means nearer whatever
        # stopped the plan; a robot stalled 0.63 m out in a narrow aisle
        # needs exactly this knob); timeout_s may only SHORTEN
        # (CAMPAIGN_MAX_S is the human's unattended-walk exposure
        # ceiling). Clamped HERE, facade-side, never trusted from the
        # wire; the clamped values ride the proposal so the deck and the
        # bag see what was actually granted.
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
        # the FLOOR, deliberately NOT the requested ring: this
        # fast path answers before any proposal exists, so a loosened
        # ring here would declare "arrived" with no approver and no bag
        # record of the ring used. Inside [floor, ring) the walk is still
        # PROPOSED — it arrives immediately after GO, with the granted
        # ring on the proposal where the approver and the bag can see it.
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
            raw_line = [(px, -py)] + list(agent_pts)          # the robot's own spot first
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
                        continue                       # the robot's own body in the map
                    if c < ROBOT_R_M:
                        # which of the agent's segments holds the point
                        acc, seg = 0.0, 0
                        for k, (a, b) in enumerate(zip(raw_line, raw_line[1:])):
                            acc += math.hypot(b[0] - a[0], b[1] - a[1])
                            if acc + 1e-6 >= s_acc:
                                seg = k
                                break
                        # ADVISORY, not a refusal: the stored map
                        # keeps whoever stood in the aisle a minute ago as a wall (no decay), and
                        # it refused the agent's first walk over floor two fresh scans showed
                        # clear. The person sees the disagreement on the card; the LIVE lidar
                        # decides below and again at every chunk
                        map_warn = (f"stored map: an obstacle {c:.2f} m from your line at map "
                                    f"({qx:.2f}, {qy:.2f}), segment {seg} — the live scan "
                                    "disagrees or it is stale; execution checks live")
                        break
            # THE LIVE CHECK: the first metres of the line through the same chunk checker the
            # drive will face, in the body frame of the pose the robot has now (the lidar's
            # reach is ~3.5 m; beyond that only the stored map speaks, above)
            live_note = ""
            fl = [(q[0], -q[1]) for q in dense]                     # raw -> FLU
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
                    # nothing safe at all, or less than a first leg of it: refuse. A truncation
                    # farther out is what every goto chunk lives with — the legs re-plan there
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
                # the operator approves a CONTINUOUS walk — show
                # them the corridor. Pixel legs push their local plan to the
                # SAFETY PLAN panel; campaigns pushed nothing until GO, so the
                # green line was missing exactly while the human had to decide
                # (0 of 4 campaign proposals had a frame in one recorded session).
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
        # the corridor for the card's preview: plan_route ran in the raw grid frame,
        # which IS the agent's map frame — thinned to <= 40 points, drawn by the deck over the BEV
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
            # the GRANTED effort knobs — post-clamp, so the approver and
            # the bag see what will actually run, not what was asked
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

    #: A leg that ends within this of a goal whose cell the map calls an
    #: obstacle has reached the thing itself: route remainder to a
    #: point INSIDE an object is not distance still to walk.
    BESIDE_M = 1.7
    #: a final turn to face the goal is worth doing above this bearing error
    FACE_MIN_DEG = 15.0
    #: a CAMPAIGN counts as beside its goal a little farther out than a leg:
    #: its legs are re-planned from the global corridor, which snaps the goal
    #: off the object and can route around it
    CAMPAIGN_BESIDE_M = 2.0
    #: every leg after the first is its own card; a leg waits this long for the
    #: person's GO before the walk ends
    LEG_GO_WAIT_S = 120.0
    #: a tight run longer than this along the corridor is a narrow PASSAGE (a cubicle aisle),
    #: not a doorway: a leg may end inside it. Waypoints sit ~0.6 m apart, so a real
    #: doorway — a jamb pair — spans one or two of them, and a leg never ends inside one.
    DOOR_MAX_RUN_M = 1.5
    #: `walk`: the agent's own corridor — 2..12 map-frame points, 0.3..6 m apart, 12 m in
    #: all, starting within WALK_START_M of the robot; densified to 0.6 m and checked against the
    #: same route mask plan_route uses (a point closer than the robot's radius to a known obstacle
    #: refuses the proposal, the segment named)
    WALK_MAX_POINTS = 12
    WALK_MAX_M = 12.0
    WALK_MAX_STEP_M = 6.0
    WALK_MIN_STEP_M = 0.3
    WALK_START_M = 1.5
    #: how much of the agent's line the LIVE lidar check covers at proposal time (its reach), and
    #: how much of it must be clear before the first obstacle for the proposal to stand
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
            gi = int((goal_w[0] + ghalf) / gres + 1e-6)          # FLU -> raw: x same
            gj = int((-goal_w[1] + ghalf) / gres + 1e-6)         # y negated
            if not (0 <= gi < hits.shape[0] and 0 <= gj < hits.shape[1]):
                return False
            # the goal's OWN cell: the click landed ON the thing. A 3x3 test
            # caught floor clicks 10 cm from a wall — the remainder
            # there is walkable floor and the old text is the right one.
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
            while time.time() - t0 < 2.0:                    # arm
                st = self.drive.state()
                if st.get("status") == "ok" and st.get("job_active"):
                    break
                time.sleep(0.1)
            while time.time() - t0 < 10.0:                   # settle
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
            fx, fy = float(w[0]), -float(w[1])          # raw -> FLU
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

    #: serializes GO against HALT: the nav, agent and probe sockets each run
    #: on their own thread, so a GO's check-then-approve can race a
    #: human HALT — a campaign could start walking milliseconds AFTER
    #: _halt_everything finished. HALT flips the proposal state
    #: under this lock; GO re-reads it under the same lock.
    _go_lock = threading.Lock()
    #: THE HALT EPOCH. Bumped under _go_lock by every halt;
    #: a leg captures it before it waits/plans and refuses to SUBMIT motion
    #: if it moved — the three-thread facade let an agent-socket nav_halt
    #: land between a nav-thread leg's planning and its follow_path, so a
    #: chunk of motion started after the stop verb.
    _halt_seq: int = 0
    _fsm_lock = threading.Lock()

    def nav_campaign_go(self, params: dict) -> dict:
        """Operator GO on a campaign proposal: approve it and start the walk."""
        with self._go_lock:
            prop = self._pixel_proposal
            if prop.get("leg_pending") and prop.get("state") == "proposed":
                # GO on a leg card of the RUNNING campaign — approve the leg; the
                # runner waiting in _await_leg_go sees it. No second runner.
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
                                    # provenance for the bag: 'deck_human',
                                    # 'auto', or the honest default —
                                    # 'agent_socket' marks an ungated
                                    # caller.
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
                # stamp ONLY the proposal this runner was approved for: a
                # superseded old walk's terminal state used to overwrite
                # whatever NEWER proposal occupied the slot —
                # the `is stop_evt` guard below existed for the event,
                # never the slot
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
                "leg_target": [round(leg_w[0], 2), round(-leg_w[1], 2)],   # agent frame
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
        # where the walk STARTED: "it stalled short of the goal" and "it
        # never moved" are different failures needing different human
        # responses, and the old message asserted causes for both.
        # Captured LAZILY from the loop's own first pose read — taking
        # an extra one here consumes a pose the loop is metering on.
        _sx = _sy = None
        last_xy = None
        stalled = 0
        # PROGRESS GUARD: the global corridor was right, but at the elevator
        # every LOCAL leg plan began by backing out of a locally blocked
        # spot, the executor walked those stubs, and four legs later the
        # robot was 7.4 m along and 0.6 m FARTHER from the goal until the
        # human pressed HALT. A campaign that loses ground on two consecutive
        # legs is walking away from its own corridor: stop and say so, rather
        # than wander.
        best_remaining = None
        losing = 0
        leg_no = 0
        corr_idx = 0                       # how far along the agent's corridor
        # the halt epoch this walk runs under: the final face-the-goal turn
        # submits through it, so a HALT that lands first drops the turn
        seq0 = int(self._halt_seq)
        while not stop_evt.is_set():
            if self._ext_deadman_tripped():
                self._halt_everything("operator link lost — no deck/agent "
                                      f"traffic for {self.EXT_DEADMAN_S:.0f} s")
                return "done_stopped", "operator link lost (deadman)"
            if time.monotonic() - t0 > min(timeout_s or self.CAMPAIGN_MAX_S,
                                            self.CAMPAIGN_MAX_S):
                # min() again on purpose: the clamp lives in nav_campaign,
                # but the loop must not TRUST that every caller went
                # through it — CAMPAIGN_MAX_S is a safety ceiling, and a
                # ceiling with one honest door is still a ceiling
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
            # BESIDE THE OBJECT (the same rule as for legs): the
            # goal's own cell holds a thing — the person the robot was sent
            # back to, standing where it had started — and the robot is as
            # close as that thing allows. Re-planning here routes AROUND the
            # obstacle (a 5.8 m corridor for a 1.7 m remainder)
            # and the robot walks away from the person it has reached.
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
                        # SAY WHAT HAPPENED, not a list of guesses.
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
                # walk: the agent drew the corridor; the platform slices and checks it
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
                    # the leg ends CAMPAIGN_LEG_M_AGENT along the corridor, never inside a
                    # doorway; a narrow passage longer than DOOR_MAX_RUN_M is walked like any
                    # corridor (the agent tucks its own arms for a real doorway)
                    lx, ly = leg_target_clear(gr["waypoints"],
                                              gr.get("clearance_m"),
                                              self.CAMPAIGN_LEG_M_AGENT,
                                              max_run_m=self.DOOR_MAX_RUN_M)
                    leg_w = (lx, -ly)
                elif remaining > 7.0:
                    return "done_stopped", "lost the global route"
            leg_no += 1
            if leg_no > 1:
                # the campaign GO approved the first leg; every later leg is its own card, so a
                # long goal is a chain of 2 m approvals rather than one blanket GO. The
                # person's deliberation is not the robot's walking: the wait is credited back
                # to the budget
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
                    # the outer check alone let a leg overrun the budget
                    # by up to a whole leg (~4 m of walking past the
                    # human's exposure ceiling) — the clock binds where
                    # the walking happens
                    return "done_stopped", "campaign time limit reached"
                if self._ext_deadman_tripped():
                    # checked in the tick sub-loop too: a leg can walk ~4 m
                    # between outer iterations, and the halt must cut it.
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
                    # The FSM keeps its goal after arriving (a later tick answers
                    # "already arrived"), so a loop that waited for the goal to
                    # clear spun until the time limit. The leg is done: when the
                    # leg's target WAS the campaign goal, so is the walk — the
                    # FSM's "close enough" (no_replan_m) is the judgment that
                    # stops a sliver being re-planned into a stub.
                    if leg_w == (gx, gy):
                        return "done_arrived", ("at the goal coordinate. Confirm "
                                                "the target with your EYES "
                                                "(pano or observe); a sighting is "
                                                "ranged to ~±1 m.")
                    break                     # leg done — plan the next
                if not fsm.get("goal"):
                    # the FSM reports its last transition as `last` (to_dict);
                    # `history` was a fixture shape it never emitted, so every
                    # abandonment used to fall through to "leg done"
                    last = str(fsm.get("last") or "")
                    if not last:
                        hist = fsm.get("history") or []
                        last = str(hist[-1]) if hist else ""
                    if "no progress" in last:
                        return "done_stopped", "no progress — blocked"
                    if "abandon" in last and "arriv" not in last:
                        return "done_stopped", f"abandoned ({last[:80]})"
                    break                     # leg done — replan the next
                time.sleep(0.3)
        why = getattr(stop_evt, "why", None)
        return "done_stopped", (f"stopped: {why}" if why else
                                "superseded — a newer command took the drive")

    SLAM_MAP_FRESH_S = 8.0  # wire publishes every ~2 s

    # Floor calibration is session state: a movable neck invalidates yesterday's
    # extrinsic. The worker never commands motion and never blocks HALT's socket.
    _lidar_floor_lock = threading.RLock()
    _lidar_floor_revision = 0
    _lidar_floor_active = False
    #: a floor calibration change clears the terrain map but KEEPS the obstacle memory within
    #: this of the robot (terrain_map.clear(keep_near=...)): the sensor's blind disk
    #: (rho_blind, capped at 1.5 m in the map) can never be re-observed from where it stands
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
                # An old snapshot can reach a consumer after a newer one.
                # Only the tap's ordered ingress can identify timestamp resets.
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
        # Re-check if an accepted solve replaced the old one while the map
        # lock was being acquired; never pair new values with an old revision.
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
            # a drive job or a campaign running on geometry that no longer exists is stopped
            # through the one stop verb; an apply is gated on no motion and skips this. A
            # state the drive could not give (a timeout, an error, an exception) is NOT idle:
            # unknown motion is stopped like known motion
            try:
                st = self.drive.state() or {}
            except Exception as exc:  # noqa: BLE001 — the stop goes out anyway
                st = {"status": "error", "message": str(exc)}
            unknown = st.get("status") != "ok"
            if unknown or st.get("job_active") or getattr(self, "_campaign_stop", None) is not None:
                try:
                    self._halt_everything("LiDAR floor calibration lost")
                except Exception as exc:  # noqa: BLE001 — never let the stop raise past the loss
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
                    return  # another thread has already replaced this geometry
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
        # the geometry that justified a motion in flight is gone: stop it — retiring plans and
        # denying cards never reached a drive job already running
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
                        # Bounded work/memory. Copy because the tap owns the source buffer.
                        stride = max(1, math.ceil(len(pts) / 12000))
                        last_meta = dict(meta)
                        sample_meta = dict(meta)
                        if not sample_meta.get("rpy"):
                            # the SLAM lane publishes no attitude (ros_zmq_bridge): without one
                            # the fit took the body as level and a steady lean became part of
                            # the MOUNT. The drive's fused IMU
                            # attitude at this sweep is the same quantity the stream carries
                            # when it does (lowstate), checked stationary by _floor_stationary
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

            # the stream's own meta names the source (bool(rpy) is part of its identity)
            self._apply_floor_alignment(result, last_meta, validate=validate_commit)
        except Exception as exc:  # worker failure must be visible, never a silent thread death
            log.warning("floor alignment refused: %s", exc)
            with self._lidar_floor_lock:
                self._floor_status_data()
                self._lidar_floor.update(state="failed", message=str(exc))
        finally:
            with self._lidar_floor_lock:
                self._lidar_floor_active = False

    def _apply_floor_alignment(self, result: dict, meta: dict, *, validate=None) -> None:
        # The live-map writer checks the revision under this same map lock.
        # A cloud computed with the old extrinsic cannot repopulate a cleared map.
        lock = self._tmap_lock
        if lock is not None and not lock.acquire(timeout=self._tmap_lock_timeout):
            raise ValueError("Terrain map is busy; calibration was not applied. Retry.")
        try:
            # Waiting for the map lock may have taken seconds. Re-check the
            # physical gate after that wait, immediately before committing.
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
                # Preserve the existing near-field clearance assumption, fixed
                # at the original mount geometry. A larger new blind zone must
                # never certify a larger disk of clear floor.
                tmap.stood_radius_m = min(1.5, max(0.0,
                    (self.SENSOR_H - tmap.min_obstacle)
                    / math.tan(math.radians(-self.FOV_MIN_DEG))))
            tmap.sensor_height, tmap.fov_min_deg, tmap.fov_max_deg = height, lo, hi
            tmap.decay_after_s = self.MEM_DECAY_S

    # --- lidar feasibility ----------------------------
    #: A sweep older than this is not evidence about where the robot is now.
    #: Mirrors the drive server's odom freshness window.
    CLOUD_MAX_AGE_S = 0.5
    #: Below this many raw returns the sensor is not working, and an empty
    #: obstacle set would read as "lane clear". Collapsing the coverage test for
    #: a 360 deg sensor makes the checker fail OPEN, so this gate is the thing
    #: standing between a dead lidar and a confident `clear`.
    MIN_RAW_RETURNS = 1000
    #: The cloud is already voxel-filtered with min_pts, so a surviving point is
    #: not speckle; 2 keeps SysNav's pointPerPathThre spirit without double-
    #: counting the rejection we already did.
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
            covered_headings=[0.0], hfov_rad=2 * math.pi,   # 360 deg: no-op
            agent_radius=float(params.get("agent_radius", AGENT_RADIUS_M)),
            max_range=op.max_range, block_min=self.CHECK_BLOCK_MIN)
        # Grid + EDT alongside the corridor test. Two independent answers on
        # the same cloud: the grid adds a clearance MARGIN and an explicit
        # UNKNOWN state (shadow behind a surface, and past max_range), neither
        # of which a point-cloud corridor query can express. Reported together
        # on purpose — a disagreement is the signal worth having while a safety
        # component is being swapped, and both cost ~1 ms.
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

        xy = pts.require(frames.BODY)      # raises if someone hands us LIDAR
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
            return wps, info                      # unchanged: no authority
        meta, pts, age = got
        if age > self.CLOUD_MAX_AGE_S or len(pts) < self.MIN_RAW_RETURNS:
            info["decision"] = "unusable"
            info["reason"] = (f"cloud {age:.2f}s old" if age > self.CLOUD_MAX_AGE_S
                              else f"only {len(pts)} returns")
            return [], info                       # fail CLOSED: send nothing

        cloud = self._obstacle_cloud(meta, pts)
        self._last_cloud = cloud          # for the height plane in _publish_plan

        # Register the cloud with the waypoints' frame. No anchor means the
        # drive server re-bases to the accept-time pose, i.e. the waypoints ARE
        # in the current body frame and the cloud already matches — so the
        # waypoints' frame IS the cloud's frame, and that is the name we check
        # against below rather than a literal.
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
            # An UNDATED anchor is the pose at reply time, not at the frame, so
            # the transform above is built on a pose we know to be wrong by an
            # unknown amount. Good enough to check against; not good enough to
            # let an optimiser steer from.
            registered = bool(anchor_dated)
        info["registered"] = registered
        info["frame"] = wp_frame

        # THE SEAM. This is where obstacle points meet a trajectory, and where
        # every frame bug on this lane has landed. require() makes a mismatch an
        # exception naming both frames instead of a metre-scale silent error.
        #
        # PREFER THE REMEMBERED MAP OVER THE LATEST SWEEP. Until now this built
        # the grid from the current cloud alone, which gave the CHECKER exactly
        # the blindness LocalTerrainMap exists to fix: with the Mid-360 covering
        # -52..+13 deg, an obstacle drops out of the cone as the robot closes on
        # it, so the thing the robot is about to walk into is the thing missing
        # from the grid that gates the motion.
        #
        # Cells are world-anchored, so the map renders directly INTO the
        # waypoints' frame — asking for the grid at the anchor pose is the same
        # transform _cloud_to_anchor performs, done once on cells instead of per
        # point, and it cannot leave the obstacles and the waypoints disagreeing
        # about which frame they are in.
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
            # Live plan disabled, dead, or stale. Fail to the previous
            # behaviour rather than to an empty grid, which would read as
            # "all clear".
            grid = build_occupancy(pts_f.require(wp_frame), res=0.05, half=3.5)
            info["grid_source"] = "sweep"
        else:
            info["grid_source"] = "memory"
        info["grid"] = grid
        poses = np.asarray([[float(w[0]), float(w[1]),
                             float(w[2]) if len(w) > 2 else 0.0] for w in wps])

        # ANNEALED FROM WHERE THE ROBOT STANDS (occupancy.check_path). The
        # planner's escape relaxation and this check must speak the same rule
        # or the plan is vetoed by its own verifier: A* says planned and this
        # says blocked, again and again, while the robot stands 0.2 m from a
        # wall, frozen. here = the grid's clearance
        # at the chunk's own origin, which is where the robot is.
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

            # SMOOTH, THEN RE-VERIFY. A repaired path still turns like a
            # polyline — measured 44 deg at its sharpest — and a humanoid takes
            # a corner like that by stopping, yawing and starting again.
            #
            # The re-check is not ceremony. A B-spline is pulled INSIDE its
            # corners, toward whatever the corner was avoiding, and repair
            # leaves the path sitting close to the obstacle by construction.
            # smooth_path refuses when clearance would fall under the radius,
            # and check_path runs again below on whatever comes back, so a
            # smoothed chunk clears the same bar the unsmoothed one did.
            try:
                # No max_wp: the cap defaults to whatever the curve's length
                # needs at STEP_M. Capping to the input count truncates, and
                # truncation drops the endpoint.
                sm = smooth_path(grid, [(p[0], p[1]) for p in out],
                                 agent_radius=agent_radius)
                if sm.applied:
                    cand = np.array(sm.waypoints, float)
                    if check_path(grid, cand, agent_radius=agent_radius).all_clear:
                        yaw = out[-1][2]
                        out = [[float(x), float(y), 0.0] for x, y in cand]
                        out[-1][2] = yaw          # terminal heading is the contract
                        info["smoothed"] = sm.reason
                    else:
                        info["smoothed"] = "re-check failed after smoothing"
                else:
                    info["smoothed"] = f"not applied: {sm.reason}"
            except Exception as exc:              # noqa: BLE001
                # Smoothing is a nicety; never let it cost a valid repair.
                info["smoothed"] = f"error: {exc}"

            info["repaired"] = [[round(float(a), 3), round(float(b), 3),
                                 round(float(t), 4)] for a, b, t in out]
            return out, info

        # Truncate. Yaw is STRIPPED: follow_path takes yaw_target from the last
        # waypoint and runs an explicit rotate-and-settle, so keeping theta here
        # would make the robot stop and face a heading the model intended to
        # pass THROUGH. A 2-element waypoint leaves yaw_target None and the
        # chase simply ends facing travel direction, which is the on-distribution
        # mid-chunk state.
        n = int(v.safe_prefix_len)
        info["decision"] = "truncated" if n else "blocked"
        info["safe_prefix_len"] = n
        return [[float(w[0]), float(w[1])] for w in wps[:n]], info


    #: How often the occupancy field is published with NO decision attached. 0
    #: disables. Deliberately modest: this runs in the process that serves
    #: motion, and a CPU spike here has already tripped SONIC's 1 s staleness
    #: watchdog three times in one session. At 4 Hz the work is ~4 ms per tick
    #: — transform, voxel (~2.4 ms, measured) and grid — so ~1.6% of a core,
    #: on its own thread, and numpy releases the GIL for the parts that
    #: matter. Matched to the sensor's 10 Hz. Was 4.0, which stacked on top of
    #: the stream server's own 5 Hz thinning: two independent samplings of a
    #: 10 Hz source put ~400-600 ms between an obstacle existing and
    #: appearing, on a map whose compute is 4 ms. Neither rate was ever chosen
    #: for load.
    LIVE_PLAN_HZ = 10.0
    #: Mid-360 mount, measured standing under SONIC
    #: (docs/G1_PERCEPTION_RUNBOOK.md §4). Height above the floor, and
    #: vertical coverage in BODY terms — the unit is inverted, so the
    #: cone looks down, and these are not the datasheet's numbers.
    SENSOR_H = 1.2412
    FOV_MIN_DEG = -52.4
    FOV_MAX_DEG = 12.9
    #: How long an obstacle is remembered after the sensor stops confirming
    #: it, while it remains genuinely OBSERVABLE — in range, unoccluded, and
    #: inside the vertical cone.
    #:
    #: Was 3.0 s, which was not a display choice: with only a 2-D visibility
    #: test, a cell that had dropped below the -52 deg cone still looked
    #: "in clear view", so this timer was the only thing protecting the blind
    #: spot, and it had to outlast an approach. Now that LocalTerrainMap models
    #: the cone, "I looked and saw nothing" is a claim the geometry supports,
    #: so this can be short. A person who steps aside clears in under a second;
    #: an obstacle the sensor cannot see is not governed by this at all.
    MEM_DECAY_S = 0.8
    #: A standing-still job for the live guard preview: the panel asks
    #: what the guard WOULD say about the current chunk, so progress is
    #: zero and the whole path is evaluated.

    #: The map is trusted only while it is FRESH. Cell count was the first
    #: gate and was the wrong question: a map that is being updated is a
    #: superset of the current sweep (it holds this sweep's points plus older
    #: ones), so "few cells" just means an empty room, and refusing that would
    #: fall back in exactly the case memory costs nothing. What actually makes
    #: the map dangerous is it going STALE — the live-plan thread dying leaves
    #: a plausible grid that stops tracking the world, and a checker reading it
    #: would clear paths against a remembered room the robot has left.
    MAP_MAX_AGE_S = 1.0
    #: How long the live geometry stream stands down after a DECISION is
    #: published. Without it the 10 Hz live feed overwrites a verdict 100 ms
    #: after it appears, so a probe or a real chunk shows as a flash and the
    #: panel is back to geometry before anyone can read it. A decision outranks
    #: a picture of the room; 4 s is long enough to look and short enough that
    #: the panel does not feel frozen.
    DECISION_HOLD_S = 4.0
    #: In-flight guard rate. 20 Hz is SCAN-Planner's `safety_timer_` (0.05 s,
    #: read from plan_manage/src/scan_replan_fsm.cpp), and it is affordable for
    #: the same reason theirs is: their collision check is a LOOKUP against a
    #: map their mapping thread maintains, and ours now is too.
    #:
    #: The guard renders at the chunk's fixed `render_pose`, and LocalTerrainMap
    #: caches a rendered grid until the next sweep — so at 20 Hz against a 10 Hz
    #: sensor every other tick is a cache hit, including the ~18 ms distance
    #: transform, which is lazy and therefore shared with the grid.
    #:
    #: Faster than the sensor is not pointless here even though the MAP cannot
    #: be fresher: the guard's other input is progress along the chunk, which
    #: changes continuously while the robot walks, so it notices sooner that it
    #: has advanced into a blockage it already knew about.
    GUARD_HZ = 20.0
    #: Reroute thrash bounds. Every splice supersedes the drive
    #: job and resets its chase controller — the yaw hunts, the gait stumbles
    #: sideways — so a reroute chain is not avoidance, it is writhing: seven
    #: splices in three seconds were recorded, and the motion matched no
    #: previewed trajectory. Two attempts, two seconds apart; if
    #: the world still trips after that, the honest verdict is a stop.
    REROUTE_MAX_PER_CHUNK = 2
    REROUTE_MIN_GAP_S = 2.0
    #: Tries at the `stop` RPC before the guard gives up and says so. One
    #: dropped reply used to end the guard outright, with `last_guard` still
    #: claiming the stop succeeded. `stop` is idempotent on the drive server
    #: (it takes the lock and drops the job), so retries cost nothing; three at
    #: the guard period is ~150 ms, well inside the emergency window.
    STOP_ATTEMPTS = 3
    #: Master switch. Off means the pre-submit check is the ONLY obstacle
    #: check.
    GUARD_ENABLED = True
    #: How far a guard reroute may stray from the approved chunk. The GATE
    #: approved an endpoint, not a polyline, so nudging the route around a
    #: pedestrian keeps the operator's intent; re-routing somewhere else does
    #: not. Beyond this the guard stops instead and hands the problem up.
    #: Without a bound the guard would quietly become a general planner with
    #: motion authority nobody granted it.
    #:
    #: DERIVED, NOT PICKED. It was 0.6 m, chosen as "a bounded nudge" without
    #: checking it against the geometry of the smallest thing it must avoid —
    #: and so it rejected every real detour and the guard stopped instead of
    #: going around. Passing an obstacle needs
    #:
    #:     AGENT_RADIUS_M (0.35)  +  the obstacle's half-width  +  margin
    #:
    #: and a person is 0.25-0.30 m in radius, which put the requirement at
    #: 0.60-0.65 m: exactly on the old cap. 1.0 m clears a person with room to
    #: spare and is still far short of a different route — the chunk must
    #: still END where it was approved to (REROUTE_ENDPOINT_TOL_M).
    REROUTE_MAX_DEV_M = 1.0
    #: A reroute must still arrive where the chunk was going.
    REROUTE_ENDPOINT_TOL_M = 0.25

    #: How old the last chunk may be before the live guard verdict stops being
    #: published, so a six-minute-old path stops being reported as if it were
    #: current.
    #:
    #: WHY THIS IS 90 AND NOT 20. It was 20 — a chunk is at most HORIZON_M
    #: (2 m), about 6 s of travel, so 20 covers execution with room to spare.
    #: That reasoning was right about the robot and wrong about the OPERATOR:
    #: the way this verdict is actually used is press a probe, stand up, walk
    #: into the path, look at the screen. That is comfortably over 20 s, so the
    #: verdict — and with it the block ring and the detour — had always expired
    #: by the time there was anything to see. Reported as "the canvas shows no
    #: reroute and no circle", which looked like a rendering bug and was a
    #: timeout.
    #:
    #: The original failure was never the number. It was a verdict with no
    #: stated subject, which reads as a frozen readout of the live map. Now
    #: that the line says which chunk and how old, a longer window is honest
    #: rather than misleading — and 90 s is still nowhere near six minutes.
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
        # RLock with a 2 s acquire timeout guard. The live loop and the
        # guard thread both hold this lock; if either hangs (e.g. numpy op
        # stalls), the other silently stops publishing. The _tmap_acquire()
        # helper times out and returns False so callers can skip the tick.
        self._tmap_lock = _th.Lock()
        self._tmap_lock_timeout = 2.0   # also set in __init__ via the class attr below

        def loop() -> None:
            op = ObstacleParams()
            # z from obstacle_cloud is ALREADY height above the floor, and the
            # sweep carries no floor returns to estimate ground from, so the
            # map is told the ground rather than asked to find it.
            tmap = LocalTerrainMap(
                half_extent_m=op.max_range, res_m=0.05,
                step_height_m=0.06, max_obstacle_m=op.band_hi,
                # The band floor is the map's ontology floor: nothing shorter
                # ever reaches it, so the observability geometry (and the
                # robot-audited blind disk it implies) may honestly use it.
                min_obstacle_m=op.band_lo,
                min_hits=1, decay_after_s=self.MEM_DECAY_S,
                sensor_range_m=op.max_range, self_radius_m=0.0,
                assume_ground_z=0.0,
                # z is floor-referenced here (obstacle_cloud), so the sensor
                # sits self.SENSOR_H above the datum (measured).
                sensor_height_m=self.SENSOR_H,
                fov_min_deg=self.FOV_MIN_DEG, fov_max_deg=self.FOV_MAX_DEG)
            self._tmap = tmap
            next_t = time.monotonic()
            while True:
                # PACE TO A DEADLINE, NOT A FIXED SLEEP. `time.sleep(period)` at
                # the top of the loop makes the period `period + work`, not
                # `period` — so a 10 Hz loop doing 72 ms of work ran at 5.8 Hz
                # and a 16 ms one at 8.7, both matching 100 + work exactly. The
                # rate was never limited by compute; it was limited by arithmetic.
                #
                # Falling behind resets the deadline rather than trying to catch
                # up: bursting several ticks back to back would process stale
                # sweeps as fast as possible and buy nothing, since the map can
                # only be as fresh as the sensor.
                now = time.monotonic()
                next_t = now + period if next_t < now - period else next_t + period
                time.sleep(max(0.0, next_t - now))
                # STARVATION MUST BE LOUD. Every skip/failure below used to be
                # silent (continue, or log.debug) — observed twice now as "the
                # safety plan panel is just blank" with a healthy-looking log.
                # One rate-limited WARNING names the reason the wire is quiet.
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

                    # Memory needs a pose to anchor cells in the world. Without
                    # one every sweep would be folded in at the origin and a
                    # remembered obstacle would smear by exactly the distance
                    # walked — worse than no memory, because it looks fine.
                    # So the fallback is the OLD single-sweep grid, flagged.
                    px, py, pyaw, dated = self._pose_at_age(age)
                    if dated:
                        if not self._tmap_lock.acquire(timeout=self._tmap_lock_timeout):
                            log.warning("live loop: tmap_lock timeout on update — skipping tick")
                            continue
                        try:
                            if (getattr(cloud, "calibration_revision", 0)
                                    != self._lidar_floor_revision):
                                continue  # calibration changed while this cloud was computed
                            if self._tmap_clear_pending:
                                # pose anchor frame changed: the
                                # remembered cells are in the old frame. A floor
                                # calibration change keeps the blind disk's
                                # memory: same frame, the sensor
                                # cannot look there again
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

                    # THE GUARD, LIVE. Its verdict is a continuous property of
                    # (latest chunk, current map), so it belongs on the panel
                    # rather than behind a button that asks for it. And a
                    # verdict of "I would go around" is only half an answer —
                    # when it says REPLAN, compute the detour and ship it so
                    # the panel can draw where it would actually go.
                    guard_info = None
                    reroute = None
                    #: PER TICK. Without this, a tick whose _tmap_lock acquire
                    #: times out falls through to guard_step holding the
                    #: PREVIOUS tick's grid — the panel then shows a verdict
                    #: computed against a map the robot has already moved past,
                    #: with nothing saying so. (On the very first such tick it
                    #: is a NameError that the enclosing except swallows, which
                    #: is how it stayed invisible.)
                    gg = None
                    try:
                        last = self._last_plan or {}
                        wps = [(float(w[0]), float(w[1]))
                               for w in (last.get("enforced") or last.get("original") or [])]
                        # ONLY ABOUT A CURRENT CHUNK. The verdict is a property
                        # of (chunk, map), and the map is live — but the chunk
                        # is whatever was last checked, which may be minutes
                        # old. Observed: "WOULD STOP (imminent), clear 0.05 m"
                        # sitting frozen on the panel while the map churned
                        # 75 cells a tick, because it described a path from six
                        # minutes earlier. That is not a stale reading of a live
                        # quantity, it is a live reading of a dead question, and
                        # it reads as a guard that has hung.
                        #
                        # A chunk is at most 2 m (astar.HORIZON_M), about 6 s at
                        # NOMINAL_SPEED_MS, so anything older than this is not
                        # being executed and not being considered.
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
                            # guard_step needs TRIP_TICKS consecutive hits to
                            # commit; a preview runs them so the panel shows the
                            # verdict the real guard would give, not "below
                            # threshold" on tick one. One state threaded through
                            # the loop — a fresh GuardState per call would never
                            # accumulate and so could never trip.
                            st_prev = inflight.GuardState()
                            for _ in range(inflight.TRIP_TICKS):
                                gv = inflight.guard_step(
                                    st_prev, _PREVIEW_JOB, gg, wps, tag="preview",
                                    agent_radius=AGENT_RADIUS_M)
                            guard_info = {
                                "action": gv.action, "reason": gv.reason,
                                # Which chunk this is about. A verdict with no
                                # subject is what made the frozen line unreadable.
                                "chunk_age_s": round(chunk_age, 1),
                                "n_chunk": len(wps),
                                # WHICH GUARD. This one is a PREVIEW computed
                                # in the publish loop, so it ticks at the
                                # publish rate. The guard that actually cancels
                                # motion is a separate thread at GUARD_HZ, and
                                # it only exists while a job is running. An
                                # operator watching this line while the robot
                                # stands still is not watching the thing that
                                # will stop it, and the panel should not let
                                # that be an assumption.
                                "mode": "preview",
                                "hz": round(hz, 1),
                                "inflight_hz": self.GUARD_HZ,
                                "block_xy": (list(gv.block_xy) if gv.block_xy is not None
                                             else None),
                                "block_dist_m": (None if gv.block_dist_m == float("inf")
                                                 else round(gv.block_dist_m, 2)),
                                "min_clearance_m": (None if gv.min_clearance_m == float("inf")
                                                    else round(gv.min_clearance_m, 3))}
                            # WHICH STOP. Two of them, with opposite meanings
                            # and opposite responses, and the panel had one
                            # label for both:
                            #   imminent  — no TIME to route around it
                            #   no_detour — plenty of time, nowhere to go
                            #   blind     — no map to route against
                            # Standing at the end of a 2 m chunk gives a
                            # time-to-impact of 4 s and read as "IMMINENT",
                            # which is not true and sends the operator looking
                            # for a braking bug instead of moving their feet.
                            if gv.action == inflight.ACT_STOP:
                                guard_info["stop_kind"] = (
                                    "blind" if gv.reason.startswith("map")
                                    else "imminent")
                            if gv.action == inflight.ACT_REPLAN:
                                reroute, why = self._reroute_why(
                                    gg, wps, AGENT_RADIUS_M, gv)
                                # REPORT THE OUTCOME, NOT THE INTENT. guard_step
                                # says REPLAN on distance alone, but the real
                                # guard tries the detour and STOPS when it does
                                # not fit inside the approved envelope. A panel
                                # promising "would go around" when nothing can
                                # go around is worse than one that says stop —
                                # and a panel that stops without saying WHICH
                                # bound stopped it sends the operator to the
                                # wrong constant.
                                if not reroute:
                                    guard_info["action"] = inflight.ACT_STOP
                                    guard_info["stop_kind"] = "no_detour"
                                    guard_info["reason"] = f"{gv.reason} — {why}"
                    except Exception:                  # noqa: BLE001
                        guard_info = None

                    m = {"kind": "live", "t": now,
                         # rides every live frame so the deck can SHOW an
                         # observe-only guard — the operator only found out
                         # theirs had been silently re-enabled by feeling the
                         # stops come back.
                         "guard_on": bool(self.guard_enabled),
                         "guard": guard_info, "reroute": reroute,
                         "cloud_age_s": round(age, 3),
                         "grid_n": grid.n, "grid_res": grid.res,
                         "grid_half": grid.half,
                         "frame": meta.get("frame", "?"),
                         **extra, **cloud.to_dict()}
                    # PUBLISH UNCONDITIONALLY. Holding a verdict on screen is
                    # a DISPLAY concern and is done viewer-side; suppressing
                    # the publisher here starves the MJPEG generator, which
                    # only pushes a frame when a message arrives — so the panel
                    # froze on the last live image for DECISION_HOLD_S and then
                    # flashed the decision once as the hold expired, which
                    # reads exactly like "the button did nothing".
                    #
                    # An earlier version skipped the whole tick, which stopped
                    # tmap.update() as well and would have tripped the
                    # in-flight guard on every chunk. Both bugs were the same
                    # mistake: a display preference reaching into the pipeline.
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

        # ONE GUARD AT A TIME. A guard thread is spawned per chunk and nothing
        # retired the old one, so a splice left two threads watching different
        # waypoint lists against the same drive server — and the retired one
        # still held authority to stop() or reroute the NEW chunk.
        #
        # The token is captured in the closure rather than read from self, so a
        # late-exiting old guard cannot clear the flag belonging to its
        # successor. Cooperative only: no join(), because one guard tick can
        # block for _tmap_lock_timeout + a drive RPC + an A* reroute, and
        # joining on the facade's REP thread would stall every port for seconds.
        prev, stop = self._guard_stop, _th.Event()
        self._guard_stop = stop
        if prev is not None:
            prev.set()

        from asena.nav.planner import inflight
        from asena.nav.planner.inflight import GuardState, guard_step

        def loop() -> None:
            # REBIND THE CLOSURE, DO NOT SHADOW IT. The reroute branch below
            # does `wps, tag = new, f"{tag}-rr"`, and a bare assignment makes
            # Python treat both names as local to `loop` for its ENTIRE body —
            # so the read at the top of the first tick raised UnboundLocalError
            # before guard_step was ever called. `_watched` caught it, logged
            # "chunk is UNWATCHED", and left the motion running: every chunk
            # executed open-loop, with one log line as the only trace.
            nonlocal wps, tag
            st = GuardState()
            last_rr = 0.0                  # monotonic time of the last splice
            period = 1.0 / self.GUARD_HZ
            while not stop.is_set():
                time.sleep(period)
                try:
                    ds = self.drive.state()
                except Exception:                      # noqa: BLE001
                    # Cannot see the job: the deadman on the drive server is
                    # the backstop for this, so stand down rather than cancel
                    # a job we may be wrong about.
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
                    # OBSERVE-ONLY MEANS ZERO MOTION AUTHORITY. This gate used
                    # to sit BELOW the reroute branch, so a "disabled" guard
                    # could not STOP the robot but could still STEER it: near
                    # remembered obstacles it spliced a detour every
                    # half-second, and the robot writhed off every previewed
                    # trajectory. No stop, no reroute: record what would have
                    # happened, keep watching.
                    self.last_guard = {"tripped": True, "action": "observed",
                                       "would": ("replan" if v.action ==
                                                 inflight.ACT_REPLAN
                                                 else "stop"),
                                       "disabled": True, "reason": v.reason,
                                       "t": time.time()}
                    log.warning("IN-FLIGHT GUARD (DISABLED): would have %s — %s",
                                v.action, v.reason)
                    st.blocked_ticks = 0     # do not accumulate into a stop
                    continue

                if (v.trip and v.action == inflight.ACT_REPLAN
                        and tag.count("-rr") < self.REROUTE_MAX_PER_CHUNK
                        and time.monotonic() - last_rr >= self.REROUTE_MIN_GAP_S):
                    # TRY TO GO AROUND BEFORE STOPPING. Halting for every
                    # blockage makes the robot unusable near people, and the
                    # blockage is far enough away that there is time to think.
                    # Plan the detour FROM THE ROBOT, in the grid's frame.
                    #
                    # THROTTLED: a reroute that immediately re-trips is not
                    # going to converge — each splice supersedes the drive job
                    # and resets its chase controller, so a chain of them is
                    # the robot thrashing, not avoiding (seven in 3 s were
                    # recorded). At most REROUTE_MAX_PER_CHUNK splices,
                    # spaced REROUTE_MIN_GAP_S; past that, fall through to the
                    # honest stop below.
                    here = inflight.point_at(
                        wps, inflight.chunk_progress(ds, wps))
                    new = self._reroute(grid, wps, agent_radius, v, here)
                    if new is not None:
                        try:
                            if stop.is_set():
                                break        # retired mid-tick: not ours to steer
                            # SUBMIT IT IN THE FRAME IT WAS PLANNED IN. The grid above is
                            # rendered at `render_pose` — the chunk's anchor — so `_reroute`
                            # plans and clearance-checks from (0, 0) in THAT frame. The
                            # drive server defaults a missing anchor to the CURRENT odom
                            # pose (`p.get("anchor") or {...odom}`) and rotates the
                            # waypoints by the current yaw, so sending them bare re-based
                            # the detour by however far the robot had walked and turned
                            # since the chunk started — displacing the one path whose whole
                            # purpose was to miss a specific obstacle....and the drive reads
                            # that anchor in LEG ODOMETRY, so a SLAM-frame render pose is
                            # registered first; when it cannot be, the reroute is refused
                            # and the guard stops instead.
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
                        break                # retired mid-tick: not ours to stop
                    # RETRY, AND RECORD THE OUTCOME RATHER THAN THE INTENT.
                    # This used to set last_guard to action "stopped" BEFORE
                    # calling, then log-and-break if the call raised — so one
                    # dropped reply, at the exact moment the link is unhealthy,
                    # turned a detected imminent collision into no action at
                    # all, while the record claimed a stop that never happened.
                    # The chunk then ran to PATH_TIMEOUT_S with no watcher.
                    #
                    # The drive server's own deadman is not the backstop the
                    # old comment claimed: `handle` refreshes last_request_t on
                    # ANY request from ANY client, and the deck polls
                    # get_state continuously, so HEARTBEAT_TIMEOUT_S never
                    # fires while a UI is open.
                    #
                    # `stop` is idempotent and always accepted (it takes the
                    # lock and drops the job), so retrying costs nothing.
                    # Deliberately NOT escalating to halt/estop: that tier
                    # disarms the robot, and the e-stop stays a person's
                    # to press. A guard that cannot stop must say so loudly,
                    # not take an authority nobody granted it.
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
                        try:                           # and confirm it took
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
        # A reroute is the ONE case that may exceed the standard 8-waypoint
        # horizon. Its whole contract is "end where the chunk was going", and
        # the chunk it replaces can be longer than 2 m, so a plan truncated at
        # the horizon would fail the endpoint test every time and the guard
        # would stop instead of going around — the same failure REROUTE_MAX_DEV_M
        # had. The open-loop commitment is still bounded, just by the ALREADY
        # APPROVED chunk rather than by the horizon. Spacing is unchanged: the
        # detour is denser, never coarser.
        start_xy = (float(start_xy[0]), float(start_xy[1]))
        need = (math.hypot(goal[0] - start_xy[0], goal[1] - start_xy[1])
                + self.REROUTE_MAX_DEV_M)
        r = plan_to_goal(grid, goal, agent_radius=agent_radius,
                         start_xy=start_xy,
                         max_wp=max(MAX_WP, int(math.ceil(need / STEP_M)) + 1))
        if not r.ok or not r.waypoints:
            return None, f"the endpoint is unreachable ({r.status})"
        # SMOOTH FIRST, THEN BOUND. A searched path corners harder than anything
        # else the stack produces — measured 79 deg around a person — and a
        # humanoid takes that by stopping, yawing and starting again.
        #
        # Order matters and this is the safe one: the endpoint and deviation
        # bounds are what keep a detour inside the operator's approval, so they
        # must be applied to the path that is actually RETURNED. Smoothing
        # afterwards would let the curve move outside a bound that had already
        # passed. smooth_path itself refuses to cut clearance under the radius.
        path = smooth_path(grid, r.waypoints,
                           agent_radius=agent_radius).waypoints

        end = path[-1]
        miss = math.hypot(end[0] - goal[0], end[1] - goal[1])
        if miss > self.REROUTE_ENDPOINT_TOL_M:
            # The route could not finish where the chunk was going: something is
            # standing ON the destination. Widening the deviation bound cannot
            # help — say so, rather than naming a bound that is not the cause.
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
        # Anything published through here is a DECISION (the live stream builds
        # its own message), so hold the panel on it.
        self._decision_t = time.time()
        # STAMP IT. Only the goal path set `t`, so a planned chunk
        # reached the live guard with no timestamp at all — and the age gate
        # read that as `now - 0`, i.e. 56 years old, and silently published no
        # verdict for the one path an operator actually probes. Stamped here
        # because this is the single point every decision passes through, and
        # "when it was published" is exactly the age the gate needs.
        info.setdefault("t", self._decision_t)
        grid = info.pop("grid", None)
        render_pose = render_pose or info.pop("_render_pose", None) \
            or self._base_xy_yaw()
        # Carried so the live loop can re-evaluate this chunk in the frame it
        # was JUDGED in. Without it the guard would check yesterday's
        # waypoints against a grid rendered at today's pose.
        info["render_pose"] = [round(float(v), 4) for v in render_pose]
        info["enforced"] = [[round(float(v), 3) for v in w] for w in sent]
        if self._plan_pub is None:
            return info
        try:
            meta = {k: v for k, v in info.items()}
            meta["t"] = time.time()
            meta["kind"] = "decision"      # a chunk was actually checked
            if grid is not None:
                meta["grid_n"] = grid.n
                meta["grid_res"] = grid.res
                meta["grid_half"] = grid.half
            body = (np.ascontiguousarray(grid.state).tobytes()
                    if grid is not None else b"")
            # HEIGHT AND AGE FROM THE SAME SOURCE AS THE GRID. This used to
            # raster _last_cloud — the latest SWEEP — while the grid came from
            # the remembered map, so the two disagreed; and nav_plan_goal never
            # sets _last_cloud at all, so its frames carried NO height plane and
            # the panel fell back to flat red. A decision then looked nothing
            # like the live belief map beside it, which reads as "the probe did
            # not draw anything" rather than as a different palette.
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
            pass                                  # nobody listening; not our problem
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

    #: The drive server's follow_path budgets, mirrored: the leg executor clamps to them.
    TRAJ_MAX_LEN_M = 6.0     # mirror of the drive server's PATH_MAX_LEN_M
    TRAJ_MAX_WPS = 16        # mirror of PATH_MAX_WAYPOINTS

    def vln_traj_execute(self, params: dict) -> dict:
        """The leg executor: one planned chunk via follow_path, returning after submit.
        waypoints = [[x, y(, th_rad)]...] body-frame at the anchor pose (default: the current
        pose); a chunk sent while another walks SPLICES (receding horizon). Internal — no socket
        dispatches it: every leg reaches it through _submit_leg, behind the GO verbs' token and
        the halt epoch."""
        wps = params.get("waypoints") or []
        # Did the CALLER give headings? _plan_chunk's repair pads theta=0.0 onto 2-element
        # waypoints and the final chunk kept the last one, so the drive rotated the robot
        # back to its chunk-START heading at every repaired leg end.
        had_yaw = any(len(w) > 2 for w in wps)
        if not wps:
            return {"status": "error", "message": "no waypoints"}
        err = self.drive.guard()
        if err:
            return {"status": "error", "message": err}

        # ENFORCEMENT. Opt-in per request so the log-only stage stays
        # reachable: enforce=false runs the check and reports, exactly as
        # before, without altering what executes.
        plan: dict = {"decision": "off"}
        if self.lidar is not None and params.get("enforce", True):
            # The anchor is read HERE, before the check, because the check has
            # to happen in the frame the waypoints are expressed in. It used to
            # be read only further down, for follow_path, so the checker ran
            # against a current-frame cloud regardless.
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
        # clamp to the drive budget (safe prefix); a leg is ~<= 2 m, so this
        # rarely fires — log when it does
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
        # TERMINAL YAW IS OPT-IN, and only the FINAL chunk of an episode opts.
        #
        # FollowPathJob takes yaw_target from the last waypoint and, once the
        # chase ends, runs rotate -> settle_rot to enforce it (YAW_TOL_DEG=4.0,
        # ROTATE_MODE=SLOW_WALK). Under receding-horizon chunking the last
        # waypoint of a chunk is NOT a goal pose — it is a mid-trajectory point
        # the model intended to pass THROUGH, superseded by the next chunk. So
        # every chunk ended with a walking gait shuffling a few degrees in
        # place, and when it failed to converge the job idled out STALL_S=4.0 s.
        # That is the pause between steps: real time, no displacement.
        #
        # Measured first: a standing G1 reads |v|=0.000 and yaw_rate=0.008, so
        # the settle phases exit immediately and were NOT the cost.
        #
        # This mirrors what truncation already does (see _plan_chunk) and what
        # FollowPathJob's own docstring assumes — "the one yaw is the heading at
        # the goal frame" is true of a whole trajectory, not of chunk 3 of 12.
        if triplets and not params.get("final") and len(triplets[-1]) > 2:
            triplets[-1] = triplets[-1][:2]

        if not triplets:
            return {"status": "error", "message": "chunk empty after clamp"}
        # UNIQUE PER CHUNK. inflight.guard_step stands an old guard down when
        # the drive server reports a different tag ("job replaced"), which is
        # what stops a retired guard cancelling its successor's motion. Every
        # chunk was tagged "vla", so that check could never fire. Minting here
        # covers every leg in one place; the tag is free-form (the drive server
        # only stores and echoes it).
        self._chunk_seq += 1
        req = {"waypoints": triplets,
               "tag": f'{params.get("tag", "vla")}#{self._chunk_seq}'}
        anchor = params.get("anchor")
        anchor_frame = "none"
        if isinstance(anchor, dict):
            # THE DRIVE READS THE ANCHOR IN ITS OWN ODOMETRY. A caller's anchor is a
            # pose in the facade's frame — SLAM whenever the lane runs — and handing it over
            # unconverted makes the drive place the chunk metres away and refuse it on its
            # entry budget. The SLAM anchor stays what the lidar check and the guard use; only
            # the copy the drive gets is registered into leg odometry.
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
            # SAY SO. This return used to be silent, and the lane above it reported "ENDED: ok"
            # over a robot that never moved.
            log.warning("follow_path refused chunk %s: %s (anchor %s, frame %s)",
                        req["tag"], r.get("message") or r.get("status"),
                        req.get("anchor"), anchor_frame)
            return r
        # Watch it. Without the watcher the pre-submit check is the ONLY
        # obstacle check, and the chunk executes open-loop: the map sees a
        # person step in, the deck draws them, and nothing touches the brakes.
        # Rendered at the SAME pose the check used, so the guard and the
        # verdict cannot disagree about which frame the waypoints are in.
        # A GUARD MUST NOT BREAK THE THING IT GUARDS. If it cannot start —
        # no map, no pose, no drive state — the chunk has already passed its
        # pre-submit check, so report loudly and let it run rather than
        # refusing all motion whenever the watcher hiccups. `guard` in the
        # reply is how an operator learns the chunk is unwatched; silence here
        # would look identical to a healthy guard.
        guard_note = "started"
        # the guard watches the leg at the radius it was planned with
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

    # ---- dispatch ----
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
            # a pure read — params forwarded WHOLE (max_w): a dispatch that
            # dropped params once silently disabled a crop knob on the robot
            return self.obs.call(action, params or {})
        if action == "slam_grid_raw":
            # THE COMPUTABLE MAP: the raw SLAM grid planes for
            # agent-WRITTEN code — corridor widths, doorway clearance,
            # overhangs, coverage, computed by a skill instead of eyeballed
            # from a rendering. Read-only; the same buffer _slam_grid()
            # parses, handed over verbatim with the geometry needed to
            # register it (res, half-extent, pose).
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
            return self.drive.call("stop")  # immediate — never queued behind a poll
        if action == "nav_halt":
            return self._halt_everything(str(params.get("why", "nav_halt")))
        if action == "nudge":
            return self.nudge(params)
        if action == "nav_campaign":
            return self.nav_campaign(params)
        if action == "nav_campaign_go":
            return self.nav_campaign_go(params)
        if action == "say":
            # relay to the drive server's TTS (speech, not motion — allowed
            # disarmed); sim tiers have no audiohub, the drive replies error
            return self.drive.call("say", params or {})
        if action == "listen":
            # NON-BLOCKING BY CONSTRUCTION. The facade serves one request at
            # a time, so a relay that waited out a 15 s recording made the
            # WHOLE facade unresponsive for 15 s — including nav_halt, the
            # stop verb whose entire promise is that it is always available.
            # Listening starts on a worker thread and the caller polls
            # `listen_result`; the drive's own branch is already threaded
            # with a hard deadline.
            secs = max(2.0, min(15.0, float((params or {}).get("seconds", 6))))
            if self._listen.get("running"):
                return {"status": "error",
                        "message": "already listening — poll listen_result"}
            self._listen = {"running": True, "t0": time.time(),
                            "seconds": secs, "result": None}

            def _run() -> None:
                # POLL the drive, never hold one REQ across the recording:
                # the drive's REP is single-threaded too, and a held listen
                # blocked the walk heartbeats its own deadman watches — the
                # walk aborted "client heartbeat lost" because the robot
                # was busy listening. Start, then poll its
                # listen_result at 1 Hz; each poll is a fast dispatch.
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
            # RESTARTING SLAM MUST MEAN RESTARTING SLAM. arise_slam comes back
            # with an empty grid, but everything the facade accumulated ON TOP
            # of it — the terrain map's remembered cells, the breadcrumb track,
            # the route keeper — is expressed in the OLD session's frame and
            # survived the restart as ghosts (a SLAM restart must also clear
            # the old scan points).
            # Same teardown the pose-anchor change already performs; it just
            # had no way to be asked for directly.
            self._tmap_clear_pending = True
            self._tmap_keep_near_pending = False  # a frame change: nothing is kept
            if self.lidar is not None:
                self.lidar.clear_crumbs()   # old frame's track = ghosts
            if self._route_keeper is not None:
                self._route_keeper.clear()
            # _fsm is built lazily by nav_set_goal (class attribute None until
            # then), so a reset BEFORE any goal has been set — which is the
            # common case, since CLEAR is what you press to start fresh —
            # raised AttributeError and the deck reported "map reset
            # incomplete — facade: error" while the map stayed put.
            if self._fsm is not None:
                self._fsm.abandon("map reset")
            # THE GUARD'S VERDICT IS SESSION STATE TOO, and it survived a
            # CLEAR in two ways that look very different from each other.
            #
            # `last_guard` is sticky by design — it is the record of the last
            # trip and nothing ever cleared it — so the deck kept showing a
            # red "stopped: imminent (0.19 m)" from a previous run under a
            # freshly cleared session. That is only cosmetic, but it is
            # exactly the thing an operator uses to decide whether it is safe
            # to press GO.
            #
            # `_guard_events` is not cosmetic. It is the queue nav_tick drains
            # to learn what the guard decided, and a "stop" left in it from
            # the old session is delivered to the FIRST tick of the NEXT goal
            # — which sends a brand-new, unrelated goal straight to EMERGENCY
            # before the robot has moved. That is the same shape as the stale
            # `_pose_frame_changed` flag that killed fresh goals.
            self._guard_events.clear()
            self.last_guard = None
            # "trajectory" is the breadcrumb track cleared above
            return {"status": "ok", "cleared": ["terrain_map", "trajectory",
                                                "route", "goal", "guard"]}
        if action == "nav_plan_goal":
            # plan_to_goal against the REMEMBERED map, read-only. Commands
            # nothing, and must be reachable on a disarmed robot — code that
            # decides whether to move is the last thing that should be
            # testable only while armed.
            #
            # `original` is the naive straight line to the goal and `enforced`
            # is the planned route, so the panel's existing two-trajectory
            # overlay shows exactly what the search bought.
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
            # Preview knobs, clamped. The 8-waypoint / 2 m default is the
            # trajectory CONTRACT (open-loop commitment per chunk) and stays the
            # default; a pixel-goal preview may ask for a longer polyline and
            # a wider grid — still ONE A* search (max_wp only cuts the
            # returned polyline, it does not change the search), so the
            # 400-800 ms two-search regression this comment used to describe
            # cannot come back that way. Grid cost does grow with `half`
            # (6 m at 0.05 res = 240x240 cells), hence the clamp.
            max_wp = max(1, min(int(params.get("max_wp", 8)), 64))
            # The grid must COVER the goal. The old fixed 3.5 m half meant a
            # 4.3 m goal was clamped to the boundary along its bearing — and
            # when that boundary point sat inside a rack's inflation, snap
            # failed and EVERY nav_tick returned goal_unreachable: the deck
            # previewed a clear 18-waypoint route (its call passes half=6)
            # while the executor failed 5 straight plans on the small grid and
            # abandoned, with the goal a few metres to the robot's right. Auto-size unless the caller pinned it.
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

            # `original` = the full planned waypoints, to the goal or to the
            # max_wp horizon. Previously set to [[gx, gy]] (just the goal
            # point) which drew a straight line, making the green enforced
            # path look short. Now it shows the actual A* route.
            r = plan_to_goal(grid, (gx, gy), agent_radius=agent_radius,
                             max_wp=max_wp)
            # BEST FARTHEST POINT along the bearing, not all-or-nothing. A
            # goal whose cell (and 0.5 m snap ring) is occupied — clicked ON a
            # rack face, or clamped into one — used to fail the whole plan,
            # and under nav_tick that means fail -> fail -> abandoned. The
            # receding-horizon contract is "walk toward it as far as the map
            # allows and keep replanning", so pull the aim point inward along
            # its bearing until something plans; the FSM keeps the TRUE goal
            # and re-aims every tick, so this costs nothing in accuracy.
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
            # ONE PLAN, ONE LEG, NO TICKING. The receding-horizon
            # path — nav_set_goal + nav_tick + NavFSM + RouteKeeper — is
            # untouched and still the default for anything that calls it; this
            # is the simple alternative beside it, and the two share no state.
            #
            # What it does NOT do is the whole point: it does not remember the
            # goal, does not re-plan at a chunk boundary, and cannot swerve
            # onto a different route mid-leg, because there is no second plan
            # for it to swerve onto. The 20 Hz guard still watches and can
            # still STOP; it simply has nowhere to re-route to, which is the
            # trade the cap is chosen to make acceptable.
            from asena.nav.planner.one_shot import LEG_MAX_M, plan_leg

            try:
                gx, gy = float(params["x"]), float(params["y"])
            except (KeyError, TypeError, ValueError):
                return {"status": "error", "message": "nav_leg needs x, y"}
            # THE HALT EPOCH, captured FIRST: a halt landing anywhere after
            # this point drops the motion
            seq0 = int(self._halt_seq)
            # UPPER-BODY, GRIPPER AND SIDESTEP PROPOSALS: the deck's GO
            # reaches nav_leg with x=y=0; the proposal record says what it really is. The drive
            # plays the stage while standing; the same halt epoch and stamping as a turn. A
            # stage chain raises one card per stage on the same t: a GO on a later card runs
            # THAT stage under the live keep — nothing walks, so no campaign stop and no
            # stillness wait, which would eat the keep.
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
                with self._go_lock:      # APPROVAL IS THE ATOM
                    cur2 = self._pixel_proposal
                    if cur2.get("t") != t_slot or cur2.get("state") != "proposed":
                        return {"status": "error",
                                "message": f"the {adj} proposal changed before GO"}
                    # THE GO NAMES THE CARD IT SAW: a chain re-uses
                    # t for every stage's card, so a GO for stage k landing after the watcher
                    # raised stage k+1 passed the check above and approved a stage nobody
                    # looked at (two GOs racing: the stale one queued 'gripper close')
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
                        # a stage card: its GO clears stage_pending and stamps its stage
                        **({"stage_pending": False,
                            "stages": [{**s, "t_resp": now} if s.get("k") == k else s
                                       for s in cur2.get("stages") or []]}
                           if "stage" in cur2 else {})}
                if src_ub == "sidestep":
                    # a strafe with the facing held: its own runner, from
                    # stillness like a walked leg — the leg planner would have called the
                    # x=y=0 goal 'already within 0.00 m' and left the slot stuck 'proposed'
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
            # WORLD IN, BODY OUT — same convention as nav_set_goal, and for
            # the same reason: a caller holding a map coordinate must not have
            # to know the robot's pose to use it.
            if str(params.get("frame", "body")) == "odom":
                px, py, yaw = self._base_xy_yaw()
                c, s_ = math.cos(-yaw), math.sin(-yaw)
                dx, dy = gx - px, gy - py
                gx, gy = c * dx - s_ * dy, s_ * dx + c * dy
            # ONE COMMANDER AT A TIME (incl. pure turns): a
            # RESUME/GO after a mid-mission HALT left the receding FSM with a
            # live goal, and a browser tick loop can supersede the agent's
            # legs a few seconds in — a stutter an operator reads as the
            # guard acting. A fresh leg IS the newest intent:
            # retire the old campaign (FSM walk alike) first.
            self._stop_campaign("nav_leg took over")
            if self._fsm is not None and self._fsm.to_dict().get("goal"):
                self._fsm.abandon("nav_leg took over — one commander at a time")
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                log.warning("nav_leg: abandoned the receding FSM campaign "
                            "(its goal predated this leg)")
            # PURE TURN (a nudge proposal): no path to plan — the
            # drive's yaw job, gated and stamped exactly like a walked leg.
            # + = left (body FLU, CCW).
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
                        # arm-then-settle: the job may not be active on the
                        # first poll — stamping then would call an unstarted
                        # turn done.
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
            # PLAN FROM STILLNESS. A leg proposed right after motion planned
            # against a sweep smeared along the path — the operator saw the
            # blur on the SAFETY PLAN and the checker judged clearance against
            # it. At most STILL_TIMEOUT_S, fail-open.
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
            # the goal in the FLU world for the beside-the-object test and the
            # final turn: body (gx, gy) in the pose the leg was
            # PLANNED in — read before the drive starts moving
            _p0x, _p0y, _, _p0yaw = self._base_pose()
            goal_w = (_p0x + math.cos(_p0yaw) * gx - math.sin(_p0yaw) * gy,
                      _p0y + math.sin(_p0yaw) * gx + math.cos(_p0yaw) * gy)
            leg_capped = bool(leg.capped)
            ex = self._submit_leg(leg.waypoints, seq0)
            out["execute"] = {"status": ex.get("status"),
                              "message": ex.get("message"),
                              "guard": ex.get("guard")}
            if params.get("stamp") and ex.get("status") != "ok":
                # the leg never started: the slot must not read approved
                self._stamp_terminal(
                    "denied" if ex.get("halted") else "done_stopped",
                    denied_by="nav_halt" if ex.get("halted") else None,
                    outcome=str(ex.get("message") or "leg refused"))
            # THE LEG OWNS ITS PROPOSAL'S OUTCOME (the route keeper's
            # semantics without the FSM). nav_set_goal marked the pending proposal approved and
            # nav_tick stamped its ending; a leg that bypasses both would
            # leave the device's operator-wait staring at "approved" forever.
            # Approve at submit, then a watcher thread polls the drive to the
            # job's end and stamps done_arrived / done_stopped — including how
            # far short of the CLICKED point the capped leg ends, so "arrived"
            # never overstates a 2 m step toward a 4 m target.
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
                # Odometer baseline BEFORE the job starts. Taken on the
                # watcher's first poll it raced the leg: a short leg could
                # finish first and the outcome printed "moved — arrived."
                # with no metres.
                _st0 = self.drive.state()
                pl_base = (float(_st0["path_length"])
                           if isinstance(_st0, dict)
                           and _st0.get("path_length") is not None else None)
                # ORBIT INSTRUMENTATION: the frame the leg was AIMED in vs the
                # frame it will be WALKED in. Eight consecutive ~1.95 m legs
                # all "arrived" while never converging on the goal is the
                # signature of a constant bearing error between these two.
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
                        # ACTUAL metres from the odometer, not a hedge. "may
                        # have moved partway" told the model nothing; 0.1 m
                        # says the direction is bad, 1.8 m says nearly there.
                        walked = (max(0.0, float(st.get("path_length") or 0.0)
                                      - pl0) if pl0 is not None else None)
                        wtxt = (f"moved {walked:.1f} m"
                                if walked is not None else "moved")
                        if not st.get("job_active"):
                            lr = (st.get("last_result") or {})
                            if str(lr.get("status")) == "done":
                                end = "done_arrived"
                                # THE CLICK IS NOT THE OBJECT. "~0.8 m short
                                # of the clicked point" read as a proximity
                                # report and the model marked "approached and
                                # confirmed" off it — but the click may have
                                # been SNAPPED off an obstacle, so the number
                                # is route remainder to a moved goal. Say
                                # what is true and no more.
                                on_obj = (rem_m > 0.35
                                          and self._goal_is_object(goal_w, rem_m))
                                if on_obj and not leg_capped:
                                    # the click landed ON a thing (the map's
                                    # obstacle class holds the goal's own
                                    # cell), the leg was not cut by the cap,
                                    # and the robot is as close as that thing
                                    # allows. "NOT at the target" here sent
                                    # the model back and forth 7 times; say
                                    # what is true and end the leg FACING it.
                                    # A CAPPED leg keeps the route-remainder
                                    # text with a note about the goal cell.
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
                                # NAME THE AUTHORITY. "leg ended early
                                # (stopped)" is a passive-voice shrug: stopped
                                # BY WHOM? Only two things call stop — the
                                # 20 Hz guard and a human — and the guard
                                # writes its reason into last_guard, which the
                                # next job OVERWRITES ("job ended"). Read it
                                # here, while it is still about THIS leg, and
                                # the message becomes diagnosable after the
                                # fact: "guard: imminent (0.03 m, 0.10 m
                                # clear)" says which wall; "stopped (operator
                                # or HALT)" says a human did it.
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
                    # The guard stops the robot itself; its queued verdicts
                    # were consumed by nav_tick, which this path does not run.
                    # Drain them here or a stale "stop" poisons the next
                    # FSM goal — the exact CLEAR bug, regrown.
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

            with self._fsm_lock:           # nav_state is served from two threads
                if self._fsm is None:
                    self._fsm = NavFSM()
            seq0 = self._halt_seq          # see _submit_leg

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
                # New goal = new commitment: the keeper must not splice a
                # previous goal's route into this one.
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                # ANCHOR ONCE, IN ODOM. "GO 2.5 m" means 2.5 m from where the
                # robot stood WHEN THE BUTTON WAS PRESSED. This used to store
                # the body-relative offset raw, and every C_PLAN tick fed it
                # back into nav_plan_goal — whose input is body-frame of the
                # CURRENT pose — so each replan re-aimed 2.5 m ahead of
                # wherever the robot was by then. The goal receded like a
                # carrot on a stick and the robot walked forever; meanwhile
                # the FSM's arrive check compared this body offset against
                # odom positions, so "arrived" could only ever fire by luck.
                # `frame: "odom"` is for callers that already hold a world
                # goal (the campaign's legs); a body-relative goal is the
                # default.
                if str(params.get("frame", "body")) == "body":
                    px, py, yaw = self._base_xy_yaw()
                    c, s_ = math.cos(yaw), math.sin(yaw)
                    gx, gy = px + c * gx - s_ * gy, py + s_ * gx + c * gy
                # CONSUME the frame-change flag: this goal is being set in
                # the CURRENT frame, so a flip that happened before it exists
                # says nothing about it.
                #
                # The flag is sticky until a nav_tick reads it, and nav_tick
                # only runs while a goal executes — so a brief pose-source
                # blip at any earlier moment stayed armed and killed the very
                # next goal on its FIRST tick. Symptom: operator
                # approves, "ended early — plan->wait_target (pose anchor
                # frame changed)", robot never moves at all. A flip AFTER
                # this point still abandons, which is the case the frame
                # check exists for.
                self._pose_frame_changed = False
                self._fsm.set_goal((gx, gy))
                return {"status": "ok", "fsm": self._fsm.to_dict()}

            # nav_tick: ONE step. Deliberately caller-driven rather than a
            # background thread — a thread would make the facade plan and move
            # on its own, which is motion authority nobody granted it. The
            # caller ticking is the caller consenting, each time. Frame change
            # while a goal is active: the goal is a point in the OLD frame —
            # abandon rather than walk to a ghost.
            if self._pose_frame_changed:
                self._pose_frame_changed = False
                if self._route_keeper is not None:
                    self._route_keeper.clear()
                if self._fsm.s.goal_xy is not None:
                    self._fsm.abandon("pose anchor frame changed "
                                      "(slam lane toggled) — re-propose")
            st = self.drive.state()
            # THE FSM'S POSE IS THE GOAL'S FRAME. nav_set_goal stores the goal in the
            # facade's pose frame (_base_xy_yaw: SLAM when fresh); the tick used to feed the
            # FSM the DRIVE's leg-odom position instead. Same axes, but SONIC's odometry
            # under-reads distance by ~15 % and drifts, so after 3 m the two disagreed by
            # 0.5 m: the FSM never saw "arrived", planned a chunk to a goal it believed was
            # behind, turned 177°, walked back, turned 62°... until the campaign's own SLAM
            # check caught the robot passing within the radius. One pose source, one frame.
            fx, fy, _ = self._base_xy_yaw(st)
            # Drain every event the guard queued since the last tick. A
            # "stop" anywhere in the batch outranks a later "replan": the
            # robot must not be talked out of a stop by a subsequent verdict.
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
            # FIRST-CLASS OUTCOME: when an approved shadow proposal reaches a
            # terminal FSM state, stamp the proposal itself. The device, the
            # deck and the flight log all read the SAME record of whether the
            # pixel goal arrived or ended early, and why — instead of each
            # deducing it from a global FSM they may misread (the
            # stale-'arrived' bug was exactly that).... but NOT for a campaign:
            # its legs go through this tick too, and a transient local C_STOP
            # (the endpoint blocked, replanned a moment later) stamped the whole
            # walk 'done_stopped' while the campaign runner kept walking for 40
            # more seconds with nothing pending on the deck. The runner owns a
            # campaign's terminal state; the FSM's true emergency reaches it at
            # its next tick.
            if (self._pixel_proposal.get("state") == "approved"
                    and not self._pixel_proposal.get("campaign")):
                fsm_now = self._fsm.to_dict()
                done = None
                if fsm_now.get("state") == "arrived":
                    done = ("done_arrived", "arrived at the goal")
                elif fsm_now.get("state") == "emergency" or cmd.action == C_STOP:
                    # the GUARD is never on; this is the local
                    # planner refusing a blocked endpoint — say so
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
                # Plan and submit in one tick, so the caller does not have to
                # re-derive the goal in a frame it may not hold.
                #
                # THE FSM'S GOAL IS ODOM; THE PLANNER'S INPUT IS BODY. Convert
                # at every tick against the CURRENT pose — this pair with the
                # anchoring in nav_set_goal is what makes the goal a fixed
                # point in the world rather than a fixed offset from the robot.
                px, py, yaw = self._base_xy_yaw()
                dx, dy = cmd.goal_xy[0] - px, cmd.goal_xy[1] - py
                c, s_ = math.cos(-yaw), math.sin(-yaw)
                # max_wp 24 (~6 m of polyline): the route we COMMIT to, not
                # the chunk we execute — the keeper walks it slice by slice.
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
                # ROUTE COMMITMENT: a fresh A* every chunk boundary
                # swerves the robot whenever near-tied detours flip on a map
                # twitch. Keep walking the committed route unless it is
                # blocked, consumed, or the fresh plan is substantially
                # shorter. The keeper thinks in ODOM (routes must not move
                # with the robot); the drive wants BODY — convert both ways
                # against the current pose.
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
                # Execute one CHUNK of the committed route (the open-loop
                # commitment quantum), not the whole polyline. Fire-and-forget
                # on the drive side: the executor returns after submit, so the
                # facade's loops stay free for probes and HALT while it walks.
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
            # The card record (shadow mode): the deck polls it to show the card
            # with its GO button, the device polls it for the outcome. The lane
            # beacon rides along for the deck's lane pill.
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
            # coding-agent: an upper-body trajectory the device server already validated
            # against the robot model. Proposed like a nudge: it rides the same card, the same
            # human GO, the same HALT.
            if params.get("stages") is not None:
                # a STAGE CHAIN: one card per stage on one slot — its own checks,
                # the lane gate and the private store live in _propose_chain
                return self._propose_chain(params)
            rows = params.get("rows") or []
            err = self._check_rows(rows)
            if err:
                return {"status": "error", "message": err}
            # the grasp card's picture: optional, stored as it came once it passes the
            # shape check; the record of a card without one is today's, key for key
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
            self._chain = None      # a stage-less card is a chain of one: nothing to store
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
            # coding-agent: one jaw motion as its own card — proposed like the arm card,
            # run by nav_leg's GO through the drive's gripper verbs
            return self.nav_gripper(params or {})
        if action == "pixel_proposal_respond":
            # Operator verdict on the current proposal (shadow mode). "deny"
            # lets the awaiting tool return immediately instead of
            # eating the full operator-wait timeout — the fast-iteration path
            # when debugging with motion disabled.
            if not self._pixel_proposal:
                return {"status": "error", "message": "no proposal pending"}
            decision = str(params.get("decision", "deny"))
            if decision not in ("deny", "clear"):
                return {"status": "error",
                        "message": f"decision '{decision}' not allowed"}
            # ONE ATOM under the go-lock, optionally CONDITIONAL on the state
            # (final review #11): a read-then-deny caller passes
            # expect_state='proposed'; a GO that landed in between wins, and
            # the caller is told so instead of a walking robot being
            # relabelled 'denied'
            expect = params.get("expect_state")
            with self._go_lock:
                cur = self._pixel_proposal.get("state")
                if expect is not None and cur != expect:
                    return {"status": "error", "error": "state_changed",
                            "message": f"proposal is {cur!r}, not {expect!r} — "
                                       "nothing changed",
                            "proposal": self._pixel_proposal}
                # the human's REASON rides the denial (coding-agent): the
                # awaiting tool returns it verbatim, and a bare denial is the
                # thing that teaches superstition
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


#: THE GRASP CARD'S PICTURE: nav_upper_body's optional params.preview. The device server projects
#: the target and the planned jaws through the head camera's calibration; the deck draws them over
#: its own head-camera snapshot and the bag keeps them (/nav/proposal). The facade never reads the
#: block, it stores it: so it is held to one shape — these keys, all present and no other, finite
#: numbers, pixels within a frame's width and height of the frame, short strings, short lines, a
#: byte cap — and a block outside it refuses the card instead of reaching the deck. Points may be
#: null (out of the camera's view), width_mm too (the gripper reports none), lines empty.
#: docs/WIRE.md holds the contract.
PREVIEW_KEYS = ("kind", "v", "side", "w", "h", "calib_id", "text", "target_px", "grip_px",
                "tip_px", "wrist_px", "jaw_open", "jaw_closed", "approach", "width_mm",
                "waist_moved_deg", "cam")
PREVIEW_CAM_KEYS = ("t", "waist", "quat")   # the camera pose the marks were drawn for
PREVIEW_POINTS = ("target_px", "grip_px", "tip_px", "wrist_px")
PREVIEW_LINES = ("jaw_open", "jaw_closed", "approach")
PREVIEW_TEXT_MAX = 120        # characters per string
PREVIEW_LINE_MAX = 16         # points per line
PREVIEW_BYTES_MAX = 4096      # the block as JSON (a real one with both jaw brackets: ~830 B)
PREVIEW_FRAME_MAX = 8192      # pixels, the frame's width or height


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
        except OverflowError:   # an int past a float's range (10**400 is 1.2 KB of JSON)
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
    # the pose the marks were drawn for: the deck draws them over a live frame only while the
    # frame's own pose (the viewer's body tap) matches it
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
    # the FRAME's identity: one value per facade process. SLAM's frame is
    # fixed for a boot; anchor state stamped with this lets a failed
    # re-check in the SAME frame keep a valid anchor while an anchor from an older frame stays stale.
    import uuid as _uuid
    facade._boot_id = _uuid.uuid4().hex[:10]
    # Started AFTER construction so the lidar tap and plan socket both exist.
    facade._start_live_plan(getattr(facade, "_live_plan_hz", 0.0))
    # The campaign thread commands itself through the NAV port like
    # any other client — serialized with the deck, no reentrancy.
    facade.nav_port = args.nav_port
    # Ext-deadman: seeded NOW so bring-up before the first
    # deck poll cannot insta-trip a campaign started seconds later.
    facade.EXT_DEADMAN_S = float(args.ext_deadman_s)
    facade._ext_last_req = time.monotonic()
    # Capability token: loaded once; the facade holds it so its
    # OWN escalations survive the boundary — the campaign's loopback writes
    # and the drive-client's motion calls attach it.
    tok = None
    if args.auth_token_file:
        try:
            tok = Path(args.auth_token_file).expanduser() \
                .read_text().strip() or None
        except OSError:
            tok = None
        if not tok:
            # FAIL CLOSED on an explicit flag. Failing open here meant a
            # fresh Thor (`stack_ctl start facade` before groot-up ever
            # created the token) came up with every GO verb open to the
            # LAN, and the only trace was one log line. Asking for gating
            # and silently not getting it is the worst of both.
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
        # LOOPBACK BY DEFAULT. This is the FULL-AUTHORITY agent
        # socket: anything that reaches it can propose motion, and the facade
        # has exactly ONE proposal slot. Bound to 0.0.0.0 it would let any host
        # on the network become a second proposer no supervisor graph or mode
        # check could see. The device server runs ON the Thor; the deck's GO
        # path is the nav socket. --socket-tcp-bind 0.0.0.0 is the explicit,
        # logged exception.
        sock.bind(f"tcp://{args.socket_tcp_bind}:{args.socket_tcp}")
        log.info("agent socket also on tcp://%s:%d%s", args.socket_tcp_bind,
                 args.socket_tcp,
                 "" if args.socket_tcp_bind.startswith("127.") else
                 "  — NETWORK-EXPOSED full-authority socket (an exception to the loopback rule)")

    # SECOND ENDPOINT, READ-ONLY BY WHITELIST. The main REP is ipc-only and on
    # the robot, so a reader off the robot cannot reach it.
    # Rather than expose the facade over TCP (it can execute trajectories), this
    # serves a fixed set of diagnostics and refuses everything else by name.
    # The property worth having is structural: an action absent from PROBE_OK
    # cannot be reached here no matter what the caller sends, so the probe
    # channel cannot become a motion channel through a later edit elsewhere.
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

    # THREE SOCKETS, THREE THREADS. One poller served all three
    # and dispatched inline, so a slow agent action stalled everything on the
    # other two — HALT queued behind the agent's action.
    # ZMQ clients are per-thread sockets by construction (_Client), and
    # dispatch already runs from timer/watchdog threads, so serving each
    # port on its own thread adds no new class of concurrency.
    def _mark_link(params: dict) -> None:
        # THE DEADMAN'S FOOD IS PROOF THE OPERATOR'S SIDE IS ALIVE — not
        # merely proof that something is talking. Stamping on any socket
        # traffic was wrong: the deck viewer AND the device server both run
        # ON THE THOR, so their own poll loops kept the deadman fed
        # after the operator's computer went away, and a campaign walked on.
        # Only requests explicitly marked as operator-originated count:
        # the viewer marks its BROWSER-driven HTTP relays, the watchdog
        # marks its polls, and Thor-local pollers mark nothing.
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
            except Exception:  # noqa: BLE001 — a frame we cannot even address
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
            # Marked traffic feeds the deadman HERE TOO: the viewer marks its
            # browser-driven /api/nav relays — which is where GO and every
            # nav_leg arrive — and discarding
            # the mark on this branch starved the deadman. The
            # campaign's own loopback REQs carry no mark, so a walk still
            # cannot feed the deadman it is subject to.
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
                except Exception as exc:  # noqa: BLE001 — _dispatch already guards; belt
                    reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
                try:
                    _probe_send(nav_sock, _nid, _empty2, reply)
                except Exception as exc:  # noqa: BLE001 — the port must not go dark
                    log.warning("nav reply failed: %s", exc)

    def _serve_rep(cur, tag: str, allow: frozenset | None) -> None:
        """A REP socket (the agent's, or the read-only probe). Every request
        gets exactly one reply, whatever happens: a REP left in 'must send'
        would take the port down with it."""
        while True:
            try:
                raw = cur.recv()          # bytes: a bad frame is still a REQUEST
            except Exception as exc:  # noqa: BLE001
                # a REP that already holds a request cannot recv again (EFSM):
                # answer it with an error so the state machine moves on
                log.warning("%s recv failed: %s", tag, exc)
                try:
                    cur.send_json({"status": "error", "message": "malformed request"})
                except Exception:  # noqa: BLE001
                    time.sleep(0.05)      # never spin a dead socket at 100% CPU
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
                        # The token boundary covers the MAIN socket too — it
                        # binds 0.0.0.0 with no allowlist, which is exactly how
                        # a workspace skill could have approved its own motion
                        # (the critical finding).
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
