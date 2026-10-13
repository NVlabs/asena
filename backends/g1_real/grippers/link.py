"""A client's handle on one gripper service — the drive server holds one per side.

    link = GripperLink("right", token=gate_token)   # tcp://127.0.0.1:5575 / :5576
    link.start()                  # telemetry cache + a ping every second (the motion deadman)
    link.call("close", {"hold_nm": 0.4}, token=True)   # a reply dict, never an exception
    link.submit("close", {...}, token=True)  # the same, in order, on the link's worker thread
    link.fire("halt", {"seq": 7})  # retried in the background until acknowledged, never blocks
    link.state()                  # the latest snapshot, its age, a stale flag, the last command,
                                  # the last fire and whether the service acknowledged it yet

Every call opens its own REQ socket, so a timed-out request never wedges the next one, and any
thread may call. The service may not answer for up to ~1 s while it enables or disables the
motor; a request sent meanwhile is still delivered and handled afterwards. `fire` therefore
retries a stop tier until the service acknowledges it (FIRE_FOR_S), so a halt is not lost to a
busy second.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

PORTS = {"right": (5575, 5576), "left": (5577, 5578)}
CALL_TIMEOUT_S = 0.3
SUBMIT_TIMEOUT_S = 2.0  # a submitted command may wait out the service's ~1 s enable
FIRE_TIMEOUT_S = 0.15
FIRE_FOR_S = 1.5
PING_S = 1.0
STALE_S = 1.0


class GripperLink:
    def __init__(self, side: str, host: str = "127.0.0.1", token: str | None = None,
                 endpoints: tuple[str, str] | None = None, ctx=None):
        import zmq

        self.side = side
        rep, pub = PORTS[side]
        self.req_ep, self.pub_ep = endpoints or (f"tcp://{host}:{rep}", f"tcp://{host}:{pub}")
        self.token = token
        self.ctx = ctx or zmq.Context.instance()
        self._lock = threading.Lock()
        self._snap: dict | None = None
        self._snap_t: float | None = None
        self._events: deque = deque(maxlen=64)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._work: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self.last_command: dict | None = None
        #: the newest stop stamp this link has fired: a queued motion authorized before it is
        #: dropped here, before it is sent — even if the service restarted meanwhile and forgot
        self.max_seq = 0
        #: the last fire and its acknowledgement: {action,
        #: seq, t_sent, t_ack | None} — t_ack is the wall time the service replied ok, None until
        #: then. A fire is retried in the background for up to FIRE_FOR_S, so a caller that read
        #: fresh telemetry after firing a release had no proof the release had reached the
        #: service yet (the facade's release watcher judged READY off a pre-release frame); the
        #: ack is that proof. Written by fire()'s thread under the lock, read by state().
        self.last_fire: dict | None = None

    # ---- requests
    def call(self, action: str, params: dict | None = None, token: bool = False,
             timeout_s: float = CALL_TIMEOUT_S) -> dict:
        import zmq

        body = dict(params or {})
        if token and self.token:
            body["token"] = self.token
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        s.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
        try:
            s.connect(self.req_ep)
            s.send_json({"action": action, "params": body})
            return s.recv_json()
        except zmq.Again:
            return {"status": "error", "reason": f"{self.side} gripper service not answering "
                                                 f"({action}, {timeout_s:.2f} s)"}
        except Exception as e:  # noqa: BLE001 — a link never raises into its caller
            return {"status": "error", "reason": f"{self.side} gripper link: {type(e).__name__}: {e}"}
        finally:
            s.close()

    def submit(self, action: str, params: dict | None = None, token: bool = False) -> None:
        """Queue a command for the link's worker thread: sent in order, one at a time, waiting up
        to SUBMIT_TIMEOUT_S for the reply; the caller never blocks (the drive's REP thread stays
        free for stops). The outcome lands in `last_command` (and in state())."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._work_loop, name=f"gripper-{self.side}-cmd",
                                            daemon=True)
            self._worker.start()
        self._work.put((action, dict(params or {}), token, time.time()))

    def _work_loop(self) -> None:
        while not self._stop.is_set():
            try:
                action, params, token, t = self._work.get(timeout=0.2)
            except queue.Empty:
                continue
            epoch = params.get("epoch")
            with self._lock:
                stale = isinstance(epoch, int) and epoch < self.max_seq
            if stale:
                r = {"status": "refused", "reason": "stale: a stop came after it was authorized "
                                                    "(not sent)"}
            else:
                r = self.call(action, params, token=token, timeout_s=SUBMIT_TIMEOUT_S)
            with self._lock:
                self.last_command = {"action": action, "epoch": params.get("epoch"),
                                     "status": r.get("status"),
                                     "reason": r.get("reason", ""), "t": round(t, 3)}

    def fire(self, action: str, params: dict | None = None) -> threading.Thread:
        """Send a stop tier (halt / stop / kill / release) in the background, retrying until the
        service acknowledges it or FIRE_FOR_S passes. Never blocks, never raises."""

        seq = (params or {}).get("seq")
        rec = {"action": action, "seq": seq if isinstance(seq, int) else None,
               "t_sent": round(time.time(), 3), "t_ack": None}
        with self._lock:
            if isinstance(seq, int):
                self.max_seq = max(self.max_seq, seq)
            self.last_fire = rec

        def run():
            end = time.monotonic() + FIRE_FOR_S
            while time.monotonic() < end:
                if self.call(action, params, timeout_s=FIRE_TIMEOUT_S).get("status") == "ok":
                    with self._lock:
                        rec["t_ack"] = round(time.time(), 3)  # the ack of THIS fire's record
                    return
                time.sleep(0.02)

        t = threading.Thread(target=run, name=f"gripper-{self.side}-{action}", daemon=True)
        t.start()
        return t

    # ---- telemetry
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"gripper-{self.side}-sub",
                                        daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import zmq

        sub = self.ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RCVTIMEO, 200)
        sub.setsockopt(zmq.SUBSCRIBE, b"gripper")
        sub.setsockopt(zmq.SUBSCRIBE, b"event")
        sub.connect(self.pub_ep)
        last_ping = 0.0
        try:
            while not self._stop.is_set():
                try:
                    topic, body = sub.recv_multipart()
                    msg = json.loads(body)
                    with self._lock:
                        if topic == b"gripper":
                            self._snap, self._snap_t = msg, time.monotonic()
                        else:
                            self._events.append(msg)
                except zmq.Again:
                    pass
                except (ValueError, TypeError):
                    pass
                if time.monotonic() - last_ping >= PING_S:
                    last_ping = time.monotonic()
                    self.call("ping", timeout_s=0.2)  # keeps the service's motion deadman fed
        finally:
            sub.close()

    def state(self) -> dict:
        with self._lock:
            snap, t, last = self._snap, self._snap_t, self.last_command
            fire = None if self.last_fire is None else dict(self.last_fire)
        if snap is None:
            return {"side": self.side, "state": "UNKNOWN", "stale": True, "age_s": None,
                    "reason": "no telemetry from the gripper service", "last_command": last,
                    "last_fire": fire}
        age = time.monotonic() - t
        return {**snap, "age_s": round(age, 2), "stale": age > STALE_S, "last_command": last,
                "last_fire": fire}

    def events(self) -> list[dict]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    def close(self) -> None:
        self._stop.set()
