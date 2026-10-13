#!/usr/bin/env python3
"""A web UI for the head-OAK eye-to-hand capture: capture.py's capture with a live view
and buttons, served from the Thor's camera venv (stdlib http.server + numpy + Pillow + pyzmq +
depthai: there is no OpenCV or FastAPI in that venv).

    just groot-headcalib-web             # stops the OAK units, starts this in tmux 'headcalib'
    open http://192.168.123.166:5586      # from the Mac, on the robot LAN

Nothing here commands the robot: it reads the head camera and the drive's body wire (:5573) and
writes exactly the files capture.py writes — ~/head_calib/<stamp>_<side>/{intrinsics.json,
session.json, poses.jsonl, frames/NNN.png} and ~/head_calib/<stamp>_snap/frames/snap_NN.png — so
board.py, solve.py and install.py read them unchanged (the solve stays on the Mac). The gates are
capture.py's: the arm still (|dq| < 0.03 rad/s and a range under 0.01 rad over 0.8 s, and again
through the exposure +-0.1 s), and a new pose rotated >= 12 deg OR moved >= 5 cm from EVERY earlier
pose. One thread owns the camera and the body wire; the HTTP handlers only read what it publishes
and queue requests that it answers.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam_a  # noqa: E402
import capture as cap  # noqa: E402
from fk import ArmFK, arm_q  # noqa: E402

PORT = 5586
STILL_DQ, STILL_S, MIN_ROT_DEG, MIN_MOVE_M = 0.03, 0.8, 12.0, 0.05  # capture.py's defaults
AXIS_SPREAD_MIN = 0.2  # solve.py's consistency gate (README: "must be at least 0.2")
THUMB = (192, 120)


def frame_rgb(msg) -> np.ndarray:
    """The image capture.py saves (getCvFrame()[..., ::-1]); if this depthai build cannot convert
    without OpenCV, NV12 -> RGB in numpy with OpenCV's BT.601 video-range coefficients."""
    try:
        return msg.getCvFrame()[..., ::-1]
    except Exception:
        w, h = msg.getWidth(), msg.getHeight()
        d = np.asarray(msg.getData(), np.uint8)
        y = d[: w * h].reshape(h, w).astype(np.float32) - 16.0
        uv = d[w * h : w * h + w * h // 2].reshape(h // 2, w // 2, 2).astype(np.float32) - 128.0
        u = uv[..., 0].repeat(2, 0).repeat(2, 1)
        v = uv[..., 1].repeat(2, 0).repeat(2, 1)
        r = 1.164 * y + 1.596 * v
        g = 1.164 * y - 0.813 * v - 0.391 * u
        b = 1.164 * y + 2.018 * u
        return np.clip(np.dstack([r, g, b]), 0, 255).astype(np.uint8)


def poll_frame(oak):
    """The newest frame (t_cap on the Thor's clock, rgb) waiting in the OAK's queue, or None."""
    msg = oak.q.tryGet()
    if msg is None:
        return None
    return cam_a.t_cap(oak.dai, msg), frame_rgb(msg)


def rotvec(R) -> np.ndarray:
    """Rotation vector of a rotation matrix (scipy's as_rotvec, which this venv lacks)."""
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))
    if ang < 1e-9:
        return np.zeros(3)
    if ang < math.pi - 1e-3:
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return v / (2.0 * math.sin(ang)) * ang
    w, V = np.linalg.eigh((R + R.T) / 2.0)  # near pi: the eigenvector of eigenvalue 1
    v = V[:, int(np.argmax(w))]
    return v / np.linalg.norm(v) * ang


def axis_spread(Ts) -> float:
    """solve.axxb_check's rotation_axis_spread, from the wrist poses alone (it uses only FK)."""
    axes = []
    for i in range(len(Ts)):
        for j in range(i + 1, len(Ts)):
            rv = rotvec((np.linalg.inv(Ts[i]) @ Ts[j])[:3, :3])
            if np.linalg.norm(rv) > math.radians(5):
                axes.append(rv / np.linalg.norm(rv))
    if len(axes) < 2:
        return 0.0
    sv = np.linalg.svd(np.array(axes), compute_uv=False)
    return float(sv[1] / sv[0])


class Rig:
    """Owns the OAK and the body wire on ONE thread (run()); everything else reads `pub` and
    queues requests through call(), which this thread answers between frames."""

    def __init__(
        self,
        out_root: Path,
        body_endpoint: str = cap.BODY_WIRE,
        target: int = 20,
        oak_factory=None,
        body_factory=None,
        fk=None,
        poll=poll_frame,
    ):
        self.out_root = Path(out_root)
        self.body_endpoint = body_endpoint
        self.target = target
        self._oak_factory = oak_factory or (lambda: cap.Oak())
        self._body_factory = body_factory or (lambda: cap.Body(body_endpoint))
        self._poll = poll
        self.fk = fk or ArmFK()
        self.lock = threading.Lock()
        self.requests: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.frame = (None, None)  # (t_cap, rgb), replaced whole, read under the lock
        self.oak_info: dict = {}
        self.intr_doc = None
        self.session = None  # {dir, name, side, target}
        self.captured: list = []  # T_torso_wrist per pose
        self.poses: list = []
        self.auto = True
        self.view_side = "left"
        self.still, self.still_since, self.nearest = False, None, None
        self.dq_max = None
        self.hint = "snap the board (3 frames), then START LEFT or START RIGHT"
        self.events: deque = deque(maxlen=40)
        self.snap_dir, self.snaps = None, 0
        self.last_session = None
        self.pub: dict = {}

    # ---- the camera thread -------------------------------------------------------------------
    def run(self) -> None:
        try:
            self.oak = self._oak_factory()
            self.intr_doc = self.oak.intrinsics()
            self.oak_info = {
                "device_id": getattr(self.oak, "device_id", ""),
                "w": getattr(self.oak, "W", None),
                "h": getattr(self.oak, "H", None),
                "depthai": getattr(self.oak, "version", ""),
            }
            self.body = self._body_factory()
        except Exception as e:  # noqa: BLE001 — reported to the operator, then the process ends
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            return
        self.ready.set()
        try:
            while not self.stop.is_set():
                self._grab()
                self.body.pump(0.03)
                self._judge()
                self._serve_requests()
                if self.session and self.auto and self.still and self._diverse():
                    res = self._capture()
                    if not res.get("accepted"):
                        self._event("auto: " + res.get("reason", "refused"))
                self._publish()
        finally:
            self.oak.close()

    def _grab(self) -> None:
        got = self._poll(self.oak)
        if got is not None:
            with self.lock:
                self.frame = got

    def _side(self) -> str:
        return self.session["side"] if self.session else self.view_side

    def _judge(self) -> None:
        """capture.py's stillness rule over the last STILL_S of joint samples, continuously."""
        if self.body.age() > cap.MAX_BODY_AGE_S:
            self.still, self.still_since, self.nearest = False, None, None
            return
        win = self.body.window(STILL_S)
        if len(win) < 3:
            self.still, self.nearest = False, None
            return
        sl = cap.ARM[self._side()]
        q_arm = np.array([s[1][sl] for s in win])
        self.dq_max = float(np.max(np.abs([s[2][sl] for s in win])))
        q_range = float(np.max(q_arm.max(0) - q_arm.min(0)))
        span = win[-1][0] - win[0][0]
        if not (self.dq_max < STILL_DQ and q_range < 0.01 and span >= STILL_S * 0.8):
            self.still, self.still_since, self.nearest = False, None, None
            return
        self.still = True
        self.still_since = self.still_since or win[0][0]
        if self.session:
            q29 = np.mean([s[1] for s in win], axis=0)
            T = self.fk.wrist(self._side(), arm_q(q29, self._side()))
            self.nearest = self._nearest(T)

    def _nearest(self, T):
        """(rotation deg, move m, index) to the nearest earlier pose, by capture.py's rule."""
        if not self.captured:
            return 999.0, 999.0, None
        rots = [cap.rot_angle_deg(T[:3, :3], P[:3, :3]) for P in self.captured]
        moves = [float(np.linalg.norm(T[:3, 3] - P[:3, 3])) for P in self.captured]
        k = int(np.argmin(rots))
        return min(rots), min(moves), k

    def _diverse(self) -> bool:
        n = self.nearest
        return n is not None and not (n[0] < MIN_ROT_DEG and n[1] < MIN_MOVE_M)

    def _fresh_frame(self, not_before: float, timeout_s: float = 2.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._grab()
            with self.lock:
                t, rgb = self.frame
            if t is not None and t >= not_before:
                return t, rgb
            self.body.pump(0.01)
        return None, None

    def _capture(self) -> dict:
        """capture.py's acceptance, step for step, and its exact poses.jsonl record."""
        s = self.session
        if s is None:
            return {"accepted": False, "reason": "no session open: START LEFT or START RIGHT"}
        if not self.still:
            return {"accepted": False, "reason": "the arm is not still: hold it ~1 s"}
        side, sl = s["side"], cap.ARM[s["side"]]
        win = self.body.window(STILL_S)
        q29 = np.mean([w[1] for w in win], axis=0)
        T = self.fk.wrist(side, arm_q(q29, side))
        rot, move, k = self._nearest(T)
        if rot < MIN_ROT_DEG and move < MIN_MOVE_M:
            return {
                "accepted": False,
                "reason": f"too close to pose #{k + 1} (rotated {rot:.0f} deg, moved "
                f"{move * 100:.0f} cm): tilt or turn the board more",
            }
        still_since = self.still_since
        t_cap, rgb = self._fresh_frame(not_before=still_since + 0.1)
        if rgb is None:
            return {"accepted": False, "reason": "no fresh OAK frame; try again"}
        # the arm must be still THROUGH the exposure; the joints are taken around it
        wait_until = time.monotonic() + 0.5
        while (
            not self.body.samples or self.body.samples[-1][0] < t_cap + cap.BRACKET_S
        ) and time.monotonic() < wait_until:
            self.body.pump(0.05)
        span = self.body.between(still_since, t_cap + cap.BRACKET_S)
        around = self.body.between(t_cap - cap.BRACKET_S, t_cap + cap.BRACKET_S)
        ok = (
            len(around) >= 3
            and bool(span)
            and span[-1][0] >= t_cap + cap.BRACKET_S * 0.5
            and float(np.max(np.abs([x[2][sl] for x in span]))) < STILL_DQ
            and float(np.max(np.ptp([x[1][sl] for x in span], axis=0))) < 0.01
        )
        if not ok:
            self.still, self.still_since = False, None
            return {
                "accepted": False,
                "reason": "the arm moved (or joint data was missing) "
                "around the exposure: hold still and retry",
            }
        q29 = np.mean([x[1] for x in around], axis=0)
        dq_max = float(np.max(np.abs([x[2][sl] for x in span])))
        q_range = float(np.max(np.ptp([x[1][sl] for x in span], axis=0)))
        T = self.fk.wrist(side, arm_q(q29, side))
        idx = len(self.captured)
        name = f"frames/{idx:03d}.png"
        out = Path(s["dir"])
        cap.save_png(out / name, rgb)
        rec = {
            "image": name,
            "side": side,
            "q": q29.round(6).tolist(),
            "t_cap": t_cap,
            "t_body": float(np.mean([x[0] for x in around])),
            "dq_max": dq_max,
            "q_range": q_range,
            "n_body": len(around),
        }
        with (out / "poses.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        where = (
            "first pose"
            if idx == 0
            else (f"{rot:.0f} deg / {move * 100:.0f} cm from the nearest (#{k + 1})")
        )
        with self.lock:
            self.captured.append(T)
            self.poses.append(
                {"i": idx + 1, "where": where, "wrist": [round(float(v), 3) for v in T[:3, 3]]}
            )
        self._event(f"captured #{idx + 1}/{s['target']} — {where}")
        self.still, self.still_since, self.nearest = False, None, None
        self.body.samples.clear()
        return {"accepted": True, "i": idx + 1, "where": where}

    # ---- requests (answered on the camera thread) --------------------------------------------
    def call(self, op: str, timeout: float = 8.0, **kw):
        req = {"op": op, "kw": kw, "done": threading.Event(), "out": None}
        self.requests.put(req)
        if not req["done"].wait(timeout):
            return 504, {"error": f"{op}: the camera thread did not answer in {timeout:.0f} s"}
        return req["out"]

    def _serve_requests(self) -> None:
        while True:
            try:
                req = self.requests.get_nowait()
            except queue.Empty:
                return
            try:
                req["out"] = getattr(self, "_op_" + req["op"])(**req["kw"])
            except Exception as e:  # noqa: BLE001 — answered to the page, the thread lives on
                req["out"] = (500, {"error": f"{type(e).__name__}: {e}"})
            req["done"].set()

    def _op_start(self, side: str, target=None):
        if side not in ("left", "right"):
            return 400, {"error": "side must be left or right"}
        if self.session:
            return 409, {"error": f"session {self.session['name']} is open: FINISH it first"}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = self.out_root / f"{stamp}_{side}"
        (out / "frames").mkdir(parents=True, exist_ok=True)
        (out / "intrinsics.json").write_text(json.dumps(self.intr_doc, indent=2))
        tgt = int(target or self.target)
        args = {
            "side": side,
            "out": None,
            "target": tgt,
            "still_dq": STILL_DQ,
            "still_s": STILL_S,
            "min_rot_deg": MIN_ROT_DEG,
            "min_move_m": MIN_MOVE_M,
            "manual": False,
            "snap": 0,
            "body": self.body_endpoint,
            "ui": "calib_web",
        }
        (out / "session.json").write_text(
            json.dumps({"side": side, "started": stamp, "args": args}, indent=2)
        )
        with self.lock:
            self.session = {"dir": str(out), "name": out.name, "side": side, "target": tgt}
            self.captured, self.poses = [], []
        self.still, self.still_since, self.nearest = False, None, None
        self._event(f"session {out.name} started ({side} arm, target {tgt})")
        return 200, {"session": out.name}

    def _op_capture(self):
        res = self._capture()
        if not res.get("accepted"):
            self._event("capture refused: " + res["reason"])
        return 200, res

    def _op_snap(self):
        if self.snap_dir is None:
            d = self.out_root / f"{time.strftime('%Y%m%d-%H%M%S')}_snap"
            (d / "frames").mkdir(parents=True, exist_ok=True)
            (d / "intrinsics.json").write_text(json.dumps(self.intr_doc, indent=2))
            self.snap_dir, self.snaps = d, 0
        t, rgb = self._fresh_frame(time.time())
        if rgb is None:
            return 503, {"error": "no frame from the OAK"}
        cap.save_png(self.snap_dir / "frames" / f"snap_{self.snaps:02d}.png", rgb)
        self.snaps += 1
        self._event(f"snap {self.snaps} saved in {self.snap_dir.name} — move the board a little")
        return 200, {"snap_dir": self.snap_dir.name, "n": self.snaps}

    def _op_auto(self, on: bool):
        self.auto = bool(on)
        self._event(f"auto capture {'ON' if self.auto else 'OFF'}")
        return 200, {"auto": self.auto}

    def _op_side(self, side: str):
        if side in ("left", "right") and not self.session:
            self.view_side = side
        return 200, {"side": self._side()}

    def _op_undo(self):
        s = self.session
        if not s or not self.captured:
            return 409, {"error": "nothing to undo"}
        out = Path(s["dir"])
        lines = (out / "poses.jsonl").read_text().splitlines()
        last = json.loads(lines[-1])
        (out / last["image"]).unlink(missing_ok=True)
        (out / "poses.jsonl").write_text("".join(ln + "\n" for ln in lines[:-1]))
        with self.lock:
            self.captured.pop()
            self.poses.pop()
        self._event(f"undid #{len(self.captured) + 1}")
        return 200, {"n": len(self.captured)}

    def _op_finish(self):
        s = self.session
        if not s:
            return 409, {"error": "no session open"}
        path = Path(s["dir"]) / "session.json"
        doc = json.loads(path.read_text())
        doc.update({"ended": time.strftime("%Y%m%d-%H%M%S"), "n": len(self.captured)})
        path.write_text(json.dumps(doc, indent=2))
        snap = self.snap_dir.name if self.snap_dir else "<snap_session>"
        nxt = [
            "just groot-headcalib-pull",
            f"just groot-headcalib-board {snap} 40",
            f"just groot-headcalib-solve {s['name']} data/head_calib/{snap}/board.json",
        ]
        with self.lock:
            self.last_session = {
                "name": s["name"],
                "n": len(self.captured),
                "next": nxt,
                "axis_spread": round(axis_spread(self.captured), 3),
            }
            self.session = None
        self._event(f"session {s['name']} finished with {len(self.captured)} poses")
        return 200, self.last_session

    # ---- what the page reads -----------------------------------------------------------------
    def _event(self, text: str) -> None:
        with self.lock:
            self.events.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def _publish(self) -> None:
        s = self.session
        n = len(self.captured)
        body_age = self.body.age()
        if body_age > cap.MAX_BODY_AGE_S:
            hint = f"NO JOINT DATA (newest {body_age:.1f} s old) — is the drive unit up?"
        elif not s:
            hint = "snap the board (3 frames, move it a little between), then START LEFT or RIGHT"
        elif n >= s["target"]:
            hint = f"{n} poses: FINISH, or keep adding very different wrist orientations"
        elif not self.still:
            hint = "hold the arm still ~1 s"
        elif not self._diverse():
            rot, move, k = self.nearest if self.nearest else (0.0, 0.0, 0)
            hint = (
                f"too close to pose #{(k or 0) + 1} (rotated {rot:.0f} deg, moved "
                f"{move * 100:.0f} cm) — tilt or turn the board 30-60 deg"
            )
        else:
            hint = "capturing…" if self.auto else "press CAPTURE"
        with self.lock:
            t, _ = self.frame
            self.pub = {
                "phase": "session" if s else "idle",
                "session": s["name"] if s else None,
                "side": self._side(),
                "target": s["target"] if s else self.target,
                "n": n,
                "poses": list(self.poses[-8:]),
                "still": self.still,
                "body_age_s": None if body_age == float("inf") else round(body_age, 2),
                "dq_max": None if self.dq_max is None else round(self.dq_max, 4),
                "frame_age_s": None if t is None else round(time.time() - t, 2),
                "auto": self.auto,
                "axis_spread": round(axis_spread(self.captured), 3) if n >= 2 else None,
                "axis_spread_min": AXIS_SPREAD_MIN,
                "snap_dir": self.snap_dir.name if self.snap_dir else None,
                "snaps": self.snaps,
                "hint": hint,
                "events": list(self.events)[-30:],
                "last_session": self.last_session,
                "oak": self.oak_info,
            }

    def jpeg(self, cache: dict) -> tuple:
        """The live frame at half size as JPEG, encoded once per frame."""
        from PIL import Image

        with self.lock:
            t, rgb = self.frame
        if rgb is None:
            return None, b""
        if cache.get("t") != t:
            buf = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(rgb[::2, ::2])).save(buf, "JPEG", quality=80)
            cache.update(t=t, data=buf.getvalue())
        return t, cache["data"]

    def thumb(self, idx: int) -> bytes | None:
        from PIL import Image

        s = self.session or {}
        p = Path(s.get("dir", "")) / "frames" / f"{idx:03d}.png"
        if not s or not p.is_file():
            return None
        im = Image.open(p)
        im.thumbnail(THUMB)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=75)
        return buf.getvalue()


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Head camera calibration</title>
<style>
:root{--bg:#111418;--fg:#e8eaed;--mut:#9aa0a6;--card:#1b1f24;--ok:#1e8e3e;--warn:#e37400;
--bad:#d93025;--btn:#2b313a;--acc:#1a73e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1000px;margin:0 auto;padding:12px 16px}
h1{font-size:18px;margin:4px 0 8px}#sess{color:var(--mut);font-size:13px}
#live{width:100%;aspect-ratio:16/10;background:#000;border-radius:8px;display:block}
.strip{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
.pill{padding:8px 12px;border-radius:999px;background:var(--card);font-weight:600}
.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}
#hint{font-size:18px;font-weight:600;margin:6px 0 10px;min-height:1.4em}
.row{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0}
button{min-height:56px;padding:0 20px;border:0;border-radius:10px;background:var(--btn);
color:var(--fg);font-size:17px;font-weight:600;flex:1 1 140px;cursor:pointer}
button.pri{background:var(--acc)}button:disabled{opacity:.35;cursor:default}
#thumbs{display:flex;gap:6px;overflow-x:auto}#thumbs figure{margin:0;text-align:center;
font-size:12px;color:var(--mut)}#thumbs img{width:150px;border-radius:6px;display:block}
#log{background:var(--card);border-radius:8px;padding:8px 10px;font:12px/1.5 ui-monospace,
Menlo,monospace;white-space:pre-wrap;max-height:220px;overflow:auto}
#next{background:var(--card);border-radius:8px;padding:10px;font:13px ui-monospace,Menlo,
monospace;white-space:pre-wrap;display:none}
.hidden{display:none}
</style></head><body><main>
<h1>Head camera calibration <span id="sess"></span></h1>
<img id="live" alt="head camera, live">
<div class="strip"><span id="still" class="pill">…</span><span id="count" class="pill">…</span>
<span id="spread" class="pill">…</span><span id="age" class="pill">…</span></div>
<div id="hint"></div>
<div class="row" id="idle">
<button id="snap">SNAP BOARD</button>
<button class="pri" id="startL">START LEFT</button>
<button class="pri" id="startR">START RIGHT</button></div>
<div class="row hidden" id="act">
<button class="pri" id="capture">CAPTURE</button><button id="auto">AUTO</button>
<button id="undo">UNDO LAST</button><button id="finish">FINISH</button></div>
<div id="next"></div>
<div id="thumbs"></div>
<h1 style="font-size:15px;margin-top:14px">Log</h1><div id="log"></div>
</main><script>
const $ = id => document.getElementById(id);
let st = null, lastThumbN = -1;
async function post(path, body) {
  try {
    const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                 body: JSON.stringify(body || {})});
    const j = await r.json();
    if (j.error) note('refused: ' + j.error);
    else if (j.accepted === false) note('refused: ' + j.reason);
    poll();
    return j;
  } catch (e) { note('request failed: ' + e); }
}
let notes = [];
function note(t) { notes.push(t); notes = notes.slice(-5); render(); }
$('snap').onclick = () => post('/snap');
$('startL').onclick = () => post('/start', {side: 'left'});
$('startR').onclick = () => post('/start', {side: 'right'});
$('capture').onclick = () => post('/capture');
$('auto').onclick = () => post('/auto', {on: !(st && st.auto)});
$('undo').onclick = () => { if (confirm('Remove the last captured pose?')) post('/undo'); };
$('finish').onclick = () => { if (confirm('Finish this session?')) post('/finish'); };
function render() {
  if (!st) return;
  const s = st;
  $('sess').textContent = s.session ? '· ' + s.session + ' (' + s.side + ' arm)' : '';
  const nojd = s.body_age_s === null || s.body_age_s > 0.3;
  const p = $('still');
  p.textContent = nojd ? 'NO JOINT DATA' : (s.still ? 'STILL' : 'MOVING');
  p.className = 'pill ' + (nojd ? 'bad' : (s.still ? 'ok' : 'warn'));
  $('count').textContent = s.session ? ('poses ' + s.n + ' / ' + s.target)
                                     : ('board snaps ' + s.snaps);
  $('spread').textContent = 'axis spread ' + (s.axis_spread === null ? '–' : s.axis_spread)
                            + ' (need ≥ ' + s.axis_spread_min + ')';
  $('spread').className = 'pill' + (s.axis_spread === null ? '' :
                          (s.axis_spread >= s.axis_spread_min ? ' ok' : ' warn'));
  $('age').textContent = 'frame ' + (s.frame_age_s === null ? '–' : s.frame_age_s + ' s');
  $('hint').textContent = s.hint;
  $('idle').classList.toggle('hidden', s.phase === 'session');
  $('act').classList.toggle('hidden', s.phase !== 'session');
  $('snap').textContent = 'SNAP BOARD (' + s.snaps + ')';
  $('capture').disabled = !s.still;
  $('auto').textContent = 'AUTO: ' + (s.auto ? 'ON' : 'OFF');
  $('undo').disabled = !s.n;
  $('log').textContent = s.events.concat(notes).slice(-30).join('\\n');
  $('log').scrollTop = 1e9;
  const nx = $('next');
  if (s.last_session && s.phase === 'idle') {
    nx.style.display = 'block';
    nx.textContent = 'session ' + s.last_session.name + ': ' + s.last_session.n
      + ' poses, axis spread ' + s.last_session.axis_spread + '\\nnext, on the Mac:\\n  '
      + s.last_session.next.join('\\n  ');
  } else nx.style.display = 'none';
  if (s.phase === 'session' && s.n !== lastThumbN) {
    lastThumbN = s.n;
    const box = $('thumbs'); box.textContent = '';
    for (let i = Math.max(0, s.n - 6); i < s.n; i++) {
      const f = document.createElement('figure');
      const im = document.createElement('img'); im.src = '/thumb/' + i + '.jpg?n=' + s.n;
      const c = document.createElement('figcaption'); c.textContent = '#' + (i + 1);
      f.append(im, c); box.appendChild(f);
    }
  }
  if (s.phase !== 'session' && lastThumbN !== -1) { lastThumbN = -1; $('thumbs').textContent = ''; }
}
async function poll() {
  try { st = await (await fetch('/state', {cache: 'no-store'})).json(); render(); }
  catch (e) { $('hint').textContent = 'the calibration server does not answer'; }
}
setInterval(poll, 400); poll();
const live = $('live');
function nextFrame() { live.src = '/frame.jpg?t=' + Date.now(); }
live.onload = () => setTimeout(nextFrame, 150);
live.onerror = () => setTimeout(nextFrame, 1000);
nextFrame();
</script></body></html>
"""


def make_handler(rig: Rig):
    cache: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: the page polls
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/state":
                with rig.lock:
                    pub = dict(rig.pub)
                self._json(200, pub)
            elif path == "/frame.jpg":
                t, data = rig.jpeg(cache)
                if t is None:
                    self._json(503, {"error": "no frame yet"})
                else:
                    self._send(200, data, "image/jpeg", {"X-Frame-T": f"{t:.3f}"})
            elif path.startswith("/thumb/") and path.endswith(".jpg"):
                try:
                    data = rig.thumb(int(path[len("/thumb/") : -len(".jpg")]))
                except ValueError:
                    data = None
                if data is None:
                    self._json(404, {"error": "no such frame"})
                else:
                    self._send(200, data, "image/jpeg")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except json.JSONDecodeError:
                return self._json(400, {"error": "body is not JSON"})
            ops = {
                "/start": ("start", {"side": body.get("side"), "target": body.get("target")}),
                "/capture": ("capture", {}),
                "/snap": ("snap", {}),
                "/auto": ("auto", {"on": body.get("on", True)}),
                "/side": ("side", {"side": body.get("side")}),
                "/undo": ("undo", {}),
                "/finish": ("finish", {}),
            }
            if path not in ops:
                return self._json(404, {"error": "not found"})
            op, kw = ops[path]
            code, out = rig.call(op, **kw)
            self._json(code, out)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--body", default=cap.BODY_WIRE)
    ap.add_argument("--out-root", type=Path, default=Path.home() / "head_calib")
    ap.add_argument("--target", type=int, default=20)
    a = ap.parse_args(argv)
    holders = cap.oak_holders()
    if holders:
        print("[calib_web] the OAK is held by another process (access is exclusive):")
        for line in holders:
            print("            " + line)
        print("            stop it first: just groot-oak-stop")
        return 2
    a.out_root.mkdir(parents=True, exist_ok=True)
    rig = Rig(a.out_root, a.body, target=a.target)
    worker = threading.Thread(target=rig.run, name="rig", daemon=True)
    worker.start()
    rig.ready.wait(30)
    if rig.error or not rig.ready.is_set():
        print(f"[calib_web] the camera did not open: {rig.error or 'timeout'}")
        return 1
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(rig))
    srv.daemon_threads = True

    def _stop(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _stop)
    print(
        f"[calib_web] OAK {rig.oak_info.get('device_id')} {rig.oak_info.get('w')}x"
        f"{rig.oak_info.get('h')} depthai {rig.oak_info.get('depthai')} -> {a.out_root}"
    )
    print(f"[calib_web] open http://192.168.123.166:{a.port} (body wire {a.body})", flush=True)
    try:
        srv.serve_forever()
    finally:
        rig.stop.set()
        worker.join(5)
        srv.server_close()
        print("[calib_web] stopped; the camera is closed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
