"""calib_web.py serves capture.py's capture with a live view and
buttons. Against a fake camera and a fake body wire (the REAL ArmFK and capture.py's own Body
methods): the gates refuse a moving arm and a repeated pose and accept a rotated one, the session
files are capture.py's, auto mode captures a still pose once, undo and finish work, and the page
needs nothing from the internet."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

HC = Path(__file__).resolve().parents[1] / "backends/g1_real/head_calib"
sys.path.insert(0, str(HC))
import calib_web as cw  # noqa: E402
import capture as cap  # noqa: E402

KEYS = ["image", "side", "q", "t_cap", "t_body", "dq_max", "q_range", "n_body"]


class FakeOak:
    W, H, device_id, version = 1280, 800, "FAKE", "3.8.0"

    def intrinsics(self):
        return {
            "K": [[563.4, 0, 643.6], [0, 563.2, 390.5], [0, 0, 1]],
            "dist": [0.0] * 14,
            "model": "Perspective",
            "device_id": "FAKE",
            "frame_geometry": None,
        }

    def close(self):
        self.closed = True


def fake_poll(oak):
    return time.time(), np.zeros((800, 1280, 3), np.uint8)


class FakeBody(cap.Body):
    """capture.Body's window/between/age over samples this feeder writes at 100 Hz."""

    def __init__(self):
        self.samples, self.q, self.dq, self.t_last = (
            deque(maxlen=400),
            np.zeros(29),
            np.zeros(29),
            time.time(),
        )

    def pump(self, wait_s=0.0):
        time.sleep(wait_s)
        while self.t_last + 0.01 <= time.time():
            self.t_last += 0.01
            self.samples.append((self.t_last, self.q.copy(), self.dq.copy()))


@pytest.fixture
def served(tmp_path):
    body = FakeBody()
    rig = cw.Rig(tmp_path, oak_factory=FakeOak, body_factory=lambda: body, poll=fake_poll)
    rig.auto = False
    th = threading.Thread(target=rig.run, daemon=True)
    th.start()
    assert rig.ready.wait(10) and not rig.error
    srv = ThreadingHTTPServer(("127.0.0.1", 0), cw.make_handler(rig))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(p):
        with urllib.request.urlopen(base + p) as r:
            return r.status, r.headers, r.read()

    def post(p, b=None):
        req = urllib.request.Request(
            base + p,
            data=json.dumps(b or {}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    time.sleep(1.0)
    yield rig, body, get, post, tmp_path
    srv.shutdown()
    rig.stop.set()
    th.join(3)
    assert rig.oak.closed


def state(get):
    return json.loads(get("/state")[2])


def test_the_page_and_the_live_frame(served):
    rig, body, get, post, root = served
    s, _, page = get("/")
    for label in (
        b"SNAP BOARD",
        b"START LEFT",
        b"START RIGHT",
        b"CAPTURE",
        b"UNDO LAST",
        b"FINISH",
        b"/frame.jpg",
    ):
        assert label in page
    assert b"http://" not in page and b"https://" not in page and b"innerHTML" not in page
    s, h, jpg = get("/frame.jpg")
    assert s == 200 and jpg[:2] == b"\xff\xd8" and float(h["X-Frame-T"]) > 0


def test_gates_files_undo_auto_and_finish(served):
    rig, body, get, post, root = served
    assert post("/snap")[1]["n"] == 1
    code, out = post("/start", {"side": "left"})
    assert code == 200 and post("/start", {"side": "right"})[0] == 409
    sess = root / out["session"]
    body.dq[15:22] = 0.2
    time.sleep(1.0)
    moving = post("/capture")[1]
    assert moving == {"accepted": False, "reason": "the arm is not still: hold it ~1 s"}
    body.dq[:] = 0
    time.sleep(1.3)
    assert post("/capture")[1]["accepted"] is True
    time.sleep(1.3)
    again = post("/capture")[1]
    assert again["accepted"] is False and again["reason"].startswith("too close to pose #1")
    body.q[19], body.q[20] = 0.6, 0.5
    time.sleep(1.4)
    assert post("/capture")[1]["accepted"] is True
    lines = (sess / "poses.jsonl").read_text().splitlines()
    assert len(lines) == 2 and list(json.loads(lines[0])) == KEYS
    assert json.loads(lines[1])["image"] == "frames/001.png" and (sess / "frames/001.png").is_file()
    assert post("/undo")[1] == {"n": 1}
    assert not (sess / "frames/001.png").exists()
    assert len((sess / "poses.jsonl").read_text().splitlines()) == 1
    post("/auto", {"on": True})
    body.q[16] = -0.5
    time.sleep(3.0)
    assert state(get)["n"] == 2
    time.sleep(2.0)
    assert state(get)["n"] == 2, "one still pose is captured once"
    fin = post("/finish")[1]
    assert fin["n"] == 2 and fin["next"][0] == "just groot-headcalib-pull"
    doc = json.loads((sess / "session.json").read_text())
    assert doc["side"] == "left" and doc["n"] == 2 and "ended" in doc
    assert (sess / "intrinsics.json").is_file()


def test_axis_spread_matches_the_solves_rule():
    """Rotations about one axis give no spread; about two axes they do (solve.axxb_check)."""

    def T(axis, ang):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        M = np.eye(4)
        M[:3, :3] = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        return M

    one = [T([0, 0, 1], a) for a in (0.0, 0.4, 0.8, 1.2)]
    two = one + [T([1, 0, 0], 0.5), T([1, 0, 0], 0.9)]
    assert cw.axis_spread(one) < 1e-6 and cw.axis_spread(two) >= 0.2
