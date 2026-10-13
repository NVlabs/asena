"""Offline tests for the facade's RealObs client.

Injects synthetic Theta X frames straight into the SUB cache (no robot, no
sockets) and checks the observation contract the facade serves: pano."""
import base64
import io
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "g1_mujoco"))
from nav_facade import RealObs  # noqa: E402

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def make_obs() -> RealObs:
    """RealObs without the SUB thread — frames injected directly."""
    obs = RealObs.__new__(RealObs)
    obs._json = json
    obs._lock = threading.Lock()
    obs._frames = {}
    return obs


def synthetic_equirect_jpeg() -> bytes:
    """1920x960 panorama, distinct color per quadrant (lon 0 = forward = red)."""
    h, w = 960, 1920
    eq = np.zeros((h, w, 3), np.uint8)
    lon = (np.arange(w) / (w - 1) - 0.5) * 360.0
    eq[:, (-45 <= lon) & (lon < 45)] = (255, 0, 0)
    eq[:, (45 <= lon) & (lon < 135)] = (0, 255, 0)      # right
    eq[:, (lon >= 135) | (lon < -135)] = (0, 0, 255)    # back
    eq[:, (-135 <= lon) & (lon < -45)] = (255, 255, 0)  # left
    buf = io.BytesIO()
    Image.fromarray(eq).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_ping_and_unknown_actions():
    """RealObs serves pano (and ping) only: the crops, the depth, the 3rd-person
    view and the intrinsics of the removed observation paths are unknown."""
    obs = make_obs()
    assert obs.call("ping")["status"] == "ok"
    assert obs.call("pano")["status"] == "error"             # no frame yet
    for gone in ("capture_views", "render_view", "view_depth", "get_frame",
                 "get_intrinsics", "render_front"):
        r = obs.call(gone)
        assert r["status"] == "error" and "unknown action" in r["message"], gone


# --- freshness gate ---------------------------------------------------------
#
# Without an age check a stalled publisher serves arbitrarily old observations,
# and the only symptom is a picture that does not match what is in front of the
# robot. Measured cause on hardware: a 2K->4K resolution switch restarts the
# gstreamer pipeline and publishes nothing for 10.7 s, during which every
# observation would be the last pre-switch frame.


def test_stale_frame_is_refused_not_served():
    obs = make_obs()
    obs._frames["rgb360"] = ({"w": 1920, "h": 960, "t": time.time() - 4.0},
                             synthetic_equirect_jpeg())
    r = obs.call("pano", {})
    assert r["status"] == "error"
    assert "stale" in r["message"].lower() or "old" in r["message"].lower()


def test_fresh_frame_is_served():
    obs = make_obs()
    obs._frames["rgb360"] = ({"w": 1920, "h": 960, "t": time.time()},
                             synthetic_equirect_jpeg())
    assert obs.call("pano", {})["status"] == "ok"


def test_untimestamped_frame_is_refused():
    """Freshness that cannot be established is not freshness. Every publish
    path in stream_server.py stamps 't', so this means an unknown producer."""
    obs = make_obs()
    obs._frames["rgb360"] = ({"w": 1920, "h": 960}, synthetic_equirect_jpeg())
    r = obs.call("pano", {})
    assert r["status"] == "error" and "timestamp" in r["message"]


def test_switch_window_waits_instead_of_failing():
    """A resolution switch is an expected, self-clearing gap — so the pano
    waits for a fresh frame rather than erroring. It must still never return
    the stale one."""
    obs = make_obs()
    obs._switch_until = time.time() + 0.6
    obs._frames["rgb360"] = ({"w": 1920, "h": 960, "t": time.time() - 9.0},
                             synthetic_equirect_jpeg())
    t0 = time.time()
    r = obs.call("pano", {})
    waited = time.time() - t0
    assert waited >= 0.5, f"gave up after {waited:.2f}s instead of waiting"
    assert r["status"] == "error"      # never served the 9 s old frame


# --- pano, its ring, the listen relay ---------------------------------------


def quad_jpeg(fwd_color: tuple, floor_color: tuple | None = None) -> bytes:
    """Pano whose forward quadrant is `fwd_color`; optionally paint the
    bottom band (lat < ~-45°) so a pitched crop has something to find."""
    h, w = 960, 1920
    eq = np.zeros((h, w, 3), np.uint8)
    lon = (np.arange(w) / (w - 1) - 0.5) * 360.0
    eq[:, (-45 <= lon) & (lon < 45)] = fwd_color
    if floor_color is not None:
        eq[720:, :] = floor_color
    buf = io.BytesIO()
    Image.fromarray(eq).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _jpg(r: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(r["jpeg_b64"]))))


def test_pano_downscales_and_draws_heading_ticks():
    obs = make_obs()
    obs._frames["rgb360"] = ({"seq": 3, "t": time.time()}, quad_jpeg((60, 60, 60)))
    r = obs.call("pano", {"max_w": 512})
    assert r["status"] == "ok" and r["w"] == 512 and r["frame_id"] == 3
    img = _jpg(r)
    assert img.shape[1] == 512
    # yellow tick columns at F (0.5w), R (0.75w), L (0.25w)
    for frac in (0.5, 0.75, 0.25):
        x = int(frac * 511)
        band = img[0:14, max(0, x - 2): x + 3]
        yellow = (band[:, :, 0] > 180) & (band[:, :, 1] > 180) & (band[:, :, 2] < 120)
        assert yellow.any(), f"no tick near x={x}"


def test_pano_ring_evicts_to_its_bound():
    """The ring holds DECODED arrays (~12 MB per X5 frame, ~22 MB at Theta
    4K), so the bound is real memory on the Thor, not the compressed size
    an earlier comment claimed."""
    from nav_facade import RealObs
    obs = make_obs()
    n = RealObs._PANO_RING_MAX
    for seq in range(n + 3):
        obs._decode_ring({"seq": seq, "t": time.time()}, quad_jpeg((1, 1, 1)))
    ring = obs._ring()
    assert len(ring) == n
    assert list(ring.keys()) == list(range(3, n + 3))
    assert n <= 4, "the ring is tens of MB per entry — keep it small"


def test_listen_is_async_so_halt_stays_available():
    """The facade serves ONE request at a time, so a relay that waited out
    a 15 s recording made the whole facade — including nav_halt, whose
    entire promise is that it is always available — unresponsive for 15 s. listen starts a worker and returns; listen_result polls.
    The drive still gets the clamped 2-15 s contract and a REQ deadline
    that outlives the recording."""
    import time as _t

    from nav_facade import NavFacade
    calls = []

    class FakeDrive:
        """Mirrors the drive's async contract: listen starts and returns;
        listen_result reports running then done. Every call is FAST — the
        drive REP must never be held across a recording, because a held
        REP blocks the walk heartbeats its own deadman watches."""

        def __init__(self):
            self.t0 = None

        def call(self, action, params=None, rcv_ms=None):
            calls.append((action, params, rcv_ms))
            if action == "listen":
                self.t0 = _t.monotonic()
                return {"status": "ok", "listening": True,
                        "seconds": params["seconds"]}
            if _t.monotonic() - self.t0 < 0.2:      # still "recording"
                return {"status": "ok", "listening": True}
            return {"status": "ok", "listening": False, "text": "hello",
                    "seconds": 15.0}

    f = NavFacade.__new__(NavFacade)
    f.drive = FakeDrive()
    f._listen = {}
    t0 = _t.monotonic()
    r = f.dispatch("listen", {"seconds": 40})
    assert _t.monotonic() - t0 < 0.2, "the relay must NOT block the REP loop"
    assert r["listening"] is True and r["seconds"] == 15.0

    assert f.dispatch("listen", {})["status"] == "error", "one at a time"
    assert f.dispatch("listen_result", {})["listening"] is True

    for _ in range(80):
        _t.sleep(0.05)
        g = f.dispatch("listen_result", {})
        if not g.get("listening"):
            break
    assert g["text"] == "hello"
    action, params, rcv_ms = calls[0]
    assert action == "listen" and params["seconds"] == 15.0
    assert rcv_ms <= 10000, \
        "the start call must be FAST — a deadline sized to the recording " \
        "means the relay is holding the drive REP across it again"
    assert any(a == "listen_result" for a, _, _ in calls[1:]), \
        "the worker must POLL, not hold one REQ open"


def test_health_reads_the_rgb360_meta_bits():
    """cam_err/cam_batt already RIDE the stream meta; before health() nothing
    machine-readable consumed them — a thermal wedge was a red string in the
    deck header."""
    obs = make_obs()
    assert obs.health()["frame_age_s"] is None    # no frame yet: honest Nones
    obs._frames["rgb360"] = ({"t": time.time() - 2.0, "cam_err": "0xD80D",
                              "cam_batt": 41, "camera": "insta_x5"}, b"")
    h = obs.health()
    assert 1.8 < h["frame_age_s"] < 3.0
    assert h["cam_err"] == "0xD80D" and h["cam_batt"] == 41
    assert h["camera"] == "insta_x5"
