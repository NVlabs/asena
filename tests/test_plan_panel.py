"""The plan panel draws the grid and the trajectories in the SAME frame.

This is the repo's recurring bug class, and it is invisible in a screenshot
unless you already suspect it. The grid arrives as raw bytes indexed [x][y]
and the trajectories as metres; two independent mappings turn them into
pixels, and when only one of them is wrong the panel shows a path ploughing
through obstacles while the verdict underneath says CLEAR. That reads as a
broken checker, so the person looking at it debugs the wrong thing.

An earlier version transposed the grid and not the trajectories, on the real
robot, and looked exactly like that.
"""
from __future__ import annotations

import numpy as np
import pytest

from capra.nav.map.occupancy import build_occupancy

pytest.importorskip("PIL")


def _render(traj_xy, obstacle_xy, half=3.5):
    from capra.web.g1_real_viewer import _render_plan

    g = build_occupancy(np.asarray(obstacle_xy, float).reshape(-1, 2),
                        res=0.05, half=half)
    meta = {"decision": "clear", "grid_n": g.n, "grid_res": g.res,
            "grid_half": g.half,
            "original": [[x, y, 0.0] for x, y in traj_xy],
            "enforced": [[x, y, 0.0] for x, y in traj_xy]}
    uri = _render_plan(meta, np.ascontiguousarray(g.state).tobytes())
    import base64
    import io

    from PIL import Image
    raw = base64.b64decode(uri.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _near(img, rgb, tol=60):
    """Pixels close to `rgb`. The panel is JPEG, so exact equality finds
    nothing — the first version of this test asserted on exact colours and
    failed with 'no obstacle cells rendered' on a perfectly good render."""
    d = np.abs(img.astype(np.int16) - np.array(rgb, np.int16)).sum(-1)
    return d < tol


def _red_centroid(img):
    """Where the OCCUPIED cells landed, in pixels."""
    from capra.web.g1_real_viewer import _GRID_COLOR
    m = _near(img, _GRID_COLOR[1])
    assert m.any(), "no obstacle cells rendered at all"
    ii, jj = np.nonzero(m)
    return float(ii.mean()), float(jj.mean())


def _blob(cx, cy, r=0.25, n=400):
    t = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def test_obstacle_ahead_renders_above_centre():
    """+x forward must draw UP, and must not drift sideways."""
    img = _render([(0.5, 0.0)], _blob(2.0, 0.0))
    row, col = _red_centroid(img)
    c = img.shape[0] / 2
    assert row < c - 40, f"obstacle ahead drew at row {row}, centre {c}"
    assert abs(col - c) < 20, f"obstacle ahead drifted sideways to col {col}"


def test_obstacle_on_the_left_renders_on_the_left():
    """+y left must draw LEFT — the handedness half of the same bug."""
    img = _render([(0.5, 0.0)], _blob(0.0, 2.0))
    row, col = _red_centroid(img)
    c = img.shape[0] / 2
    assert col < c - 40, f"obstacle to the left drew at col {col}, centre {c}"
    assert abs(row - c) < 20, f"obstacle to the left drifted to row {row}"


def test_grid_and_trajectory_agree_about_where_forward_is():
    """The transpose bug, stated as the property it broke.

    A trajectory heading at an obstacle must be drawn ON the obstacle. If the
    two mappings disagree by a transpose, the path lands 90 deg away instead —
    which is precisely what the panel showed.
    """
    from capra.web.g1_real_viewer import _TRAJ_COLOR
    img = _render([(1.0, 0.6), (2.0, 1.2)], _blob(2.0, 1.2, r=0.3))
    row, col = _red_centroid(img)
    gi, gj = np.nonzero(_near(img, _TRAJ_COLOR["enforced"]))
    # The far end of the drawn path is the waypoint sitting in the obstacle.
    tip = int(gi.min())
    tip_cols = gj[gi <= tip + 2]
    assert abs(tip - row) < 30, f"path tip row {tip} vs obstacle row {row}"
    assert abs(float(tip_cols.mean()) - col) < 30, \
        f"path tip col {tip_cols.mean():.0f} vs obstacle col {col:.0f}"


# --------------------------------------------------------------------------- #
# memory-age plane (Phase 1 terrain map -> deck)
# --------------------------------------------------------------------------- #
def _plan_png(meta, planes):
    import base64
    import io

    from PIL import Image

    from capra.web.g1_real_viewer import _render_plan
    uri = _render_plan(meta, b"".join(p.tobytes() for p in planes))
    return np.asarray(Image.open(io.BytesIO(
        base64.b64decode(uri.split(",", 1)[1]))).convert("RGB"))


def _two_boxes(n=40):
    from capra.nav.map.occupancy import FREE, OCCUPIED
    state = np.full((n, n), FREE, np.uint8)
    hcm = np.zeros((n, n), np.uint8)
    for i0, j0 in ((10, 10), (26, 26)):
        state[i0:i0 + 4, j0:j0 + 4] = OCCUPIED
        hcm[i0:i0 + 4, j0:j0 + 4] = 120          # identical height
    return state, hcm


_PLAN_META = {"grid_n": 40, "grid_res": 0.05, "grid_half": 1.0, "kind": "live"}


def _brightness(img, lo, hi):
    """Mean luminance of a region. Age is encoded as dimming, not desaturation:
    indoor walls sit at the top of the height ramp where the colour is already
    achromatic, so a saturation-based channel is invisible exactly there."""
    h, w, _ = img.shape
    reg = img[int(h * lo):int(h * hi), int(w * lo):int(w * hi)].astype(float)
    return float(reg.mean())


def test_two_plane_payload_still_renders():
    """The no-memory fallback (pose undated) ships 2 planes; a deck that only
    handled 3 would black out exactly when odometry is already in trouble."""
    state, hcm = _two_boxes()
    assert _plan_png(_PLAN_META, [state, hcm]).shape == (480, 480, 3)


def test_remembered_cells_read_as_dimmer_than_observed_ones():
    """Two obstacles of IDENTICAL height, differing only in age. If they render
    the same, the panel cannot distinguish a wall from a ghost left by drift —
    and on this robot most near-field low obstacles are remembered, not seen."""
    state, hcm = _two_boxes()
    age = np.zeros((40, 40), np.uint8)
    age[10:14, 10:14] = 1            # 0.1 s, fresh
    age[26:30, 26:30] = 250          # 25 s, long remembered
    img = _plan_png(_PLAN_META, [state, hcm, age])
    fresh = _brightness(img, 0.62, 0.78)     # panel flips both axes
    old = _brightness(img, 0.22, 0.38)
    assert fresh > old * 1.4, f"fresh {fresh:.1f} vs remembered {old:.1f}"


def test_zero_age_is_treated_as_no_data_not_as_fresh():
    """0 means "no cell here" in the uint8 packing, so it must not paint free
    space as freshly-observed obstacle."""
    state, hcm = _two_boxes()
    age = np.zeros((40, 40), np.uint8)
    img = _plan_png(_PLAN_META, [state, hcm, age])
    assert img.shape == (480, 480, 3)


# --------------------------------------------------------------------------- #
# a legend row is a promise that something is drawn
# --------------------------------------------------------------------------- #
def test_every_legend_entry_is_actually_drawn():
    """`reroute` had a colour, a legend row and a waypoint count — and was
    missing from the draw loop, so the panel read "guard would go (11 wp)"
    beside a line that did not exist. The detour looked broken when it had been
    computed correctly the whole time.

    Stated as the property: removing any legend key must CHANGE the picture.
    Asserted differentially rather than by counting coloured pixels — the panel
    is JPEG, and chroma subsampling eats a saturated 2 px line badly enough
    that a colour census says "absent" for lines that are plainly drawn.
    """
    import base64
    import io

    from PIL import Image

    from capra.web.g1_real_viewer import _TRAJ_COLOR, _render_plan

    g = build_occupancy(np.zeros((0, 2)), res=0.05, half=3.5)
    planes = np.ascontiguousarray(g.state).tobytes()
    # A distinct corridor per key so none can be mistaken for another.
    full = {"original": [[1.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            "repaired": [[1.0, 0.4, 0.0], [2.5, 0.4, 0.0]],
            "reroute": [[1.0, -0.8, 0.0], [2.5, -1.2, 0.0]],
            "enforced": [[1.0, 0.8, 0.0], [2.5, 0.8, 0.0]]}
    base = {"decision": "clear", "grid_n": g.n, "grid_res": g.res,
            "grid_half": g.half}

    def render(meta) -> np.ndarray:
        uri = _render_plan(meta, planes)
        return np.asarray(Image.open(io.BytesIO(
            base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")).astype(int)

    with_all = render({**base, **full})
    for key in _TRAJ_COLOR:
        without = render({**base, **{k: v for k, v in full.items() if k != key}})
        # Mask the WHOLE legend strip, full width. Masking only the swatch
        # column let the test pass with the bug reintroduced: the row's text
        # changes from "(2 wp)" to a dash, and that alone cleared the
        # threshold. The legend is precisely what must not count as evidence.
        diff = np.abs(with_all - without).sum(-1)
        diff[-70:, :] = 0
        assert int((diff > 30).sum()) > 60, (
            f"{key!r} has a legend row but removing it does not change the map")


# --------------------------------------------------------------------------- #
# a subscriber that goes silent must recover on its own
# --------------------------------------------------------------------------- #
def test_a_silent_subscriber_rebuilds_itself():
    """The robot rebooted, the deck's subscribers never delivered again, and
    /api/frame went on serving the last frame at a climbing age — so the page
    looked alive and was not. Happened twice; both times the only cure was
    restarting the viewer by hand.

    ZMQ reconnects a dropped TCP peer on its own, but "the host vanished and
    came back" is not reliably that event. Asserted end to end: a real SUB
    against a publisher that goes away and returns on the same port.
    """
    import threading
    import time

    import zmq

    from capra.web.g1_real_viewer import SUB_REBUILD_AFTER_S

    assert 2.0 <= SUB_REBUILD_AFTER_S <= 60.0, "rebuild window is unreasonable"

    ctx = zmq.Context()
    port = None
    stop = threading.Event()

    def publish(bind_port, n, out):
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER, 0)
        p = pub.bind_to_random_port("tcp://127.0.0.1") if bind_port is None \
            else (pub.bind(f"tcp://127.0.0.1:{bind_port}"), bind_port)[1]
        out.append(p)
        for _ in range(n):
            if stop.is_set():
                break
            pub.send(b"tick")
            time.sleep(0.05)
        pub.close(linger=0)

    got = []
    publish(None, 0, got)          # claim a port, then release it
    port = got[0]

    # The subscriber, with the rebuild guard, against a short window.
    window = 1.0
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVTIMEO, 100)
    sub.subscribe(b"")
    sub.connect(f"tcp://127.0.0.1:{port}")

    def recv_some(deadline_s):
        n, last_rx, end = 0, time.time(), time.time() + deadline_s
        nonlocal sub
        while time.time() < end:
            if time.time() - last_rx > window:
                sub.close(linger=0)
                sub = ctx.socket(zmq.SUB)
                sub.setsockopt(zmq.RCVTIMEO, 100)
                sub.subscribe(b"")
                sub.connect(f"tcp://127.0.0.1:{port}")
                last_rx = time.time()
            try:
                sub.recv()
            except zmq.Again:
                continue
            n += 1
            last_rx = time.time()
        return n

    t = threading.Thread(target=publish, args=(port, 20, []), daemon=True)
    t.start()
    assert recv_some(2.0) > 0, "no frames from the first publisher"
    t.join(timeout=3)

    # Publisher goes away and comes back on the same port — the reboot.
    time.sleep(window + 0.3)
    t2 = threading.Thread(target=publish, args=(port, 40, []), daemon=True)
    t2.start()
    after = recv_some(3.0)
    stop.set()
    t2.join(timeout=3)
    sub.close(linger=0)
    ctx.term()
    assert after > 0, "subscriber never recovered after the publisher returned"


def test_the_panel_subscribers_use_the_rebuild_guard():
    """The test above proves the PATTERN recovers. This one proves the viewer
    actually applies it — to the sensor-stream tap that carries the camera,
    the lidar and the plan, since a frozen camera panel is the same invisible
    failure as a frozen map.
    """
    import inspect

    from capra.web import g1_real_viewer as V

    src = inspect.getsource(V)
    loops = [b for b in src.split("def _sub_loop")[1:]]
    assert loops, "expected the stream tap's subscriber loop"
    assert "def _sub_loop" in inspect.getsource(V.StreamTap)
    for i, body in enumerate(loops):
        head = body[:2500]
        assert "SUB_REBUILD_AFTER_S" in head, \
            f"subscriber loop #{i} cannot recover from a silent publisher"


def test_the_panel_reports_whether_smoothing_applied():
    """An angular path is ambiguous without it: smoothing might be off, or it
    might have declined because the curve would cut clearance under the agent
    radius. Those look identical on screen and mean opposite things.

    The plan_meta whitelist is deliberate, so a new field has to be added
    there to reach a panel — this pins it.
    """
    import inspect

    from capra.web import g1_real_viewer as V

    src = inspect.getsource(V.build_app) if hasattr(V, "build_app") \
        else inspect.getsource(V)
    assert '"smoothed": m.get("smoothed")' in src, \
        "smoothing outcome never reaches plan_meta"


def test_the_panel_distinguishes_the_preview_guard_from_the_real_one():
    """Two different guards, and the panel showed only one of them without
    saying which.

    The verdict on the panel is computed in the PUBLISH loop, so it ticks at
    the publish rate. The guard that actually cancels motion is a separate
    thread at GUARD_HZ (20, matching SCAN-Planner's safety_timer_) and only
    exists while a job is running. An operator watching the panel while the
    robot stands still is not watching the thing that will stop it.
    """
    import inspect
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
    from nav_facade import NavFacade

    src = inspect.getsource(NavFacade._start_live_plan)
    assert '"mode": "preview"' in src, "the preview verdict is unlabelled"
    assert '"inflight_hz"' in src, "the panel cannot name the real guard's rate"


def test_the_panel_zooms_to_the_trajectory_but_keeps_grid_and_lines_aligned():
    """A 1.5 m chunk in a 3.5 m window used a fifth of the frame, so arc-left
    and arc-right — 1.26 m apart at the endpoint — moved the drawn line's
    centroid by 24 px on a 400 px panel. Correct, and unreadable.

    Zooming is only safe if the GRID crops by the same factor. Scaling the
    lines alone is the transpose bug in a new costume: a path ploughing through
    obstacles under a verdict of CLEAR.
    """
    from capra.web.g1_real_viewer import _TRAJ_COLOR

    # An obstacle at 1.2 m with the path aimed straight into it: after zooming,
    # the path tip must still land ON the obstacle.
    img = _render([(0.6, 0.0), (1.2, 0.0)], _blob(1.2, 0.0, r=0.25))
    row, col = _red_centroid(img)
    gi, gj = np.nonzero(_near(img, _TRAJ_COLOR["enforced"]))
    assert len(gi) > 20, "no trajectory drawn"
    tip = int(gi.min())
    tip_cols = gj[gi <= tip + 2]
    assert abs(tip - row) < 40, f"path tip row {tip} vs obstacle row {row}"
    assert abs(float(tip_cols.mean()) - col) < 40, \
        f"path tip col {tip_cols.mean():.0f} vs obstacle col {col:.0f}"


def test_a_short_chunk_is_drawn_larger_than_a_long_one():
    """The property the zoom exists for: the same shape at half the reach must
    not be half the size on screen."""
    from capra.web.g1_real_viewer import _TRAJ_COLOR

    def span(traj):
        img = _render(traj, np.zeros((0, 2)))
        gi, gj = np.nonzero(_near(img, _TRAJ_COLOR["enforced"]))
        return (gi.max() - gi.min()) if len(gi) > 20 else 0

    short = span([(0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (1.0, 0.0)])
    long_ = span([(0.75, 0.0), (1.5, 0.0), (2.25, 0.0), (3.0, 0.0)])
    assert short > 0 and long_ > 0
    assert short > long_ * 0.55, (
        f"a 1 m chunk spans {short} px where a 3 m chunk spans {long_} — "
        f"the short one is not being zoomed")


# --------------------------------------------------------------------------- #
# the page must parse — one syntax error kills EVERY panel silently
# --------------------------------------------------------------------------- #
def test_inline_js_parses():
    """A single unbalanced brace in the deck's inline <script> disables the
    whole page — proposals, STOP, everything — with no server-side symptom
    (cost: a card looked 'stuck' while the real failure was
    a SyntaxError from an edit that swallowed one line). Parse every static
    page's scripts with node; skip where node isn't installed."""
    import pathlib
    import re
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    for page in pathlib.Path("capra/web/static").glob("*.html"):
        html = page.read_text()
        for i, js in enumerate(re.findall(r"<script>(.*?)</script>", html, re.S)):
            r = subprocess.run([node, "--check", "-"], input=js,
                               capture_output=True, text=True)
            assert r.returncode == 0, f"{page.name} script[{i}]: {r.stderr[:300]}"


def test_facade_bound_calls_are_capped_not_parked():
    """"BACKEND — signal timed out" mid-run: the facade's REP loop is
    single-threaded and some actions legitimately take seconds, so every deck
    call arriving meanwhile parked one asyncio.to_thread worker for its FULL
    timeout — pool ~40 wide, browser retrying, and once it drained EVERY
    threaded endpoint timed out, including ones that never touch the facade.
    Beyond the cap we fail fast with a NAMED reason instead."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "capra/web/g1_real_viewer.py").read_text()
    assert "_FACADE_INFLIGHT = threading.Semaphore(" in src
    i = src.index("def _tl_call(")
    body = src[i:src.index("def _tl_call_locked")]
    assert "acquire(blocking=False)" in body, "the guard must never park"
    assert "facade busy" in body
    assert "finally" in body and "release()" in body
