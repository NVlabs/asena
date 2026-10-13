""": the head camera's picture and pins (capra/device/head_view.py), and the
head_look tool that shows them (capra/device/tools.py).

The window math must be exact, because the agent reads a pixel off the rulers and hands it to
point_to_3d: a dot read off the ATTACHED picture (_attach's JPEG q80 included) has to map back to
the camera pixel it was drawn at. The pins must refuse by name, and body_moved must refuse what it
cannot compare rather than pass it.

head_look pins the frame the agent saw, never an older one it did not: a look waits for a frame
captured after the call, prefers the newest with its depth, and keeps the body sample of its
capture time. Without a calibration the picture still comes and pointing is refused; a
picture that was not attached is said. The head tools ride the raw arm only, and only with an
OAK wire; nothing they say names a tool the lane withholds.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from capra.device import head_view as hv  # noqa: E402
from capra.device.tools import Toolbox  # noqa: E402
from capra.sensors import head_oak_calib as hoc  # noqa: E402
from capra.sensors import oak_geometry as og  # noqa: E402
from capra.sensors.oak import OAK_DIST  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


# ---- the window ------------------------------------------------------------------------------


def test_window_whole_frame_is_the_picture_at_0_6():
    win = hv.window(None)
    assert (win.u0, win.v0, win.w, win.h, win.s) == (0.0, 0.0, 1280.0, 800.0, 0.6)
    assert (win.w * win.s, win.h * win.s) == (hv.DISPLAY_W, hv.DISPLAY_H)
    assert win.span == (-0.5, -0.5, 1279.5, 799.5)
    # pixel centres at integers on both sides: the frame's centre is the picture's centre
    assert win.to_display(639.5, 399.5) == pytest.approx((383.5, 239.5))
    assert hv.window(None, zoom=3.0) == win  # no centre: the zoom does not apply


def test_window_centres_on_the_pixel_at_the_zoom():
    win = hv.window((640, 400), 2.0)
    assert (win.w, win.h, win.s) == (384.0, 240.0, 2.0)
    assert (win.u0, win.v0) == (448.0, 280.0)
    x, y = win.to_display(640, 400)
    # the first column is rounded to a whole pixel: the centre lands within half a camera pixel
    assert abs(x - 383.5) <= 0.5 * win.s and abs(y - 239.5) <= 0.5 * win.s


@pytest.mark.parametrize("zoom, s", [(0.2, 1.0), (1.0, 1.0), (2.5, 2.5), (3.0, 3.0), (9.0, 3.0)])
def test_window_zoom_is_clamped_from_1_to_3(zoom, s):
    win = hv.window((640, 400), zoom)
    assert win.s == s
    assert win.w * win.s == pytest.approx(hv.DISPLAY_W)
    assert win.h * win.s == pytest.approx(hv.DISPLAY_H)


@pytest.mark.parametrize(
    "center, u0, v0",
    [
        ((5, 5), 0.0, 0.0),
        ((1279, 799), 896.0, 560.0),
        ((1279, 0), 896.0, 0.0),
        ((-500, 5000), 0.0, 560.0),
    ],
)
def test_window_near_a_corner_moves_inside_the_frame(center, u0, v0):
    win = hv.window(center, 2.0)
    assert (win.u0, win.v0, win.w, win.h) == (u0, v0, 384.0, 240.0)
    bu0, bv0, bu1, bv1 = win.box
    assert bu0 >= 0 and bv0 >= 0 and bu1 <= hv.FRAME_W and bv1 <= hv.FRAME_H


def test_window_at_an_integer_zoom_starts_on_a_whole_pixel():
    rng = np.random.default_rng(7)
    for _ in range(200):
        c = (rng.uniform(-50, 1330), rng.uniform(-50, 850))
        for z in (1.0, 2.0, 3.0):
            win = hv.window(c, z)
            assert float(win.u0).is_integer() and float(win.v0).is_integer(), (c, z, win)


def test_window_to_frame_inverts_to_display_on_arrays():
    for win in (hv.window(None), hv.window((899.3, 296.2), 3.0), hv.window((20, 700), 1.7)):
        x = np.array([0.0, 100.25, 383.5, 767.0])
        y = np.array([0.0, 50.5, 239.5, 479.0])
        u, v = win.to_frame(x, y)
        xb, yb = win.to_display(u, v)
        assert np.allclose(xb, x, atol=1e-9) and np.allclose(yb, y, atol=1e-9)
        # the picture's edge pixels show the window's edge pixels, half a display pixel in
        assert win.to_frame(-0.5, -0.5) == pytest.approx(win.span[:2])
        assert win.to_frame(hv.DISPLAY_W - 0.5, hv.DISPLAY_H - 0.5) == pytest.approx(win.span[2:])


def test_window_contains_only_what_the_picture_shows():
    win = hv.window((640, 400), 2.0)  # u 447.5..831.5, v 279.5..519.5
    assert win.contains(640, 400) and win.contains(447.5, 279.5) and win.contains(831.5, 519.5)
    assert not win.contains(447.4, 400) and not win.contains(640, 519.6)
    assert not win.contains(float("nan"), 400)


@pytest.mark.parametrize(
    "center, zoom",
    [
        ((1,), 2.0),
        ((1, 2, 3), 2.0),
        (("a", 2), 2.0),
        ((float("nan"), 1), 2.0),
        ((1, 2), None),
        # numbers only: a nested pair passed np.asarray().ravel() and the look crashed after
        # its wait; texts and bools are not pixels either
        ([[640, 400]], 2.0),
        (["640", "400"], 2.0),
        ((True, 400), 2.0),
        ((640, 400), True),
        ((640, 400), "2"),
        ("640, 400", 2.0),
        (np.array([[640.0, 400.0]]), 2.0),
    ],
)
def test_window_refuses_a_crop_that_is_not_a_pixel(center, zoom):
    with pytest.raises(ValueError, match=r"crop must be the \[u, v\] camera pixel"):
        hv.window(center, zoom)


def test_window_takes_numpy_numbers_as_the_tools_pass_them():
    """point_to_3d centres its picture on numpy floats: those are numbers."""
    win = hv.window((np.float64(640.0), np.int64(400)), np.float64(2.0))
    assert win == hv.window((640, 400), 2) and hv.window(np.array([640.0, 400.0]), 2) == win


def test_window_of_the_whole_frame_refuses_another_shape():
    with pytest.raises(ValueError, match="not the shape"):
        hv.window(None, 2.0, 1280, 720)


# ---- the rulers -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "s, step", [(0.6, 100), (1.0, 100), (1.2, 50), (2.0, 50), (2.5, 50), (3.0, 20)]
)
def test_ruler_step_at_the_whole_frame_and_each_zoom(s, step):
    assert hv.ruler_step(s) == step


def test_ruler_step_is_the_smallest_1_2_5_step_56_display_px_apart():
    seq = [m * 10**k for k in range(5) for m in (1, 2, 5)]
    for s in np.linspace(0.05, 6.0, 400):
        step = hv.ruler_step(s)
        assert step in seq and step * s >= hv.RULER_GAP_PX
        smaller = seq[seq.index(step) - 1] if step > 1 else None
        assert smaller is None or smaller * s < hv.RULER_GAP_PX
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            hv.ruler_step(bad)


# ---- the picture ------------------------------------------------------------------------------

_BG: dict = {}


def _scene_jpeg(dot=None, sigma: float = 2.5, amp: float = 90.0, size=(1280, 800)) -> bytes:
    """A smooth grey scene with an optional grey (luminance-only) Gaussian dot at the sub-pixel
    `dot` = (u, v), as the wire's JPEG (q90). Grey, because JPEG subsamples colour: a blue dot's
    centroid moved 0.4 px in the scratch runs, a luminance dot's did not."""
    W, H = size
    if size not in _BG:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        _BG[size] = (xx, yy, 110.0 + 25.0 * np.sin(xx / 97.0) + 20.0 * np.cos(yy / 61.0))
    xx, yy, img = _BG[size]
    if dot is not None:
        img = img + amp * np.exp(-((xx - dot[0]) ** 2 + (yy - dot[1]) ** 2) / (2 * sigma**2))
    g = np.clip(img, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.stack([g, g, g], -1)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _toolbox() -> Toolbox:
    return Toolbox(FakeEndpoint(), FakeEndpoint(), FakeEvents())


def _attached(png: bytes) -> Image.Image:
    """The picture as the agent receives it: through Toolbox._attach (no resize at 768 wide, JPEG
    q80), taken from the call's slot."""
    box = _toolbox()
    box._attach(png, "head_look", fmt="png")
    staged = box.take_attachments()
    assert len(staged) == 1 and staged[0]["format"] == "jpeg"
    return Image.open(io.BytesIO(staged[0]["data"]))


def test_render_window_is_a_png_exactly_the_attach_width():
    png = hv.render(_scene_jpeg(), hv.window(None), [], "frame 3")
    im = Image.open(io.BytesIO(png))
    assert im.format == "PNG" and im.size == (hv.DISPLAY_W, hv.DISPLAY_H)
    assert hv.DISPLAY_W == Toolbox.ATTACH_MAX_W  # so _attach does not resize it
    assert _attached(png).size == (hv.DISPLAY_W, hv.DISPLAY_H)


#: dots placed off the rulers' crosses (whose pixels are the same in both renders, so a dot under
#: one would lose part of itself to the difference)
DOT_CASES = {
    "full": ((437.3, 263.7), None, None),
    "zoom2": ((652.4, 371.8), (640, 380), 2.0),
    "zoom3": ((905.6, 297.3), (899, 296), 3.0),
    "corner": ((31.7, 27.4), (5, 5), 2.0),
}


@pytest.mark.parametrize("case", list(DOT_CASES))
def test_a_dot_read_off_the_attached_picture_maps_back_to_its_camera_pixel(case):
    """Measured: 0.11 (full), 0.04 (zoom 2), 0.02 (zoom 3), 0.06 px (corner)."""
    dot, center, zoom = DOT_CASES[case]
    win = hv.window(center, zoom) if center is not None else hv.window(None)
    title = "frame 12 · rulers are camera pixels"
    with_dot = _attached(hv.render(_scene_jpeg(dot), win, [], title))
    without = _attached(hv.render(_scene_jpeg(), win, [], title))
    d = np.asarray(with_dot.convert("L"), np.float64) - np.asarray(without.convert("L"), np.float64)
    x0, y0 = (int(round(c)) for c in win.to_display(*dot))
    r = int(max(6, 6 * 2.5 * win.s))
    ys, xs = np.mgrid[max(0, y0 - r) : y0 + r + 1, max(0, x0 - r) : x0 + r + 1]
    sub = d[ys, xs]
    sub = np.where(sub > 0.05 * sub.max(), sub, 0.0)
    cx, cy = (sub * xs).sum() / sub.sum(), (sub * ys).sum() / sub.sum()
    u, v = win.to_frame(cx, cy)
    err = math.hypot(u - dot[0], v - dot[1])
    assert err <= 0.25, f"{case}: the dot read back {err:.3f} px from where it was drawn"


def test_render_refuses_a_window_outside_the_frame():
    with pytest.raises(ValueError, match="not inside the 640x400 frame"):
        hv.render(_scene_jpeg(size=(640, 400)), hv.window(None), [], "")


def test_render_marks_leave_the_pointed_pixel_bare_and_bad_marks_are_skipped():
    jpeg = _scene_jpeg()
    win = hv.window((640, 400), 3.0)
    good = [
        {"u": 640, "v": 400, "label": "1"},
        {"box": [600, 380, 620, 390], "label": "window", "color": (255, 255, 255)},
        {"poly": [[660, 380], [680, 390], [690, 420]], "closed": True},
    ]
    bad = [
        {"u": float("nan"), "v": 1},
        {"box": [1, 2]},
        {"poly": [[1, 2]]},
        {"u": 1e12, "v": 5},
        {"v": 3},
        "junk",
    ]
    plain = np.asarray(Image.open(io.BytesIO(hv.render(jpeg, win, [], ""))), np.int16)
    marked = np.asarray(Image.open(io.BytesIO(hv.render(jpeg, win, good + bad, ""))), np.int16)
    x, y = (int(round(c)) for c in win.to_display(640, 400))
    changed = np.abs(marked - plain).sum(axis=2) > 0
    ring = changed[y - hv._RING - 2 : y + hv._RING + 3, x - hv._RING - 2 : x + hv._RING + 3]
    assert ring.any()  # the ring is drawn
    assert not changed[y - 3 : y + 4, x - 3 : x + 4].any()  # the pixel it points at is not
    # the bad marks drew nothing: only the good ones changed the picture
    good_only = np.asarray(Image.open(io.BytesIO(hv.render(jpeg, win, good, ""))), np.int16)
    assert np.array_equal(good_only, marked)


# ---- pins -------------------------------------------------------------------------------------

RUN = "3fa9c2d1"


def _pin(seq: int, t_pin: float = 1000.0, run: str = RUN, body=None) -> hv.Pin:
    meta = {"seq": seq, "run": run, "t_cap": t_pin - 0.05, "t": t_pin - 0.05}
    return hv.Pin(run, seq, (meta, b"jpeg", t_pin - 0.02), None, body, t_pin)


def test_pin_carries_its_frame():
    p = _pin(12, 1000.0)
    assert p.key == (RUN, 12) and p.jpeg == b"jpeg" and p.meta["seq"] == 12
    assert p.t_cap == pytest.approx(999.95)


def test_pinstore_keeps_the_last_eight_looks_and_says_which_was_dropped():
    store = hv.PinStore()
    store.put(_pin(1, 1000.0))
    for i in range(2, 9):  # seven newer looks: 8 held, frame 1 among them
        store.put(_pin(i, 1000.0 + i))
    assert store.get(1, RUN, now=1010.0)[0] is not None and len(store) == hv.PIN_MAX == 8
    store.put(_pin(9, 1009.0))  # the eighth newer look drops it
    pin, why = store.get(1, RUN, now=1010.0)
    assert pin is None
    assert why == "frame 1 was dropped: only your last 8 looks are kept; look again"
    assert [p.seq for p in store.pins(now=1010.0)] == list(range(2, 10))


def test_pinstore_expires_a_pin_after_600_s_and_says_so():
    store = hv.PinStore()
    store.put(_pin(5, 1000.0))
    assert store.get(5, RUN, now=1600.0)[0] is not None  # 600 s: still held
    for _ in range(2):  # and remembered as expired, not "never looked at"
        pin, why = store.get(5, RUN, now=1600.5)
        assert pin is None and why == "frame 5 expired (pins last 10 min); look again"
    assert len(store) == 0


def test_pinning_again_moves_a_frame_to_the_newest_and_restarts_its_time():
    store = hv.PinStore()
    for i in range(1, 9):
        store.put(_pin(i, 1000.0 + i))
    store.put(_pin(1, 1100.0))  # looked at again
    store.put(_pin(9, 1101.0))
    assert store.get(1, RUN, now=1650.0)[0].t_pin == 1100.0
    assert store.get(2, RUN, now=1650.0)[1].startswith("frame 2 was dropped")


def test_pins_from_an_older_camera_run_are_refused():
    store = hv.PinStore()
    store.put(_pin(5, 1000.0, run="aaaa0001"))
    pin, why = store.get(5, "bbbb0002", now=1001.0)
    assert pin is None and why == "frame 5 is from before the camera restarted; look again"
    assert store.get(5, "aaaa0001", now=1001.0)[0].run == "aaaa0001"
    assert store.get(5, now=1001.0)[0].run == "aaaa0001"  # no run given: the one seq 5
    # the new run reaches seq 5 as well: each run gets its own frame, which its run names...
    store.put(_pin(5, 1002.0, run="bbbb0002"))
    assert store.get(5, "bbbb0002", now=1003.0)[0].t_pin == 1002.0
    assert store.get(5, "aaaa0001", now=1003.0)[0].t_pin == 1000.0
    # ...and seq 5 alone names neither (test_a_seq_two_runs_pinned_names_neither)
    assert store.get(5, now=1003.0)[0] is None
    # the camera's current run given: a pin of an older run alone is from before the restart
    store1 = hv.PinStore()
    store1.put(_pin(5, 1000.0, run="aaaa0001"))
    assert store1.get(5, now=1001.0, current="bbbb0002")[1].endswith("restarted; look again")
    # an expired pin of the old run is still "from before the restart" to the new run
    store2 = hv.PinStore()
    store2.put(_pin(7, 1000.0, run="aaaa0001"))
    assert store2.get(7, "bbbb0002", now=1700.0)[1].endswith(
        "before the camera restarted; look again"
    )
    assert store2.get(7, "aaaa0001", now=1700.0)[1].startswith("frame 7 expired")


AMBIGUOUS_12 = (
    "frame 12 names two pictures: the camera restarted between them; look again and use that "
    "look's frame number"
)


@pytest.mark.parametrize("current", ["bbbb0002", None])
def test_a_seq_two_runs_pinned_names_neither(current):
    """The tools take frame=N alone. With (old run, 12) and
    (new run, 12) both pinned, the newer was taken although the agent's pixels may have come off
    the older (650 mm of depth where the old frame had 450). Refused, whatever the camera's
    current run, until one of them lapses; a run named with it still selects."""
    store = hv.PinStore()
    store.put(_pin(12, 1000.0, run="aaaa0001"))
    store.put(_pin(12, 1300.0, run="bbbb0002"))
    for now in (1300.5, 1600.0):  # both held
        assert store.lookup(12, now=now, current=current) == (None, "ambiguous", AMBIGUOUS_12)
        assert store.get(12, now=now, current=current) == (None, AMBIGUOUS_12)
        assert store.fate(12, now=now, current=current) == "ambiguous"
        assert store.runs_of(12, now=now) == ["aaaa0001", "bbbb0002"]  # oldest pin first
    assert store.get(12, "aaaa0001", now=1301.0)[0].run == "aaaa0001"
    assert store.get(12, "bbbb0002", now=1301.0)[0].run == "bbbb0002"
    assert store.get(13, now=1301.0, current=current)[1].startswith("frame 13 is not one you")
    # the old pin expires (600 s after 1000): the new run's frame 12 is the one frame 12 again
    pin, why = store.get(12, now=1600.5, current=current)
    assert (pin.run, why) == ("bbbb0002", "") and store.runs_of(12, now=1600.5) == ["bbbb0002"]

    # the same, the old pin dropped for newer looks instead of expired
    store = hv.PinStore()
    store.put(_pin(12, 1000.0, run="aaaa0001"))
    store.put(_pin(12, 1001.0, run="bbbb0002"))
    for i in range(1, 7):  # six more: eight held, both 12s among them
        store.put(_pin(100 + i, 1001.0 + i, run="bbbb0002"))
    assert store.get(12, now=1010.0, current=current)[1] == AMBIGUOUS_12
    store.put(_pin(107, 1008.0, run="bbbb0002"))  # the ninth look drops the oldest, (old, 12)
    assert store.get(12, now=1010.0, current=current)[0].run == "bbbb0002"
    assert store.get(12, "aaaa0001", now=1010.0)[1].startswith("frame 12 was dropped")


def test_a_seq_counts_the_frames_the_caller_holds_itself():
    """/raw/oak?seq= without run: the tap's ring counts too (held). A pin (old run, 12) and a
    ring frame (new run, 12) are two pictures; a ring frame of the pin's own run is one."""
    store = hv.PinStore()
    store.put(_pin(12, 1000.0, run="aaaa0001"))
    got = store.lookup(12, now=1001.0, current="bbbb0002", held=["bbbb0002"])
    assert got == (None, "ambiguous", AMBIGUOUS_12)
    assert store.runs_of(12, held=["bbbb0002", None, ""], now=1001.0) == ["aaaa0001", "bbbb0002"]
    assert store.get(12, now=1001.0, held=["aaaa0001"])[0].run == "aaaa0001"
    # the ring alone, two runs of one seq (a camera run that ended at seq 3), no pin at all
    assert hv.PinStore().fate(3, held=["aaaa0001", "bbbb0002"]) == "ambiguous"
    # a run named: the ring is not asked, the pin is that frame
    assert store.get(12, "aaaa0001", now=1001.0, held=["bbbb0002"])[0].run == "aaaa0001"


@pytest.mark.parametrize("seq, shown", [(77, "77"), ("x", "x"), (3.5, "3.5"), (True, "True")])
def test_pinstore_names_a_frame_never_looked_at(seq, shown):
    store = hv.PinStore()
    store.put(_pin(3, 1000.0))
    pin, why = store.get(seq, RUN, now=1001.0)
    assert pin is None
    assert why == (
        f"frame {shown} is not one you looked at; look, then use the frame number that look reports"
    )
    assert store.get(3.0, RUN, now=1001.0)[0] is not None  # 3.0 and "3" are frame 3
    assert store.get("3", RUN, now=1001.0)[0] is not None


def test_pinstore_fate_is_the_reason_as_a_code():
    """/raw/oak?seq= chooses its own words by it (never by comparing the refusal texts)."""
    store = hv.PinStore()
    store.put(_pin(1, 1000.0))
    for i in range(2, 10):  # frame 1 dropped for eight newer looks
        store.put(_pin(i, 1000.0 + i))
    store.put(_pin(20, 1000.0, run="aaaa0001"))
    assert store.fate(9, RUN, now=1010.0) == "pinned"
    assert store.fate(1, RUN, now=1010.0) == "dropped"
    assert store.fate(20, RUN, now=1010.0) == "restarted"
    assert store.fate(77, RUN, now=1010.0) == "never" and store.fate("x") == "never"
    assert store.fate(3, RUN, now=1700.0) == "expired"  # frame 2 went for frame 20
    for seq, fate in ((1, "dropped"), (3, "expired"), (20, "restarted"), (77, "never")):
        why = store.get(seq, RUN, now=1700.0)[1]
        assert why.startswith(f"frame {seq} ") and store.fate(seq, RUN, now=1700.0) == fate


# ---- has the body moved? ----------------------------------------------------------------------


def _quat(deg: float = 0.0, axis=(0.0, 1.0, 0.0)) -> list[float]:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    h = math.radians(deg) / 2.0
    return [math.cos(h), *(math.sin(h) * a)]


def _body(quat=None, waist=(0.0, 0.0, 0.0), odom=(1.0, 2.0, 0.0), t: float = 1000.0) -> dict:
    q = [0.05] * 29
    q[12:15] = list(waist)
    out = {"t": t, "q": q, "quat_wxyz": quat if quat is not None else _quat(3.0)}
    if odom is not None:
        out["odom_position"] = list(odom)
    return out


def test_body_moved_is_none_for_a_body_within_every_limit():
    then = _body(quat=_quat(3.0), waist=(0.1, 0.0, 0.2), odom=(1.0, 2.0, 0.0))
    assert hv.body_moved(then, then) is None
    now = _body(
        quat=(np.array(_quat(3.9))).tolist(),  # 0.9 degrees more pitch
        waist=(0.109, 0.0, 0.191),
        odom=(1.009, 2.0, 0.0),
    )
    assert hv.body_moved(then, now) is None


def test_body_moved_names_every_check_past_its_limit():
    then = _body(quat=_quat(3.0), waist=(0.1, 0.0, 0.2), odom=(1.0, 2.0, 0.0))
    now = _body(quat=_quat(4.5), waist=(0.1, 0.0, 0.22), odom=(1.02, 2.0, 0.0))
    why = hv.body_moved(then, now)
    assert why.startswith("the body moved since the frame was captured: ")
    assert "the pelvis turned 1.50° (limit 1°)" in why
    assert "the waist moved 0.020 rad (limit 0.01 rad)" in why
    assert "the odometry moved 2.00 cm (limit 1 cm)" in why
    assert why.endswith("look again and point in the new frame")


@pytest.mark.parametrize(
    "now, part",
    [
        (_body(quat=_quat(1.5, axis=(0, 0, 1))), "the pelvis turned 1.50°"),
        (_body(quat=_quat(1.5, axis=(1, 0, 0))), "the pelvis turned 1.50°"),
        (_body(quat=_quat(0.0), waist=(0.02, 0.0, 0.0)), "the waist moved 0.020 rad"),
        (_body(quat=_quat(0.0), waist=(0.0, -0.02, 0.0)), "the waist moved 0.020 rad"),
        (_body(quat=_quat(0.0), odom=(1.0, 2.0, 0.02)), "the odometry moved 2.00 cm"),
    ],
    ids=["turn_in_place", "roll", "waist_yaw", "waist_roll", "odom_z"],
)
def test_body_moved_counts_each_axis(now, part):
    """A turn in place barely moves the odometry, yet the camera faces elsewhere: the pelvis
    rotation is its whole angle, heading included."""
    why = hv.body_moved(_body(quat=_quat(0.0)), now)
    assert why is not None and part in why and why.count("moved") + why.count("turned") == 2, why


def test_body_moved_counts_the_odometry_only_when_both_samples_carry_it():
    then = _body(odom=None)
    assert hv.body_moved(then, _body(odom=(9.0, 9.0, 9.0))) is None
    assert hv.body_moved(_body(odom=(9.0, 9.0, 9.0)), then) is None
    assert hv.body_moved(_body(odom=[1, 2]), _body(odom=[5, 6, 7])) is None  # not a position


def test_the_odometry_not_compared_is_said():
    """A skipped odometry check must not read as "still": a walk straight ahead can leave the
    heading and the waist as they were (drive_server leaves odom_position out until the odometry
    has a pose)."""
    assert hv.odometry_not_compared(_body(), _body()) == ""
    assert hv.odometry_not_compared(None, _body()) == ""  # body_moved refuses that one
    for then, now, which in (
        (_body(odom=None), _body(), "the frame's body sample carries"),
        (_body(), _body(odom=None), "the newest body sample carries"),
        (_body(odom=None), _body(odom=None), "neither body sample carries"),
        (_body(odom=[1, 2]), _body(), "the frame's body sample carries"),
    ):
        note = hv.odometry_not_compared(then, now)
        assert note.startswith(f"odometry: not compared ({which} no odometry position)"), note
        assert note.endswith("if you walked since the look, look again and point in the new frame")


@pytest.mark.parametrize(
    "then, now, starts",
    [
        (None, _body(), "there is no body sample from when this frame was captured"),
        (_body(), None, "there is no fresh body sample now"),
        (_body(quat=[0.0, 0.0, 0.0, 0.0]), _body(), "the body sample carries no IMU orientation"),
        (_body(), _body(quat=[]), "the body sample carries no IMU orientation"),
        (_body(quat=[1.0, float("nan"), 0.0, 0.0]), _body(), "the body sample carries no IMU"),
        (_body(), {"q": [0.0] * 12, "quat_wxyz": _quat(3.0)}, "the body sample carries no joint"),
        (
            _body(),
            {**_body(), "q": [0.0] * 12 + [float("nan")] * 3 + [0.0] * 14},
            "the body sample carries no joint",
        ),
        (("meta", b"", 1.0), _body(), "there is no body sample from when this frame"),
        # a malformed wire: a dict or a text raises TypeError in the quaternion, never out
        (_body(), _body(quat={"w": 1.0}), "the body sample carries no IMU orientation"),
        (_body(quat="abc"), _body(), "the body sample carries no IMU orientation"),
        (_body(), {**_body(), "quat_wxyz": None}, "the body sample carries no IMU orientation"),
    ],
    ids=[
        "no_then",
        "no_now",
        "zero_quat",
        "empty_quat",
        "nan_quat",
        "short_q",
        "nan_waist",
        "tuple",
        "dict_quat",
        "text_quat",
        "none_quat",
    ],
)
def test_body_moved_refuses_what_it_cannot_compare(then, now, starts):
    why = hv.body_moved(then, now)
    assert why is not None and why.startswith(starts), why


# ---- capture time and the calibration ---------------------------------------------------------


def test_capture_age_is_by_capture_time():
    assert hv.capture_age_s({"t_cap": 100.0, "t": 100.0, "t_pub": 108.9}, now=109.0) == 9.0
    assert hv.capture_age_s({"t": 50.0}, now=51.0) == 1.0  # a wire with only t (= t_cap)
    for meta in ({}, {"t_cap": "x"}, {"t_cap": float("nan")}, None):
        assert hv.capture_age_s(meta, now=1.0) is None


K = [[567.18, 0.0, 639.5], [0.0, 567.06, 388.3], [0.0, 0.0, 1.0]]
OAK14 = og.pad_dist(OAK_DIST).tolist()
DEVICE = "1844301011D5F12E00"
T_STOCK = [
    [0.0, -0.738455, 0.674302, 0.057624],
    [-1.0, 0.0, 0.0, 0.01753],
    [0.0, -0.674302, -0.738455, 0.42987],
    [0.0, 0.0, 0.0, 1.0],
]


def _install(tmp_path: Path) -> Path:
    """A calibration file as `just groot-headcalib-install` writes it (the stock slot's pose)."""
    result = {
        "frame": hoc.FRAME,
        "T_torso_cam_optical": T_STOCK,
        "rms_px": 0.61,
        "trustworthy": True,
        "camera_position_std_mm": [1.2, 0.9, 1.6],
        "camera_rotation_std_deg": [0.11, 0.08, 0.14],
        "frames_used": 19,
    }
    intr = {
        "K": K,
        "dist": OAK14,
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
    }
    path = tmp_path / "head_oak_calib.json"
    path.write_text(json.dumps(hoc.make_doc(result, intr, {"chosen": "test"})))
    return path


def _meta(**over) -> dict:
    meta = {
        "seq": 12,
        "run": RUN,
        "device_id": DEVICE,
        "w": 1280,
        "h": 800,
        "geometry": "raw",
        "K": K,
        "dist": OAK14,
        "frame_geometry": None,
    }
    meta.update(over)
    return meta


@pytest.fixture
def _fresh_calib_cache():
    hoc._CACHE.clear()
    yield
    hoc._CACHE.clear()


def test_load_calib_for_refuses_until_installed_then_serves_the_matching_frame(
    tmp_path, _fresh_calib_cache
):
    path = tmp_path / "head_oak_calib.json"
    calib, why = hv.load_calib_for(_meta(), path)
    assert calib is None
    assert why == "not calibrated: no head-camera calibration is installed on this robot"
    _install(tmp_path)
    calib, why = hv.load_calib_for(_meta(), path)
    assert why == "" and calib.device_id == DEVICE and len(calib.calib_id) == 12


@pytest.mark.parametrize(
    "over, part",
    [
        ({"device_id": "OTHER"}, "it comes from camera OTHER"),
        ({"geometry": "pinhole"}, "it is the pinhole image, not the raw one"),
        ({"w": 640, "h": 400}, "it is 640x400"),
        (
            {"frame_geometry": {"K": [[283.6, 0, 319.5], [0, 283.5, 194.1], [0, 0, 1]]}},
            "a scaled or cropped image",
        ),
    ],
    ids=["other_device", "pinhole", "other_size", "frame_geometry"],
)
def test_load_calib_for_refuses_a_frame_the_calibration_was_not_solved_in(
    tmp_path, _fresh_calib_cache, over, part
):
    path = _install(tmp_path)
    calib, why = hv.load_calib_for(_meta(**over), path)
    assert calib is None and why.startswith("not calibrated for this frame: ") and part in why, why
    calib, why = hv.load_calib_for(None, path)
    assert calib is None
    assert why == "not calibrated for this frame: it carries no camera description"


# ---- the module ---------------------------------------------------------------------------------


def test_head_view_imports_without_mujoco():
    """The device server imports it at start; mujoco stays the tools' own, off the event loop."""
    code = (
        "import sys\n"
        "for m in ('cv2', 'mujoco'):\n"
        "    sys.modules[m] = None\n"
        "import capra.device.head_view\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


# ---- head_look (the tool) ----------------------------------------------------------------------

K_D = [[566.9, 0.0, 640.1], [0.0, 566.8, 388.0], [0.0, 0.0, 1.0]]  # the depth's own lens (WIRE.md)
_WIRE: dict = {}


def _wire_jpeg(seq: int, run: str = RUN) -> bytes:
    """The scene as the unit's JPEG, with a comment segment naming the frame, so every frame's
    bytes differ and a byte-for-byte check names the frame."""
    if "scene" not in _WIRE:
        _WIRE["scene"] = _scene_jpeg()
    tag = f"frame {run} {seq}".encode()
    base = _WIRE["scene"]
    return base[:2] + b"\xff\xfe" + (len(tag) + 2).to_bytes(2, "big") + tag + base[2:]


def _rgb(seq: int, t_cap: float, depth: bool = False, run: str = RUN, **over) -> list[bytes]:
    """An oak_rgb frame as head_oak_server publishes it."""
    meta = _meta(seq=seq, run=run, t=t_cap, t_cap=t_cap, t_pub=t_cap + 0.01, depth=depth)
    meta.update(model="CameraModel.Perspective", format="jpeg", socket="CAM_A", **over)
    return [b"oak_rgb", json.dumps(meta).encode(), _wire_jpeg(seq, run)]


def _depth_img(seq: int, w: int = 64, h: int = 40) -> np.ndarray:
    img = (np.arange(w * h, dtype=np.uint32).reshape(h, w) % 900 + 300 + seq).astype("<u2")
    img[::5, ::3] = 0  # holes
    return img


def _dep(seq: int, t_cap: float, run: str = RUN, w: int = 64, h: int = 40) -> list[bytes]:
    meta = {
        "seq": seq,
        "run": run,
        "t": t_cap,
        "t_cap": t_cap,
        "w": w,
        "h": h,
        "fmt": "u16",
        "units": "mm",
        "aligned_to": "CAM_A",
        "geometry": "raw",
        "K": K_D,
        "dist": OAK14,
        "baseline_m": 0.0751,
        "fx_mono": 283.5,
    }
    return [b"oak_depth", json.dumps(meta).encode(), _depth_img(seq, w, h).tobytes()]


def _offer(
    tap,
    seq: int,
    t_cap: float | None = None,
    depth: bool = False,
    run: str = RUN,
    send_depth: bool | None = None,
    **over,
):
    """One frame as the units send it: its depth first (every second seq on the stereo unit),
    then the colour frame, and the body sample of its capture time. send_depth=False: the colour
    frame says depth, and its depth frame never comes."""
    t = time.time() if t_cap is None else t_cap
    if depth if send_depth is None else send_depth:
        tap.offer(_dep(seq, t + 0.004, run), now=time.time())
    tap.offer(_rgb(seq, t, depth, run, **over), now=time.time())
    body = _body(t=t)
    body["seq_marker"] = seq  # which frame's body sample this is
    tap.offer([b"state", json.dumps(body).encode(), b""], now=time.time())
    return t


def _look_box(tmp_path: Path, oak_wire: bool = True, depth_wire: bool = True):
    """The raw arm as build_toolbox makes it, with a hand-fed tap (wires configured, never
    started), the calibration slot in tmp and the agent's scratch in tmp."""
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox
    from capra.device.tap import WireTap

    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    box.probe, box.main = FakeEndpoint({}), FakeEndpoint({})
    box.events = FakeEvents()
    box.tap = WireTap(
        None,
        None,
        oak_wire="tcp://127.0.0.1:1" if oak_wire else None,
        oak_depth_wire="tcp://127.0.0.1:2" if depth_wire else None,
    )
    box.head_calib_path = str(tmp_path / "head_oak_calib.json")  # never the real ~/.capra
    (tmp_path / "scratch").mkdir(exist_ok=True)
    box.agent_scratch_root = str(tmp_path / "scratch")
    return box


async def _look(box, feed=None, delay: float = 0.05, **kw):
    """head_look as the serving surfaces run it (the images taken in the same task), with
    `feed()` called `delay` s after the call started: frames the camera captures meanwhile."""

    async def later():
        await asyncio.sleep(delay)
        feed()

    task = asyncio.create_task(later()) if feed is not None else None
    t0 = time.monotonic()
    out = await box.head_look(**kw)
    took = time.monotonic() - t0
    if task is not None:
        await task
    return out, box.take_attachments(), took


def _events(box, kind: str, **match) -> list[dict]:
    return [
        e
        for e in box.events.events
        if e["kind"] == kind and all(e.get(k) == v for k, v in match.items())
    ]


async def test_head_look_pins_the_newest_colour_frame_that_has_its_depth(tmp_path):
    box = _look_box(tmp_path)
    tap = box.tap
    t0 = time.time()
    for seq in range(1, 7):  # older frames, depth included: captured before the call
        _offer(tap, seq, t0 - 0.7 + 0.1 * seq, depth=seq % 2 == 0)

    def feed():
        # all at once: 8 and 10 with their depth, 11 says depth but only another run's seq 11
        # came (a restart's), and 11 is the newest
        now = time.time()
        for seq in range(7, 11):
            _offer(tap, seq, now + 0.001 * seq, depth=seq % 2 == 0)
        tap.offer(_dep(11, now, run="0therrun"), now=now)
        _offer(tap, 11, now + 0.02, depth=True, send_depth=False)

    out, imgs, took = await _look(
        box, feed, crop=[640, 400], zoom=2, points=[[640, 400], [10, 9.5]]
    )
    assert out.startswith("head camera: frame 10 (run 3fa9c2d1), captured"), out
    assert "points: 1 (640.0, 400.0) · 2 (10.0, 9.5) outside this window" in out
    pin, why = box.head_pins.get(10, run=RUN)
    assert why == "" and pin.jpeg == _wire_jpeg(10) and pin.depth[0]["seq"] == 10
    assert pin.depth[0]["run"] == RUN and np.array_equal(
        np.frombuffer(pin.depth[1], "<u2").reshape(40, 64), _depth_img(10)
    )
    assert pin.body["seq_marker"] == 10 and pin.body["t"] == pytest.approx(pin.t_cap)
    assert len(box.head_pins) == 1  # the frames it did not take are not pinned
    assert "depth: yes, aligned to this frame" in out
    assert "window: u 448-831, v 280-519 of the 1280x800 raw frame" in out
    assert "the rulers are camera pixels" in out
    assert "pinned: frame 10; point_to_3d(frame=10, ...) measures in exactly this frame" in out
    assert "image attached (768x480)" in out
    assert len(imgs) == 1 and imgs[0]["label"] == "head_look:10"
    assert Image.open(io.BytesIO(imgs[0]["data"])).size == (hv.DISPLAY_W, hv.DISPLAY_H)
    assert took < 0.5


async def test_look_waits_for_a_frame_captured_after_the_call(tmp_path):
    """A look taken right after a motion must show the scene after it: a fresh frame with its
    depth, captured before the call, is not taken while a newer one can still come (0.6 s)."""
    box = _look_box(tmp_path)
    tap = box.tap
    _offer(tap, 5, time.time() - 0.3, depth=True)  # fresh, paired, but from before the call

    def feed():
        _offer(tap, 6)
        _offer(tap, 7, depth=True)

    out, imgs, took = await _look(box, feed, delay=0.25)
    assert out.startswith("head camera: frame 7 "), out
    assert 0.25 <= took <= 0.6 and "before this call" not in out and len(imgs) == 1

    # no newer frame within the wait: the newest kept one with its depth, which the text dates
    out, imgs, took = await _look(box)
    assert out.startswith("head camera: frame 7 ") and 0.6 <= took < 1.2, (took, out)
    assert "before this call: no newer frame came within 0.6 s" in out and len(imgs) == 1

    # a frame that says depth, whose depth never comes: waited for, then taken without it
    def says_depth():
        tap.offer(_rgb(8, time.time(), depth=True), now=time.time())

    out, _, took = await _look(box, says_depth)
    assert out.startswith("head camera: frame 8 ") and 0.6 <= took < 1.2, (took, out)
    assert "depth: none for this frame: its depth frame did not arrive" in out
    assert "before this call" not in out
    # ...and when it arrives after all, the pinned frame shown again carries it
    tap.offer(_dep(8, time.time()), now=time.time())
    out, _, _ = await _look(box, frame=8)
    assert "depth: yes, aligned to this frame" in out
    assert box.head_pins.get(8, run=RUN)[0].depth[0]["seq"] == 8

    # the colour-only unit (every frame says depth=false): its frame is taken at once
    box = _look_box(tmp_path)
    out, _, took = await _look(box, lambda: _offer(box.tap, 20), delay=0.05)
    assert out.startswith("head camera: frame 20 ") and took < 0.35, (took, out)
    assert "depth: none for this frame (only the oak_stereo unit sends depth" in out
    # a device server without the depth wire waits for no depth, whatever the frame says
    box = _look_box(tmp_path, depth_wire=False)
    out, _, took = await _look(
        box, lambda: _offer(box.tap, 22, depth=True, send_depth=False), delay=0.05
    )
    assert out.startswith("head camera: frame 22 ") and took < 0.35, (took, out)
    assert "depth: none (this device server was started without the depth wire)" in out


async def _paced(box, first: int, run: str = RUN, depth_on_even: bool = True):
    """A look while the camera sends at its real 10 Hz: frame `first` 30 ms after the call
    started, then one every 0.1 s (depth with the even seqs, as the stereo unit sends it, when
    depth_on_even). Returns the look's text and how long it took."""

    async def camera():
        await asyncio.sleep(0.03)
        for seq in range(first, first + 5):
            _offer(box.tap, seq, depth=depth_on_even and seq % 2 == 0, run=run)
            await asyncio.sleep(0.1)

    task = asyncio.create_task(camera())
    t0 = time.monotonic()
    out = await box.head_look()
    took = time.monotonic() - t0
    task.cancel()
    return out, took


async def test_with_the_stereo_unit_a_look_waits_the_one_frame_to_its_depth(tmp_path):
    """The stereo unit sends depth with every second frame. A look whose first new frame is one
    without depth waits the 0.1 s for the next, which has it, and pins that one."""
    box = _look_box(tmp_path)
    t0 = time.time()
    for seq in range(1, 7):  # the unit has been running: depth on the even seqs
        _offer(box.tap, seq, t0 - 0.7 + 0.1 * seq, depth=seq % 2 == 0)
    out, took = await _paced(box, 7)  # 7 (no depth) at 30 ms, 8 with its depth at 130 ms
    assert out.startswith("head camera: frame 8 "), out
    assert "depth: yes, aligned to this frame" in out and "before this call" not in out
    assert took < 0.3, took
    assert box.head_pins.get(8, run=RUN)[0].depth[0]["seq"] == 8
    assert box.head_pins.fate(7, run=RUN) == "never"
    # the first new frame has its depth: taken at once
    out, took = await _paced(box, 12)
    assert out.startswith("head camera: frame 12 ") and "depth: yes" in out and took < 0.2

    # no kept colour frame of the run says depth (its paired frames were dropped on the way),
    # but a fresh depth frame of the run is kept: the unit pairs, so the look still waits
    box = _look_box(tmp_path)
    box.tap.offer(_dep(4, time.time() - 0.3), now=time.time())
    _offer(box.tap, 5, time.time() - 0.2)
    out, took = await _paced(box, 7)
    assert out.startswith("head camera: frame 8 ") and "depth: yes" in out and took < 0.3, out

    # a colour-only unit started after a stereo run: the old run's pairs do not make it wait
    box = _look_box(tmp_path)
    for seq in range(1, 7):
        _offer(box.tap, seq, time.time() - 0.7 + 0.1 * seq, depth=seq % 2 == 0, run="aaaa0001")
    out, took = await _paced(box, 1, depth_on_even=False)
    assert out.startswith(f"head camera: frame 1 (run {RUN})") and took < 0.3, (took, out)
    assert "depth: none for this frame (only the oak_stereo unit sends depth" in out


async def test_frame_re_renders_the_pinned_frame_and_refuses_an_unknown_one(tmp_path, monkeypatch):
    box = _look_box(tmp_path)
    tap = box.tap
    out, _, _ = await _look(box, lambda: _offer(tap, 12, depth=True))
    assert out.startswith("head camera: frame 12 ")
    for seq in range(13, 30):  # the camera moves on: frame 12 leaves the tap's ring
        _offer(tap, seq, depth=seq % 2 == 0)
    assert tap.by_seq("oak_rgb", 12, run=RUN) is None

    drawn = []
    real = hv.render

    def render(jpeg, win, marks=(), title=""):
        drawn.append((jpeg, win, title))
        return real(jpeg, win, marks, title)

    monkeypatch.setattr(hv, "render", render)
    out, imgs, took = await _look(box, frame=12, crop=[900, 300], zoom=3)
    assert out.startswith("head camera: frame 12 (run 3fa9c2d1), captured") and "shown again" in out
    assert took < 0.3  # no wait: nothing new is taken
    ((jpeg, win, title),) = drawn
    assert jpeg == _wire_jpeg(12) and win == hv.window((900, 300), 3.0)
    assert title == "frame 12 · zoom 3 at (900, 300) · rulers: camera pixels"
    assert "window: u 772-1027, v 220-379" in out and "depth: yes" in out and len(imgs) == 1
    assert len(_events(box, "artifact")) == 1  # a frame shown again is not a new artifact

    for bad, shown in ((999, "999"), ("twelve", "twelve"), (12.5, "12.5")):
        out, imgs, _ = await _look(box, frame=bad)
        assert out == (
            f"REFUSED: frame {shown} is not one you looked at; look, then use the frame number "
            "that look reports"
        )
        assert imgs == []
    refused = _events(box, "device_result", tool="head_look", ok=False)
    assert len(refused) == 3 and refused[0]["refused"].startswith("frame 999 is not one")


async def test_pin_survives_seven_newer_looks_not_eight_and_expires_after_600_s(tmp_path):
    """PIN_MAX = 8 is the store's capacity, the newest look included (head_view, B2-2): a frame
    survives seven newer looks and is dropped at the eighth. Its time runs from the last look
    at it: 600 s."""
    box = _look_box(tmp_path)
    tap = box.tap
    await _look(box, lambda: _offer(tap, 1))
    for seq in range(2, 9):  # seven newer looks
        out, _, _ = await _look(box, lambda s=seq: _offer(tap, s))
        assert out.startswith(f"head camera: frame {seq} ")
    assert box.head_pins.get(1, run=RUN)[0] is not None and len(box.head_pins) == 8
    await _look(box, lambda: _offer(tap, 9))  # the eighth drops it
    out, _, _ = await _look(box, frame=1)
    assert out == "REFUSED: frame 1 was dropped: only your last 8 looks are kept; look again"
    assert [p.seq for p in box.head_pins.pins()] == list(range(2, 10))

    # 600 s after the last look it is still there; a look at it restarts its time
    pin = box.head_pins.get(9, run=RUN)[0]
    box.head_pins.put(dataclasses.replace(pin, t_pin=time.time() - 599.0))
    out, imgs, _ = await _look(box, frame=9)
    assert out.startswith("head camera: frame 9 ") and len(imgs) == 1
    assert box.head_pins.get(9, run=RUN)[0].t_pin > time.time() - 5.0
    pin = box.head_pins.get(9, run=RUN)[0]
    box.head_pins.put(dataclasses.replace(pin, t_pin=time.time() - 601.0))
    out, imgs, _ = await _look(box, frame=9)
    assert out == "REFUSED: frame 9 expired (pins last 10 min); look again" and imgs == []


async def test_pins_from_an_older_run_are_refused(tmp_path):
    box = _look_box(tmp_path)
    tap = box.tap
    await _look(box, lambda: _offer(tap, 5, depth=True))
    for seq in range(1, 4):  # the camera unit restarts: seq starts again under a new run
        _offer(tap, seq, run="bbbb0002")
    out, imgs, _ = await _look(box, frame=5)
    assert out == "REFUSED: frame 5 is from before the camera restarted; look again"
    assert imgs == []
    # the new run's own frame 5 is another frame, pinned by its own look, which says at once that
    # frame=5 now names two pictures
    look, imgs, _ = await _look(box, lambda: _offer(tap, 5, run="bbbb0002"))
    assert look.startswith("head camera: frame 5 (run bbbb0002)") and len(imgs) == 1
    out, imgs, _ = await _look(box, frame=5)
    assert out == (
        "REFUSED: frame 5 names two pictures: the camera restarted between them; look again and "
        "use that look's frame number"
    )
    assert imgs == []
    assert look.endswith(
        "pinned: frame 5, but a frame from before the camera restarted is pinned as frame 5 too, "
        "so frame=5 names two pictures and is refused; look again and use that look's frame number"
    )
    assert box.head_pins.get(5, run=RUN)[0].jpeg == _wire_jpeg(5, RUN)  # both still held
    assert box.head_pins.get(5, run="bbbb0002")[0].jpeg == _wire_jpeg(5, "bbbb0002")
    # the old run's frame 5 lapses: frame=5 is the new run's again
    old = box.head_pins.get(5, run=RUN)[0]
    box.head_pins.put(dataclasses.replace(old, t_pin=time.time() - 601.0))
    out, imgs, _ = await _look(box, frame=5)
    assert out.startswith("head camera: frame 5 (run bbbb0002)") and "shown again" in out
    assert "point_to_3d(frame=5, ...) measures in exactly this frame" in out and len(imgs) == 1


async def test_no_camera_or_stale_is_refused_and_a_spent_budget_is_said(tmp_path):
    box = _look_box(tmp_path)
    out, imgs, took = await _look(box)
    assert out == (
        "REFUSED: no head-camera frame has arrived: the camera unit (oak, or oak_stereo for "
        "colour with depth) is not running; ask the person to start it (the deck's STACK panel)"
    )
    assert imgs == [] and took < 1.2
    assert _events(box, "device_result", tool="head_look", ok=False)

    # captured 9 s ago, received just now: stale by its capture time
    box.tap.offer(_rgb(3, time.time() - 9.0), now=time.time())
    out, _, _ = await _look(box)
    assert out.startswith("REFUSED: the newest head-camera frame was captured 9.")
    assert "(stale beyond 2 s by capture time)" in out and "STACK panel" in out
    box.tap.offer(_rgb(4, time.time() + 30.0), now=time.time())
    out, _, _ = await _look(box)
    assert "ahead of this computer's clock" in out and out.startswith("REFUSED")
    bare = _rgb(5, time.time())
    meta = {k: v for k, v in json.loads(bare[1]).items() if k not in ("t", "t_cap")}
    box.tap.offer([bare[0], json.dumps(meta).encode(), bare[2]], now=time.time())
    out, _, _ = await _look(box)
    assert out.startswith("REFUSED: the newest head-camera frame carries no capture time")

    # no wire: said as such, never as a unit that is down
    out, _, _ = await _look(_look_box(tmp_path, oak_wire=False))
    assert out.startswith("REFUSED: this device server was started without the head-camera wire")
    no_tap = _look_box(tmp_path)
    no_tap.tap = None
    out, _, _ = await _look(no_tap)
    assert out == "REFUSED: this device server taps no sensor wires, so it has no head camera"

    # the image budget spent: the look still pins, and says the picture did not come
    box = _look_box(tmp_path)
    box._images_sent = box.IMAGE_BUDGET - 1
    out, imgs, _ = await _look(box, lambda: _offer(box.tap, 40))
    assert "image attached (768x480)" in out and len(imgs) == 1
    assert box._images_sent == box.IMAGE_BUDGET
    out, imgs, _ = await _look(box, lambda: _offer(box.tap, 41))
    assert imgs == [] and "image attached" not in out
    assert (
        "image NOT attached: this device server's image budget is spent (120/120); the frame is "
        'pinned all the same, and your code can read it (Robot.raw_oak(seq=41, run="3fa9c2d1")) '
        "or save_dir can write it"
    ) in out
    assert box.head_pins.get(41, run=RUN)[0] is not None
    assert _events(box, "device_result", tool="head_look", frame=41)[0]["attached"] is False


async def test_uncalibrated_look_shows_the_image_and_says_pointing_is_refused(
    tmp_path, _fresh_calib_cache
):
    box = _look_box(tmp_path)
    tap = box.tap
    calib_doc = T_STOCK
    on_axis = (np.asarray(calib_doc) @ [0.0, 0.0, 0.5, 1.0])[:3]  # 0.5 m down the optical axis
    behind = (np.asarray(calib_doc) @ [0.0, 0.0, -0.5, 1.0])[:3]
    tps = [on_axis.tolist(), behind.tolist()]
    out, imgs, _ = await _look(box, lambda: _offer(tap, 3), torso_points=tps)
    assert len(imgs) == 1, "the picture comes without a calibration (D13)"
    assert (
        "calibration: not calibrated: no head-camera calibration is installed on this robot; "
        "torso_points and point_to_3d refuse, the picture still works"
    ) in out
    assert "torso points: not drawn (not calibrated: no head-camera calibration" in out
    assert _events(box, "device_result", tool="head_look", ok=True)[-1]["calibrated"] is False

    _install(tmp_path)
    calib, _ = hoc.load_head_calib(tmp_path / "head_oak_calib.json")
    out, imgs, _ = await _look(box, frame=3, torso_points=tps)
    assert f"calibration: ok (calib {calib.calib_id})" in out and len(imgs) == 1
    # the optical axis lands on the principal point (the lens bends nothing there)
    x, y, z = on_axis
    assert f"T1 [{x:.3f}, {y:.3f}, {z:.3f}] m -> (639.5, 388.3)" in out, out
    assert "T2 [" in out and ": not in this camera's view" in out
    assert _events(box, "device_result", tool="head_look", ok=True)[-1]["calibrated"] is True

    # another camera in the head: the calibration does not apply to its frames, and says why
    out, imgs, _ = await _look(box, lambda: _offer(tap, 4, device_id="OTHER"), torso_points=tps)
    assert len(imgs) == 1 and "calibration: not calibrated for this frame: it comes from" in out
    assert "torso points: not drawn (not calibrated for this frame" in out


async def test_save_dir_stays_in_the_scratch_and_raw_jpg_is_the_wire_bytes(
    tmp_path, _fresh_calib_cache
):
    box = _look_box(tmp_path)
    tap = box.tap
    scratch = tmp_path / "scratch"
    out, imgs, took = await _look(box, save_dir="/etc")
    assert out == f"ERROR: save_dir must be inside your scratch ({scratch.resolve()})"
    assert took < 0.2, "refused before any wait"
    outside = tmp_path / "outside"
    outside.mkdir()
    (scratch / "escape").symlink_to(outside, target_is_directory=True)
    out, _, _ = await _look(box, save_dir="escape")
    assert out.startswith("ERROR: save_dir must be inside your scratch")

    _install(tmp_path)
    out, _, _ = await _look(box, lambda: _offer(tap, 6, depth=True), save_dir="task-1/look")
    d = scratch / "task-1" / "look" / f"frame_6_{RUN}"  # a folder of the frame's own
    assert f"saved: {d.resolve()} (raw.jpg, meta.json, calib.json, depth.npz)" in out, out
    assert (d / "raw.jpg").read_bytes() == _wire_jpeg(6)  # byte for byte: never re-encoded
    meta = json.loads((d / "meta.json").read_text())
    assert (meta["frame"], meta["run"], meta["calibration"]) == (6, RUN, "ok")
    assert meta["rgb"]["seq"] == 6 and meta["rgb"]["K"] == K and meta["depth"]["seq"] == 6
    assert meta["body"]["seq_marker"] == 6 and meta["t_cap"] == meta["rgb"]["t_cap"]
    assert json.loads((d / "calib.json").read_text()) == json.loads(
        (tmp_path / "head_oak_calib.json").read_text()
    )
    z = np.load(d / "depth.npz", allow_pickle=False)
    assert np.array_equal(z["depth_mm"], _depth_img(6)) and z["depth_mm"].dtype == np.uint16
    assert (int(z["seq"]), str(z["run"]), str(z["geometry"])) == (6, RUN, "raw")
    assert np.array_equal(z["K"], np.asarray(K_D)) and z["dist"].shape == (14,)

    # a link the agent planted where a file goes is refused, never written through; the files
    # this save did not write are removed from the frame's folder, a link by itself, never its
    # target
    secret = outside / "gate_token"
    secret.write_text("TOKEN")
    trap = scratch / "task-1" / "trap" / f"frame_7_{RUN}"
    trap.mkdir(parents=True)
    (trap / "raw.jpg").symlink_to(secret)
    (trap / "depth.npz").symlink_to(secret)
    out, imgs, _ = await _look(box, lambda: _offer(tap, 7), save_dir="task-1/trap")
    assert secret.read_text() == "TOKEN", "the link target was written through"
    assert "raw.jpg not written" in out and "meta.json" in out and len(imgs) == 1
    assert "depth.npz not written (this frame has no depth)" in out
    assert sorted(p.name for p in trap.iterdir()) == ["calib.json", "meta.json"]
    # a link where the frame's folder goes: nothing is written, and the look still answers
    (scratch / "task-1" / "trap2").mkdir()
    (scratch / "task-1" / "trap2" / f"frame_8_{RUN}").symlink_to(outside)
    out, imgs, _ = await _look(box, lambda: _offer(tap, 8), save_dir="task-1/trap2")
    assert f"frame_8_{RUN} is not a plain directory" in out and len(imgs) == 1, out
    assert sorted(p.name for p in outside.iterdir()) == ["gate_token"]


async def test_each_look_saves_into_a_folder_of_its_own(tmp_path, _fresh_calib_cache):
    """A second look into the same save_dir left the first frame's
    depth.npz and calib.json beside its own raw.jpg and meta.json, so code reading the folder
    paired one frame's pixels with another's depth. Each frame now has its own folder, and a
    folder saved again holds only what that save wrote."""
    box = _look_box(tmp_path)
    tap = box.tap
    calib = _install(tmp_path)
    out, _, _ = await _look(box, lambda: _offer(tap, 1, depth=True), save_dir="t/looks")
    one = (tmp_path / "scratch" / "t" / "looks" / f"frame_1_{RUN}").resolve()
    assert f"saved: {one} (raw.jpg, meta.json, calib.json, depth.npz)" in out, out
    calib.unlink()  # revoked: the next look has no calibration, and its frame no depth
    hoc._CACHE.clear()
    out, _, _ = await _look(box, lambda: _offer(tap, 2), save_dir="t/looks")
    two = one.parent / f"frame_2_{RUN}"
    assert f"saved: {two} (raw.jpg, meta.json, calib.json not written" in out, out
    assert sorted(p.name for p in one.parent.iterdir()) == [f"frame_1_{RUN}", f"frame_2_{RUN}"]
    assert sorted(p.name for p in one.iterdir()) == [
        "calib.json",
        "depth.npz",
        "meta.json",
        "raw.jpg",
    ]
    assert sorted(p.name for p in two.iterdir()) == ["meta.json", "raw.jpg"]
    assert (two / "raw.jpg").read_bytes() == _wire_jpeg(2)
    assert json.loads((two / "meta.json").read_text())["frame"] == 2
    assert np.load(one / "depth.npz", allow_pickle=False)["seq"] == 1

    # frame 1 shown again and saved without a calibration: its folder loses the calib.json the
    # first save wrote, since this save's meta.json says no calibration applies
    out, _, _ = await _look(box, frame=1, save_dir="t/looks")
    assert f"saved: {one} (raw.jpg, meta.json, calib.json not written" in out, out
    assert sorted(p.name for p in one.iterdir()) == ["depth.npz", "meta.json", "raw.jpg"]
    assert json.loads((one / "meta.json").read_text())["calibration"].startswith("not calibrated")
    # the camera restarts and its frame 1 is another picture: another folder
    out, _, _ = await _look(box, lambda: _offer(tap, 1, run="bbbb0002"), save_dir="t/looks")
    assert "frame_1_bbbb0002 (raw.jpg, meta.json" in out, out
    assert (one.parent / "frame_1_bbbb0002" / "raw.jpg").read_bytes() == _wire_jpeg(1, "bbbb0002")
    assert (one / "raw.jpg").read_bytes() == _wire_jpeg(1)


def test_the_save_folder_name_keeps_only_safe_letters_of_the_run():
    """The run is the wire's text: it never makes a path of the folder name."""
    from capra.device.tools import _head_save_dir

    assert _head_save_dir(_pin(3, run="../../etc")) == "frame_3_etc"
    assert _head_save_dir(_pin(3, run="ab/cd-ef_gh")) == "frame_3_abcd-ef_"
    assert _head_save_dir(_pin(3, run="")) == "frame_3_norun"
    assert _head_save_dir(_pin(3, run="é日本")) == "frame_3_norun"


async def test_head_look_emits_the_pinned_jpeg_as_an_artifact_event(tmp_path):
    from capra.device.events import EventPublisher

    class Lane(EventPublisher):
        """The real publisher, socketless, keeping what it stamped."""

        def __init__(self):
            super().__init__(None)
            self.events = []

        def emit(self, kind, **fields):
            ev = super().emit(kind, **fields)
            self.events.append(ev)
            return ev

    box = _look_box(tmp_path)
    box.events = Lane()
    out, _, _ = await _look(box, lambda: _offer(box.tap, 14, depth=True), crop=[100, 700], zoom=3)
    (res,) = _events(box, "device_result", tool="head_look")
    assert res["ok"] is True and (res["frame"], res["run"]) == (14, RUN)
    assert res["crop"] == [100.0, 700.0] and res["zoom"] == 3.0 and res["depth"] is True
    assert res["calibrated"] is False and res["attached"] is True and res["pins"] == 1
    (art,) = _events(box, "artifact")
    wire = _wire_jpeg(14)
    assert (art["tool"], art["path"], art["mime"], art["kind_of"]) == (
        "head_look",
        "head/14.jpg",
        "image/jpeg",
        "read",
    )
    assert base64.b64decode(art["inline_b64"]) == wire
    assert art["bytes"] == len(wire) and art["sha256"] == hashlib.sha256(wire).hexdigest()
    assert (art["frame"], art["run"]) == (14, RUN)
    assert art["t_cap"] == pytest.approx(box.head_pins.get(14, run=RUN)[0].t_cap)
    # the lane's own event number is untouched by the frame's
    assert [e["seq"] for e in box.events.events] == list(range(1, len(box.events.events) + 1))

    # a frame too large to ride inline goes as its hash and size (the harness's 512 KB rule)
    rng = np.random.default_rng(3)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (800, 1280, 3), dtype=np.uint8)).save(
        buf, "JPEG", quality=95
    )
    big = buf.getvalue()
    assert len(big) > 512 * 1024

    def feed():
        frame = _rgb(15, time.time())
        box.tap.offer([frame[0], frame[1], big], now=time.time())

    out, imgs, _ = await _look(box, feed)
    assert out.startswith("head camera: frame 15 ") and len(imgs) == 1
    art = _events(box, "artifact")[-1]
    assert art["frame"] == 15 and art["inline_dropped"] is True and "inline_b64" not in art
    assert art["bytes"] == len(big) and art["sha256"] == hashlib.sha256(big).hexdigest()


@pytest.mark.parametrize(
    "kw, says",
    [
        ({"crop": [640]}, "crop must be the [u, v] camera pixel to centre on"),
        ({"crop": [640, 400], "zoom": "near"}, "zoom a number from 1 to 3"),
        ({"crop": [[640, 400]]}, "crop must be the [u, v] camera pixel to centre on"),
        ({"crop": ["640", "400"]}, "crop must be the [u, v] camera pixel to centre on"),
        ({"crop": [640, 400], "zoom": True}, "zoom a number from 1 to 3"),
        ({"points": [[1, 2, 3]]}, "points must be a list of [u, v] camera pixels"),
        ({"points": ["12"]}, "points must be a list of [u, v] camera pixels"),
        ({"points": [[1, float("nan")]]}, "points must be a list of [u, v] camera pixels"),
        ({"points": [[1, 2]] * 17}, "at most 16 of them"),
        ({"torso_points": [[0.3, 0.1]]}, "torso_points must be a list of [x, y, z] metres"),
        ({"torso_points": "above the cup"}, "torso_points must be a list of [x, y, z] metres"),
    ],
    ids=[
        "crop",
        "zoom",
        "crop_nested",
        "crop_text",
        "zoom_bool",
        "point3",
        "point_str",
        "point_nan",
        "too_many",
        "torso2",
        "torso_text",
    ],
)
async def test_bad_arguments_are_refused_before_any_wait(tmp_path, kw, says):
    box = _look_box(tmp_path)
    _offer(box.tap, 3)
    out, imgs, took = await _look(box, **kw)
    assert out.startswith("REFUSED: ") and says in out and imgs == [], out
    assert took < 0.2 and len(box.head_pins) == 0


def test_scratch_dir_is_one_rule_for_every_tool(tmp_path):
    """observe(save_dir), upper_body(record_dir) and head_look(save_dir) share it."""
    box = _toolbox()
    root = tmp_path / "scratch"
    root.mkdir()
    box.agent_scratch_root = str(root)
    sink, err = box._scratch_dir("a/b")
    assert err == "" and sink.path == (root / "a" / "b").resolve() and sink.path.is_dir()
    sub = sink.sub("views")
    assert sub.path == sink.path / "views" and sub.path.is_dir()
    sub.close()
    sink.close()
    sink, err = box._scratch_dir(str(root / "abs"))
    assert err == "" and sink.path == (root / "abs").resolve()
    sink.close()
    assert box._scratch_dir("/etc", "record_dir") == (
        None,
        f"ERROR: record_dir must be inside your scratch ({root.resolve()})",
    )
    assert box._scratch_dir("../x")[1].startswith("ERROR: save_dir must be inside your scratch")
    (root / "file").write_text("x")
    sink, err = box._scratch_dir("file")
    assert sink is None and err.startswith(f"ERROR: save_dir {(root / 'file').resolve()} is not")
    # still as before the fd walk: a '..' that stays inside, and a link that points inside
    sink, err = box._scratch_dir("a/../c")
    assert err == "" and sink.path == (root / "c").resolve()
    sink.close()
    (root / "real").mkdir()
    (root / "alias").symlink_to(root / "real", target_is_directory=True)
    sink, err = box._scratch_dir("alias/x")
    assert err == "" and sink.path == (root / "real" / "x").resolve()
    with sink.open("f.txt") as fh:
        fh.write(b"in")
    sink.close()
    assert (root / "real" / "x" / "f.txt").read_bytes() == b"in"
    sink, err = box._scratch_dir("a\0b")
    assert sink is None and err.startswith("ERROR: save_dir 'a\\x00b' is not a directory name")


def _swap_on_first_mkdir(monkeypatch, victim: Path, target: Path) -> list:
    """os.mkdir, which both the old name-based code (pathlib's mkdir) and the fd walk call, made
    to swap `victim` for a link to `target` at its first call into the scratch: after
    _scratch_dir's check, before anything is made or opened. The agent owns its scratch, so it
    can do exactly this, at any moment."""
    real = os.mkdir
    swapped: list = []

    def mkdir(path, *args, **kw):
        if not swapped and ("scratch" in str(path) or str(path) in ("a", "b", "c")):
            swapped.append(str(path))
            victim.rename(victim.with_name(victim.name + "_moved"))
            victim.symlink_to(target, target_is_directory=True)
        return real(path, *args, **kw)

    monkeypatch.setattr(os, "mkdir", mkdir)
    return swapped


@pytest.mark.parametrize("victim", ["ancestor", "root"])
def test_scratch_dir_is_reached_by_fd_so_a_link_swapped_in_after_the_check_is_refused(
    tmp_path, monkeypatch, victim
):
    """_scratch_dir checked the resolved name, then made and opened the
    directory by its name, and O_NOFOLLOW guarded the last name only. An ancestor swapped for a
    link between the two (the scratch root itself included: the harness root it sits in is
    group-writable by the agent) took the device server's writes out of the scratch. Now every
    name from the root down is entered by fd with O_NOFOLLOW: the swap is refused, and nothing
    lands outside."""
    box = _toolbox()
    root = tmp_path / "scratch"
    (root / "a").mkdir(parents=True)
    box.agent_scratch_root = str(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    swap = root / "a" if victim == "ancestor" else root
    swapped = _swap_on_first_mkdir(monkeypatch, swap, outside)
    sink, err = box._scratch_dir("a/b/c")
    monkeypatch.undo()
    assert swapped, "the swap never happened"
    if sink is not None:  # the old code: the writes go through the link
        with sink.open("raw.jpg") as fh:
            fh.write(b"frame")
        sink.close()
    assert list(outside.rglob("*")) == [], "the writes left the scratch"
    assert sink is None and err.startswith("ERROR: save_dir ") and "not a plain directory" in err


async def test_head_look_save_dir_swapped_after_the_check_writes_nothing_outside(
    tmp_path, monkeypatch
):
    """The same swap through the tool: the look answers, and its files are not written."""
    box = _look_box(tmp_path)
    scratch = tmp_path / "scratch"
    (scratch / "a").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    swapped = _swap_on_first_mkdir(monkeypatch, scratch / "a", outside)
    out, imgs, _ = await _look(box, lambda: _offer(box.tap, 4, depth=True), save_dir="a/b")
    monkeypatch.undo()
    assert swapped and list(outside.rglob("*")) == [], "the writes left the scratch"
    assert out.startswith("ERROR: save_dir ") and "not a plain directory" in out, out


needs_model = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="twin_upper_body validates against the model (run with --with mujoco)",
)


@needs_model
async def test_twin_upper_body_record_dir_is_the_one_scratch_rule(tmp_path, monkeypatch):
    """twin_upper_body(record_dir) checked and opened its directory by name on its own: it now goes through _scratch_dir, so the swap after the
    check writes nothing outside, and a directory outside is said in the same words."""
    from capra.device.upper_body import SONIC_IDLE

    idle = list(SONIC_IDLE)

    class _Twin:
        tap = None

        async def drive_status(self):
            return {"status": "ok", "upper_body_hold": idle}

        async def scene_get(self):
            return {"status": "ok", "objects": []}

        async def ready(self):
            return None

        async def rehearse_upper_body(self, rows, hold, duration_s):
            return {
                "result": {"status": "done"},
                "samples": [idle] * 3,
                "stamps": [0.0, 0.05, 0.1],
                "t_go": 0.07,
                "scene_before": {"objects": []},
                "scene_after": {"objects": []},
            }

    box = _look_box(tmp_path)
    box.twin = _Twin()
    scratch = tmp_path / "scratch"
    (scratch / "a").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    swapped = _swap_on_first_mkdir(monkeypatch, scratch / "a", outside)
    out = await box.twin_upper_body(motion="wave_right", record_dir="a/b")
    monkeypatch.undo()
    assert swapped and list(outside.rglob("*")) == [], "the record left the scratch"
    assert out.startswith("REHEARSED") and "record not written (record_dir " in out, out
    assert "not a plain directory" in out

    out = await box.twin_upper_body(motion="wave_right", record_dir="plays")
    assert out.startswith("REHEARSED") and "\nrecord: " in out, out
    assert len(list((scratch / "plays").glob("twin_upper_body_*.json"))) == 1
    out = await box.twin_upper_body(motion="wave_right", record_dir="/etc")
    inside = f"record not written (record_dir must be inside your scratch ({scratch.resolve()}))"
    assert inside in out, out


# ---- the lane ---------------------------------------------------------------------------------


def test_head_tools_ride_the_rawnav_lane_only_and_only_with_an_oak_wire():
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox, tool_names
    from capra.device.tools import HEAD_TOOLS, LANE_TOOLS, TWIN_TOOLS

    assert HEAD_TOOLS == {"head_look", "point_to_3d"} and HEAD_TOOLS <= LANE_TOOLS
    for name in sorted(HEAD_TOOLS):  # both are tools: public coroutines of the Toolbox
        assert asyncio.iscoroutinefunction(getattr(Toolbox, name, None)), name

    def served(**kw) -> set:
        return set(tool_names(build_toolbox(DeviceConfig(events_pub="", **kw))))

    # raw 17: the gripper and the grasp lane ride it
    assert len(served(toolset="raw")) == 17
    # the raw toolset is the only one: any other label is refused at build, never served
    with pytest.raises(ValueError):
        served(toolset="full")
    assert HEAD_TOOLS <= served(toolset="raw")
    # no OAK wire: no head tools, rather than tools that could never answer
    no_oak = served(toolset="raw", oak_wire="")
    assert len(no_oak) == 12 and not no_oak & HEAD_TOOLS
    # the twin lane adds its own, the head tools stay
    twin = served(toolset="raw", twin_drive="tcp://127.0.0.1:1", twin_socket="ipc:///tmp/x")
    assert twin == served(toolset="raw") | TWIN_TOOLS and len(twin) == 17 + len(TWIN_TOOLS)
    # the box carries the calibration's path and the pins /raw/oak?seq= shares
    box = build_toolbox(DeviceConfig(events_pub="", toolset="raw", head_calib_path="/x/c.json"))
    assert box.head_calib_path == "/x/c.json" and isinstance(box.head_pins, hv.PinStore)
    assert len(box.head_pins) == 0


def test_mcp_head_look_returns_exactly_one_image_block(tmp_path):
    """Over the REAL mounted MCP surface: listed on the raw arm, and a call returns its text
    and exactly one image block."""
    pytest.importorskip("mcp")
    from starlette.testclient import TestClient

    from capra.device.server import build_app

    box = _look_box(tmp_path)
    _offer(box.tap, 21, time.time() - 0.2, depth=True)  # fresh; the look falls back to it
    with TestClient(build_app(box)) as c:

        def rpc(method, params, id=1):
            r = c.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": id, "method": method, "params": params},
                headers={"Accept": "application/json, text/event-stream"},
                follow_redirects=True,
            )
            assert r.status_code in (200, 202), r.text[:200]
            return r.text.replace(" ", "")

        rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        )
        listing = rpc("tools/list", {}, id=2)
        assert '"name":"head_look"' in listing and '"name":"point_to_3d"' in listing
        body = rpc(
            "tools/call", {"name": "head_look", "arguments": {"crop": [640, 400], "zoom": 2}}, id=3
        )
        assert body.count('"type":"image"') == 1, body[:400]
        assert "headcamera:frame21" in body and "imageattached(768x480)" in body


def test_head_tool_docstrings_and_refusals_name_no_withheld_tool():
    """What the agent reads of the head tools: their docstrings (the MCP schema), every string in
    their code and in the helpers they reach (returns and refusals), and head_view's words, which
    they pass on verbatim. None may name a tool the raw arm withholds."""
    import ast
    import inspect

    from test_no_tool_name_leaks import NEVER_NAME, _hits

    from capra.device import tools as tl
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox, tool_names

    served = set(tool_names(build_toolbox(DeviceConfig(events_pub="", toolset="raw"))))
    withheld = set(NEVER_NAME) - served
    assert "look_closer" in withheld and "views" in withheld and "detections" in withheld

    src = inspect.getsource(tl)
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Toolbox")
    methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)}
    module_fns = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    todo = [n for n in sorted(tl.HEAD_TOOLS) if n in methods]
    assert "head_look" in todo
    reach: set = set()
    while todo:
        name = todo.pop()
        if name in reach:
            continue
        reach.add(name)
        fn = methods.get(name) or module_fns[name]
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and node.attr in methods:
                todo.append(node.attr)
            if isinstance(node, ast.Name) and node.id in module_fns:
                todo.append(node.id)
    assert {"_head_frame", "_head_pins", "_scratch_dir", "_coords", "_head_save"} <= reach
    for name in sorted(reach):
        fn = methods.get(name) or module_fns[name]
        strings = [
            n.value
            for n in ast.walk(fn)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        ]
        assert not _hits("\n".join(strings), withheld), (name, _hits("\n".join(strings), withheld))
    for name in sorted(tl.HEAD_TOOLS & set(methods)):
        doc = inspect.getdoc(getattr(Toolbox, name)) or ""
        assert len(doc) > 200 and not _hits(doc, withheld), (name, _hits(doc, withheld))
    hv_src = Path(hv.__file__).read_text()
    hv_strings = [
        n.value
        for n in ast.walk(ast.parse(hv_src))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    assert not _hits("\n".join(hv_strings), withheld)
    assert not _hits(hv_src, withheld)
