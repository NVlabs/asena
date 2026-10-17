"""What the agent sees of the head OAK, and which frames it may point in.

head_look shows a window of the raw 1280x800 CAM_A frame, and point_to_3d answers in a frame the
agent looked at. This module holds their geometry, their picture and their words; the tools in
asena/device/tools.py read the wires, call these and attach. PIL and numpy only, plus the camera
model and the calibration loader from asena.sensors: no mujoco at import (gripper_marks loads
upper_body's model when it is called, off the event loop).

THE WINDOW. A Window is the part of the frame the picture shows: (u0, v0) its first full-frame
column and row, (w, h) its extent in full-frame pixels, s display pixels per full-frame pixel. The
picture is always DISPLAY_W x DISPLAY_H, exactly the width Toolbox._attach passes through without
resizing, so the one resample between the camera's pixels and the agent's picture is this module's.
Pixel centres sit at integers on both sides (OpenCV's convention, and oak_geometry's): display pixel
x shows full-frame u = u0 + (x + 0.5) / s - 0.5, which is PIL's resize(box=) exactly. A grey dot
read off the attached picture, _attach's JPEG q80 included, maps back to its camera pixel within
0.02-0.11 px over the whole frame, zoom 2, zoom 3 and a corner window (measured by
tests/device/test_head_look.py; the naive u = u0 + x / s is 0.29-0.47 px off there).

THE RULERS are labelled in full-frame pixels, the numbers point_to_3d takes, at a 1-2-5 step whose
lines fall at least RULER_GAP_PX display pixels apart. Small crosses mark where the ruler lines
meet, so a spot in the middle of the picture reads without running an eye to the edge.

PINS. A frame the agent looked at is pinned with its depth partner and the body sample of its
capture time, keyed by (run, seq): seq restarts with the camera unit, run never repeats. The store
keeps the last PIN_MAX looks for PIN_TTL_S. The agent thinks about 100 s between moves on the
robot, so a 60 s limit would lapse a pin between the look and the pointing; the time limit only
bounds memory, and body_moved is the real gate. The tools take a
frame number alone, so a number held from two camera runs is refused until one of them lapses,
never settled for the newer (PinStore.lookup).

THE GRIPPER. head_look(gripper=) draws the YAM jaws into a frame through the calibration:
the gripper as the frame shows it, where the pending arm proposal ends, or at a pose the agent
passes. The points are upper_body's MuJoCo FK, the one geometry the solver, the validator and the
calibration's FK already share; no second FK is added here. They are projected WITH the
lens: pinhole alone puts the idle grip below the frame. Without a calibration for the frame the
overlay refuses by name and the picture still comes.

Every string here can reach the agent word for word: it says what to do next, and it names no tool
the device does not serve.
"""

from __future__ import annotations

import io
import math
import numbers
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from asena.sensors import head_oak_calib as hoc
from asena.sensors import oak_geometry as og

__all__ = [
    "DISPLAY_H",
    "DISPLAY_W",
    "FRAME_H",
    "FRAME_W",
    "GRIPPER_MODES",
    "GRIPPER_SIDES",
    "MOVED_ODOM_M",
    "MOVED_TILT_DEG",
    "MOVED_WAIST_RAD",
    "OAK_STALE_S",
    "PIN_MAX",
    "PIN_TTL_S",
    "POINT_SIGMA_PX",
    "RULER_GAP_PX",
    "ZOOM_MAX",
    "ZOOM_MIN",
    "Pin",
    "PinStore",
    "Window",
    "body_moved",
    "capture_age_s",
    "capture_time",
    "gripper_draw",
    "gripper_marks",
    "gripper_words",
    "load_calib_for",
    "odometry_not_compared",
    "render",
    "ruler_step",
    "window",
]

#: the head OAK's frame: CAM_A, raw, at its native size — the image the calibration is solved in
FRAME_W, FRAME_H = 1280, 800
#: the picture the agent gets. 768 is Toolbox.ATTACH_MAX_W: a wider picture would be resized
#: there, a second resample the rulers know nothing about
DISPLAY_W, DISPLAY_H = 768, 480
#: a frame older than this by its CAPTURE time is stale, however recently it arrived (the time a
#: frame was received says nothing about when the camera saw it)
OAK_STALE_S = 2.0
#: how many looks stay pinned, and for how long
PIN_MAX = 8
PIN_TTL_S = 600.0
#: body_moved's limits. The head rides the torso, and the torso turns with the waist: 0.01 rad of
#: waist pitch moves the grip about 4 mm. The rotation is the pelvis IMU's whole angle, heading
#: included: a turn in place barely moves the odometry, yet the camera then faces elsewhere.
#: (Open, not measured: the IMU's heading may drift past 1 degree over a 10 min pin; a refusal
#: then costs only a new look.)
MOVED_TILT_DEG = 1.0
MOVED_ODOM_M = 0.01
MOVED_WAIST_RAD = 0.01
#: point_to_3d's pointing error, 1-sigma, in full-frame pixels
POINT_SIGMA_PX = 1.0
#: the zoom a window may take, in display pixels per full-frame pixel. The whole frame shows at
#: 0.6, so zoom 1 is already a close-up: 768x480 camera pixels, one for one
ZOOM_MIN, ZOOM_MAX = 1.0, 3.0
#: the rulers' smallest gap between two labelled lines, in display pixels
RULER_GAP_PX = 56
#: the body wire's waist joints: q[12:15] = waist yaw, roll, pitch (upper_body.BODY_JOINTS_29)
WAIST_Q = slice(12, 15)


# ---- the window -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """The part of the frame a picture shows. (u0, v0) is its first full-frame column and row
    (PIL's box corner), (w, h) its extent in full-frame pixels, s display pixels per full-frame
    pixel; the picture is w * s x h * s = DISPLAY_W x DISPLAY_H. Both conversions take scalars or
    numpy arrays."""

    u0: float
    v0: float
    w: float
    h: float
    s: float

    def to_display(self, u, v):
        """Full-frame pixel (u, v) -> the display pixel (x, y) that shows it."""
        return (u - self.u0 + 0.5) * self.s - 0.5, (v - self.v0 + 0.5) * self.s - 0.5

    def to_frame(self, x, y):
        """Display pixel (x, y) -> the full-frame pixel (u, v) it shows."""
        return self.u0 + (x + 0.5) / self.s - 0.5, self.v0 + (y + 0.5) / self.s - 0.5

    @property
    def box(self) -> tuple[float, float, float, float]:
        """(u0, v0, u0 + w, v0 + h): PIL's resize box, in pixel-edge coordinates."""
        return self.u0, self.v0, self.u0 + self.w, self.v0 + self.h

    @property
    def span(self) -> tuple[float, float, float, float]:
        """(u_lo, v_lo, u_hi, v_hi): the window's edges in full-frame pixel coordinates (pixel
        centres at integers), the range a point must lie in to be shown."""
        return self.u0 - 0.5, self.v0 - 0.5, self.u0 + self.w - 0.5, self.v0 + self.h - 0.5

    def contains(self, u, v) -> bool:
        """Whether the full-frame pixel (u, v) is shown (a non-finite one is not)."""
        lo_u, lo_v, hi_u, hi_v = self.span
        return bool(lo_u <= u <= hi_u and lo_v <= v <= hi_v)


def _real(x) -> bool:
    """Whether x is a number (numpy's included), never a bool or a text that reads as one."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool | np.bool_)


def window(center=None, zoom: float = 2.0, w: int = FRAME_W, h: int = FRAME_H) -> Window:
    """The window a look shows: the whole w x h frame when `center` is None (zoom is then
    ignored), else DISPLAY_W / zoom x DISPLAY_H / zoom full-frame pixels around `center` = (u, v).

    zoom is clamped to ZOOM_MIN..ZOOM_MAX (and up, for a frame smaller than the picture at zoom
    1), and the window is moved, not shrunk, to stay inside the frame: a centre near a corner
    gives the corner's window. Its first column and row are whole pixels, so an integer zoom shows
    each camera pixel as a whole block. A ValueError, in words the agent can act on, for a centre
    that is not two numbers, a zoom that is not a number, or a whole frame of another shape than
    the picture. Numbers only: a nested [[u, v]], a "640" or a True is refused here, up front,
    never turned into a pixel (np.asarray(...).ravel() would pass [[640, 400]], and the look
    would crash after its wait)."""
    w, h = int(w), int(h)
    if center is None:
        s = DISPLAY_W / w
        if abs(h * s - DISPLAY_H) > 1e-6:
            raise ValueError(
                f"a {w}x{h} frame is not the shape of the {DISPLAY_W}x{DISPLAY_H} picture"
            )
        return Window(0.0, 0.0, float(w), float(h), s)
    c, z = np.zeros(0), float("nan")
    if isinstance(center, list | tuple | np.ndarray) and np.ndim(center) == 1 and _real(zoom):
        items = list(center)
        if len(items) == 2 and all(_real(x) for x in items):
            c, z = np.array([float(x) for x in items]), float(zoom)
    if c.size != 2 or not (np.isfinite(c).all() and math.isfinite(z)):
        raise ValueError(
            "crop must be the [u, v] camera pixel to centre on (two numbers, the rulers' "
            f"units) and zoom a number from {ZOOM_MIN:g} to {ZOOM_MAX:g}"
        )
    floor = max(ZOOM_MIN, DISPLAY_W / w, DISPLAY_H / h)
    s = max(floor, min(z, ZOOM_MAX))
    ww, hh = DISPLAY_W / s, DISPLAY_H / s
    # the edge a centred window starts at, rounded to a whole pixel, then kept inside the frame
    u0 = min(max(float(round(c[0] + 0.5 - ww / 2.0)), 0.0), w - ww)
    v0 = min(max(float(round(c[1] + 0.5 - hh / 2.0)), 0.0), h - hh)
    return Window(u0, v0, ww, hh, s)


def ruler_step(s: float, min_gap_px: float = RULER_GAP_PX) -> int:
    """The rulers' step in full-frame pixels at s display pixels per full-frame pixel: the
    smallest of 1, 2, 5, 10, 20, 50, 100, ... whose lines fall at least min_gap_px display pixels
    apart. 100 for the whole frame (s = 0.6), 50 at zoom 2, 20 at zoom 3."""
    s = float(s)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(f"a display scale is a positive number, not {s}")
    mag = 1
    while True:
        for m in (1, 2, 5):
            if m * mag * s >= min_gap_px:
                return m * mag
        mag *= 10


# ---- the picture ----------------------------------------------------------------------------

#: the rulers' colour, and the dark halo every line and letter gets, so both read on any scene
RULER = (255, 225, 40)
HALO = (0, 0, 0)
#: a mark's colour when it names none (amber)
MARK = (255, 190, 40)
_TICK = 8  # ruler tick length at the picture's edge, display px
_CROSS = 4  # arm of the crosses where the ruler lines meet
_RING = 7  # a point mark's ring radius; the ring and its arms leave the point's own pixels bare
_ARM = (10, 16)
_FONTS: dict[int, object] = {}
#: the bold faces tried, in order; PIL's default face when the computer has none of them
_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)
#: the size the base face is loaded at; every other size is a font_variant of it
_FONT_BASE_PX = 28
_FONT_BASE = None


def _base_font():
    """The first bold face of _FONT_PATHS this computer has, loaded once at _FONT_BASE_PX; PIL's
    default face otherwise (a small letter beats no letter)."""
    global _FONT_BASE
    if _FONT_BASE is None:
        from PIL import ImageFont

        for path in _FONT_PATHS:
            try:
                _FONT_BASE = ImageFont.truetype(path, _FONT_BASE_PX)
                break
            except OSError:
                continue
        else:
            _FONT_BASE = ImageFont.load_default()
    return _FONT_BASE


def _font(px: int):
    """The base face at px, resized with font_variant; a bitmap face stays as is."""
    f = _FONTS.get(px)
    if f is None:
        base = _base_font()
        try:
            f = base.font_variant(size=px)
        except Exception:  # noqa: BLE001 — a bitmap face has one size
            f = base
        _FONTS[px] = f
    return f


def _text(draw, xy, s: str, fill, px: int) -> None:
    draw.text(xy, s, fill=fill, font=_font(px), stroke_width=2, stroke_fill=HALO)


def _text_size(draw, s: str, px: int) -> tuple[float, float]:
    x0, y0, x1, y1 = draw.textbbox((0, 0), s, font=_font(px), stroke_width=2)
    return x1 - x0, y1 - y0


def _line(draw, pts, fill, width: int = 1) -> None:
    """A line with a dark halo two pixels wider than itself."""
    draw.line(pts, fill=HALO, width=width + 2)
    draw.line(pts, fill=fill, width=width)


def _draw_rulers(draw, win: Window) -> None:
    step = ruler_step(win.s)
    lo_u, lo_v, hi_u, hi_v = win.span
    us = range(math.ceil(lo_u / step) * step, math.floor(hi_u / step) * step + 1, step)
    vs = range(math.ceil(lo_v / step) * step, math.floor(hi_v / step) * step + 1, step)
    xs = [(u, float(win.to_display(u, 0.0)[0])) for u in us]
    ys = [(v, float(win.to_display(0.0, v)[1])) for v in vs]
    W, H = DISPLAY_W, DISPLAY_H
    inner = _TICK + _CROSS + 2
    for _, x in xs:
        for _, y in ys:
            if inner <= x <= W - 1 - inner and inner <= y <= H - 1 - inner:
                _line(draw, [(x - _CROSS, y), (x + _CROSS, y)], RULER)
                _line(draw, [(x, y - _CROSS), (x, y + _CROSS)], RULER)
    px = 12
    _, row_h = _text_size(draw, "0", px)
    for u, x in xs:
        _line(draw, [(x, 0), (x, _TICK)], RULER)
        _line(draw, [(x, H - 1 - _TICK), (x, H - 1)], RULER)
        tw, _ = _text_size(draw, str(u), px)
        _text(draw, (min(max(x - tw / 2.0, 1.0), W - 1 - tw), _TICK + 1), str(u), RULER, px)
    for v, y in ys:
        _line(draw, [(0, y), (_TICK, y)], RULER)
        _line(draw, [(W - 1 - _TICK, y), (W - 1, y)], RULER)
        if y < _TICK + row_h + 8:  # the u labels' row owns the top-left corner
            continue
        # hung just under its tick: level with it, the tick reads as a minus sign ("-100")
        _text(draw, (2, min(y + 3, H - 2 - row_h)), str(v), RULER, px)


def _xy(win: Window, u, v) -> tuple[float, float] | None:
    """A full-frame point on the display, or None when it is not a finite point. Clamped far
    outside the picture, so a wild coordinate cannot make PIL draw kilometres of line."""
    try:
        x, y = win.to_display(float(u), float(v))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    lim = 4.0 * max(DISPLAY_W, DISPLAY_H)
    return min(max(x, -lim), lim), min(max(y, -lim), lim)


def _draw_marks(draw, win: Window, marks) -> None:
    """Each mark, in full-frame pixels: {"u", "v"} a point; {"box": [u0, v0, u1, v1]} a
    rectangle; {"poly": [[u, v], ...], "closed": bool} a polyline. Each may carry "label" and
    "color" (r, g, b). A mark that is not a finite shape is not drawn: the tool says which of the
    caller's points fall outside the window (Window.contains)."""
    px = 13
    for m in marks or ():
        if not isinstance(m, dict):
            continue
        try:
            color = tuple(min(max(int(c), 0), 255) for c in m.get("color") or MARK)
        except (TypeError, ValueError):
            color = MARK
        if len(color) != 3:
            color = MARK
        label = str(m.get("label") or "")[:24]
        try:
            if "box" in m:
                u0, v0, u1, v1 = m["box"]
                a, b = _xy(win, u0, v0), _xy(win, u1, v1)
                if a is None or b is None:
                    continue
                (x0, x1), (y0, y1) = sorted((a[0], b[0])), sorted((a[1], b[1]))
                draw.rectangle([x0, y0, x1, y1], outline=HALO, width=4)
                draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], outline=color, width=2)
                at = (x0, y0 - 18)
            elif "poly" in m:
                pts = [_xy(win, u, v) for u, v in m["poly"]]
                if len(pts) < 2 or any(p is None for p in pts):
                    continue
                if m.get("closed"):
                    pts.append(pts[0])
                _line(draw, pts, color, width=2)
                at = (pts[0][0] + 6, pts[0][1] - 18)
            else:
                p = _xy(win, m["u"], m["v"])
                if p is None:
                    continue
                x, y = p
                r = _RING
                draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=HALO, width=4)
                draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=2)
                a0, a1 = _ARM
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    _line(draw, [(x + dx * a0, y + dy * a0), (x + dx * a1, y + dy * a1)], color, 2)
                at = (x + a0, y - a1 - 8)
        except (KeyError, TypeError, ValueError):
            continue
        if label:  # kept inside the picture: a box at the top edge would put it above
            tw, th = _text_size(draw, label, px)
            x = min(max(at[0], 1.0), DISPLAY_W - 1 - tw)
            y = min(max(at[1], _TICK + th + 4), DISPLAY_H - 1 - th)
            _text(draw, (x, y), label, color, px)


def _draw_title(draw, title: str) -> None:
    """The caption, bottom left: clear of the v labels' column and above the bottom ticks."""
    px = 13
    x0 = _TICK + 40
    room = DISPLAY_W - x0 - _TICK - 4
    s = " ".join(str(title).split())[:200]
    while s and _text_size(draw, s, px)[0] > room:
        s = s[: max(0, len(s) - 4)].rstrip() + "…"
        if s == "…":
            break
    _, th = _text_size(draw, s, px)
    _text(draw, (x0, DISPLAY_H - 1 - _TICK - 4 - th), s, (255, 255, 255), px)


def render(jpeg: bytes, win: Window, marks=(), title: str = "") -> bytes:
    """The picture of `win` from one frame's JPEG: a DISPLAY_W x DISPLAY_H PNG, resampled once
    (bicubic, PIL's resize box = the window), then the rulers in full-frame pixels, the marks
    (_draw_marks) and the title. A ValueError when the window is not inside the frame; a JPEG
    that does not decode raises what PIL raises."""
    from PIL import Image, ImageDraw

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    W, H = img.size
    u0, v0, u1, v1 = win.box
    if u0 < -1e-6 or v0 < -1e-6 or u1 > W + 1e-6 or v1 > H + 1e-6:
        raise ValueError(
            f"the window u {u0:.1f}-{u1:.1f}, v {v0:.1f}-{v1:.1f} is not inside the {W}x{H} frame"
        )
    box = (max(u0, 0.0), max(v0, 0.0), min(u1, float(W)), min(v1, float(H)))
    pic = img.resize((DISPLAY_W, DISPLAY_H), Image.Resampling.BICUBIC, box=box)
    draw = ImageDraw.Draw(pic)
    _draw_rulers(draw, win)
    _draw_marks(draw, win, marks)
    if title:
        _draw_title(draw, title)
    buf = io.BytesIO()
    pic.save(buf, "PNG", compress_level=1)  # _attach re-encodes it: spend no time on zlib
    return buf.getvalue()


# ---- frames and pins ------------------------------------------------------------------------


def capture_time(meta) -> float | None:
    """A wire frame's capture time: t_cap (t on a wire that has only that), or None when it
    carries no finite one. The one reading of it, for the tools and /raw/oak* alike."""
    if not isinstance(meta, dict):
        return None
    t = meta.get("t_cap", meta.get("t"))
    try:
        t = float(t)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) else None


def capture_age_s(meta, now: float | None = None) -> float | None:
    """How long ago the camera saw this frame (its meta's t_cap, on the Thor's clock), or None
    when the frame carries no capture time. Stale above OAK_STALE_S."""
    t = capture_time(meta)
    if t is None:
        return None
    return (time.time() if now is None else float(now)) - t


@dataclass(frozen=True)
class Pin:
    """One frame the agent looked at. rgb is the tap's (meta, jpeg, t_received) of the oak_rgb
    frame, depth the same of its oak_depth partner (same run and seq) or None, body the body
    wire's sample nearest the capture time (its meta dict) or None, t_pin when it was pinned
    (time.time()): the time limit runs from there."""

    run: str
    seq: int
    rgb: tuple
    depth: tuple | None
    body: dict | None
    t_pin: float
    #: side -> the gripper service's telemetry nearest the capture time (its meta dict), for the
    #: jaws as the frame shows them. A later reading is not this frame's: a close after the
    #: capture would draw the pinned frame's jaws shut
    grippers: dict | None = None

    @property
    def key(self) -> tuple[str, int]:
        return self.run, self.seq

    @property
    def meta(self) -> dict:
        return self.rgb[0]

    @property
    def jpeg(self) -> bytes:
        return self.rgb[1]

    @property
    def t_cap(self) -> float | None:
        return capture_time(self.meta)


def _as_seq(x) -> int | None:
    """A frame number as an int (12, 12.0 and "12" alike), or None."""
    if isinstance(x, bool):
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else None


def _not_looked(seq) -> str:
    return (
        f"frame {seq} is not one you looked at; look, then use the frame number that look reports"
    )


def _expired(seq) -> str:
    return f"frame {seq} expired (pins last {PIN_TTL_S / 60.0:g} min); look again"


def _dropped(seq, n: int) -> str:
    return f"frame {seq} was dropped: only your last {n} looks are kept; look again"


def _restarted(seq) -> str:
    return f"frame {seq} is from before the camera restarted; look again"


def _ambiguous(seq, n: int) -> str:
    many = "two" if n == 2 else str(n)
    return (
        f"frame {seq} names {many} pictures: the camera restarted between them; look again and use "
        "that look's frame number"
    )


class PinStore:
    """The frames the agent looked at, keyed by (run, seq): the last max_pins looks, each for
    ttl_s after it was pinned. Pinning a frame again moves it to the newest place and restarts its
    time. A frame that is gone is refused by why: expired, dropped for newer looks, or from a
    camera run that has ended (a restart reuses seq numbers); only a frame never pinned is 'not
    one you looked at'. The fates of the last GONE_MAX forgotten frames are remembered for that.
    Thread-safe; the tap's frames are held, not copied.

    A frame number alone (no run: the tools take only frame=N) names a frame only while every
    frame held under it is of ONE camera run. Two pins of one seq from two runs (the unit
    restarted between two looks that happened to get the same number) are refused by both, never
    settled for the newer: the agent's pixels may have been read off either picture. This is the
    one rule, for head_look(frame=), point_to_3d and /raw/oak?seq= without run= (lookup)."""

    GONE_MAX = 64

    def __init__(self, max_pins: int = PIN_MAX, ttl_s: float = PIN_TTL_S) -> None:
        self.max_pins = int(max_pins)
        self.ttl_s = float(ttl_s)
        self._pins: OrderedDict[tuple[str, int], Pin] = OrderedDict()
        self._gone: OrderedDict[tuple[str, int], str] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._pins)

    def _forget(self, key, fate: str) -> None:
        self._gone.pop(key, None)
        self._gone[key] = fate
        while len(self._gone) > self.GONE_MAX:
            self._gone.popitem(last=False)

    def _expire(self, now: float) -> None:
        for key in [k for k, p in self._pins.items() if now - p.t_pin > self.ttl_s]:
            del self._pins[key]
            self._forget(key, "expired")

    def put(self, pin: Pin) -> None:
        """Pin one frame; past max_pins the oldest look is dropped."""
        with self._lock:
            self._pins.pop(pin.key, None)
            self._gone.pop(pin.key, None)
            self._pins[pin.key] = pin
            while len(self._pins) > self.max_pins:
                key, old = self._pins.popitem(last=False)
                self._forget(key, "expired" if pin.t_pin - old.t_pin > self.ttl_s else "dropped")

    def pins(self, now: float | None = None) -> list[Pin]:
        """The pins still held, oldest first."""
        with self._lock:
            self._expire(time.time() if now is None else float(now))
            return list(self._pins.values())

    def _runs(self, n: int, held) -> list[str]:
        """(under the lock) The camera runs frame number n names: its live pins' runs, oldest pin
        first, then the runs in `held` not among them."""
        runs: list[str] = []
        for r in [r for (r, s) in self._pins if s == n] + [str(r) for r in held or () if r]:
            if r not in runs:
                runs.append(r)
        return runs

    def _find(
        self, seq, run: str | None, now: float | None, current: str | None = None, held=()
    ) -> tuple[Pin | None, str, int]:
        """(the pin or None, its fate, how many runs the number names): the fate is 'pinned',
        'expired', 'dropped', 'restarted', 'never' or 'ambiguous'."""
        n = _as_seq(seq)
        if n is None:
            return None, "never", 0
        now = time.time() if now is None else float(now)
        with self._lock:
            self._expire(now)
            runs = self._runs(n, held)
            if run is None:
                # the number alone: refused while it names frames of two runs. With (old run, 12)
                # and (new run, 12) both pinned, the new run's frame would give point_to_3d a
                # 650 mm depth where the pixels came off the old one's 450
                if len(runs) > 1:
                    return None, "ambiguous", len(runs)
                run = current
            live = [p for (r, s), p in self._pins.items() if s == n and (run is None or r == run)]
            if live:
                return live[-1], "pinned", len(runs)
            fates = [f for (r, s), f in self._gone.items() if s == n and (run is None or r == run)]
            if fates:
                return None, fates[-1], len(runs)
            if run is not None and any(s == n for (_, s) in [*self._pins, *self._gone]):
                return None, "restarted", len(runs)
            return None, "never", len(runs)

    def lookup(
        self,
        seq,
        run: str | None = None,
        now: float | None = None,
        *,
        current: str | None = None,
        held=(),
    ) -> tuple[Pin | None, str, str]:
        """(the pin or None, its fate, why not in words for the agent, "" for a pin), from one
        look at the store.

        `run` names the frame exactly, (run, seq): only /raw/oak?run= and a look re-pinning the
        frame it just took know it. Without it, `seq` alone names a frame only while every frame
        held under it is of one camera run: the live pins, and `held`, the runs of the frames the
        caller holds itself under that seq (/raw/oak's ring). Two runs: 'ambiguous', whichever is
        newer. One: the pin, unless `current` (the camera's current run, the newest oak_rgb
        frame's) is another run, when the pin is from before a restart ('restarted'). A frame
        that is gone is refused by its fate: 'expired', 'dropped' (for newer looks), 'restarted'
        or 'never' (no look pinned it)."""
        pin, fate, n_runs = self._find(seq, run, now, current, held)
        n = _as_seq(seq)
        shown = n if n is not None else str(seq)[:24]
        if fate == "pinned":
            return pin, fate, ""
        if fate == "ambiguous":
            return None, fate, _ambiguous(shown, n_runs)
        if fate == "expired":
            return None, fate, _expired(shown)
        if fate == "dropped":
            return None, fate, _dropped(shown, self.max_pins)
        if fate == "restarted":
            return None, fate, _restarted(shown)
        return None, fate, _not_looked(shown)

    def runs_of(self, seq, held=(), now: float | None = None) -> list[str]:
        """The camera runs frame number `seq` names (lookup's count): its live pins' runs, oldest
        pin first, then those in `held`. More than one is 'ambiguous'."""
        n = _as_seq(seq)
        if n is None:
            return []
        with self._lock:
            self._expire(time.time() if now is None else float(now))
            return self._runs(n, held)

    def fate(
        self,
        seq,
        run: str | None = None,
        now: float | None = None,
        *,
        current: str | None = None,
        held=(),
    ) -> str:
        """lookup's fate alone, for a caller with its own words: 'pinned', 'ambiguous', 'expired',
        'dropped', 'restarted' or 'never'."""
        return self.lookup(seq, run, now, current=current, held=held)[1]

    def get(
        self,
        seq,
        run: str | None = None,
        now: float | None = None,
        *,
        current: str | None = None,
        held=(),
    ) -> tuple[Pin | None, str]:
        """(the pin, "") for frame `seq`, or (None, why not) in words for the agent: lookup
        without the fate."""
        pin, _fate, why = self.lookup(seq, run, now, current=current, held=held)
        return pin, why


# ---- has the body moved since a frame? ------------------------------------------------------


def _waist(sample) -> np.ndarray | None:
    q = sample.get("q")
    if not isinstance(q, list | tuple) or len(q) != 29:
        return None
    try:
        w = np.array(q[WAIST_Q], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return w if np.isfinite(w).all() else None


def _odom(sample) -> np.ndarray | None:
    p = sample.get("odom_position")
    try:
        p = np.array(p, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return p if p.size == 3 and np.isfinite(p).all() else None


def _turn_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """The angle of the rotation between two orientations, in degrees (atan2 of its sine and
    cosine: exact near zero, where an arccos of the trace loses digits)."""
    Rr = Ra.T @ Rb
    sin = 0.5 * math.hypot(Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1])
    cos = 0.5 * (float(np.trace(Rr)) - 1.0)
    return math.degrees(math.atan2(sin, cos))


def body_moved(then, now) -> str | None:
    """None when the torso stands where it stood when a frame was captured, else why not, in
    words for the agent. `then` is the frame's body sample (a Pin's body), `now` the newest one
    (the caller checks it is fresh); both are the body wire's meta dicts.

    Three checks, all reported when more than one fails: the pelvis IMU's rotation (quat_wxyz)
    beyond MOVED_TILT_DEG, the waist joints q[12:15] beyond MOVED_WAIST_RAD, and the odometry
    position beyond MOVED_ODOM_M. The IMU and the waist are required; the odometry counts only
    when both samples carry it, because the wire carries no age for it (drive_server.py
    body_frame copies the last odometry whatever its age); odometry_not_compared says when it did
    not. A sample without a usable
    quaternion (the wire's zeros before the IMU's first packet) or joints is refused by name,
    never passed: what cannot be compared cannot be said to be still."""
    if not isinstance(then, dict):
        return (
            "there is no body sample from when this frame was captured, so where the camera was "
            "is unknown; look again (if this repeats, the body wire is down: ask the person)"
        )
    if not isinstance(now, dict):
        return (
            "there is no fresh body sample now, so whether the body moved since the frame is "
            "unknown; look again (if this repeats, the body wire is down: ask the person)"
        )
    try:
        Ra = og.quat_wxyz_to_R(then.get("quat_wxyz"))
        Rb = og.quat_wxyz_to_R(now.get("quat_wxyz"))
    except (TypeError, ValueError):  # a dict or None raises TypeError, zeros ValueError
        return (
            "the body sample carries no IMU orientation yet, so whether the body turned since the "
            "frame is unknown; wait a moment and look again"
        )
    wa, wb = _waist(then), _waist(now)
    if wa is None or wb is None:
        return (
            "the body sample carries no joint positions, so whether the waist moved since the "
            "frame is unknown; look again"
        )
    # two decimals: at one, a 1.04 degree turn prints as "1.0° (limit 1°)"
    moved = []
    turn = _turn_deg(Ra, Rb)
    if not turn <= MOVED_TILT_DEG:
        moved.append(f"the pelvis turned {turn:.2f}° (limit {MOVED_TILT_DEG:g}°)")
    dw = float(np.abs(wb - wa).max())
    if not dw <= MOVED_WAIST_RAD:
        moved.append(f"the waist moved {dw:.3f} rad (limit {MOVED_WAIST_RAD:g} rad)")
    pa, pb = _odom(then), _odom(now)
    if pa is not None and pb is not None:
        d = float(np.linalg.norm(pb - pa))
        if not d <= MOVED_ODOM_M:
            moved.append(f"the odometry moved {d * 100:.2f} cm (limit {MOVED_ODOM_M * 100:g} cm)")
    if not moved:
        return None
    return (
        "the body moved since the frame was captured: "
        + "; ".join(moved)
        + ". The frame's pixels no longer match where things are from the torso; look again and "
        "point in the new frame"
    )


def odometry_not_compared(then, now) -> str:
    """An empty string when body_moved compared the odometry of the two samples, else the line
    that says it did not. Then a straight walk that left the pelvis's heading and the waist as
    they were goes unseen (drive_server.py body_frame leaves odom_position out until the odometry
    has a pose), so the answer says so rather than let a silent skip read as "still"."""
    if not (isinstance(then, dict) and isinstance(now, dict)):
        return ""
    ta, tb = _odom(then) is None, _odom(now) is None
    if not (ta or tb):
        return ""
    which = (
        "neither body sample carries"
        if ta and tb
        else ("the frame's body sample carries" if ta else "the newest body sample carries")
    )
    return (
        f"odometry: not compared ({which} no odometry position), so a walk since the frame that "
        "kept your heading and waist as they were would not show here; if you walked since the "
        "look, look again and point in the new frame"
    )


# ---- the calibration for a frame ------------------------------------------------------------


def load_calib_for(meta, path) -> tuple[hoc.HeadCalib | None, str]:
    """(the installed calibration, "") when it loads and was solved in the image this oak_rgb
    frame is (head_oak_calib.calib_matches, frame_geometry included), else (None, the reason,
    which starts "not calibrated"). Without one, pointing and overlays refuse and the picture
    still works."""
    calib, why = hoc.load_head_calib(path)
    if calib is None:
        return None, why
    if not isinstance(meta, dict):
        return None, "not calibrated for this frame: it carries no camera description"
    why = hoc.calib_matches(calib, meta)
    return (None, why) if why else (calib, "")


# ---- the gripper, drawn through the calibration ----------------------------------------------

#: what head_look(gripper=) draws: the gripper as the frame shows it ("now"), where the arm proposal
#: waiting on the person's card ends ("proposal"), or at a pose the agent passes ("pose")
GRIPPER_MODES = ("now", "proposal", "pose")
GRIPPER_SIDES = ("right", "left")
#: how far the drawn axis runs past the finger ends: the line the gripper advances along
APPROACH_M = 0.08
#: points along the drawn axis. A straight edge bows in this lens (the idle grip is 41° off its
#: axis), so every line is drawn through several projected points, never two
AXIS_POINTS = 6
#: below this the torso turn between the frame and the drawn pose is not worth a word
WAIST_NOTE_DEG = 0.1
#: the colours: the jaws as wide as the gripper reports (or fully open), fully closed, the axis
GRIP_OPEN = (255, 80, 200)
GRIP_CLOSED = (170, 120, 255)
GRIP_AXIS = (255, 170, 235)


def _joints17(q, what: str) -> np.ndarray:
    """q as 17 finite joint angles, else a ValueError naming `what`."""
    ok = isinstance(q, list | tuple | np.ndarray) and np.ndim(q) == 1 and len(q) == 17
    if not ok or not all(_real(x) and math.isfinite(float(x)) for x in q):
        raise ValueError(f"{what} must be 17 joint angles in radians, in SONIC order")
    return np.array([float(x) for x in q])


def _jaw_along(ub) -> np.ndarray:
    """Where the jaws' inner faces are drawn, metres along the fingers from the wrist: over the
    spec's jaws box (0.138-0.205 m), through the grip point, so the middle point of a pad is level
    with the grip."""
    box = next(b for b in ub._GRIPPER["boxes"] if b["name"] == "jaws")
    a0 = float(box["center"][0]) - float(box["half"][0])
    a1 = float(box["center"][0]) + float(box["half"][0])
    g = ub.GRIP_M
    if not a0 < g < a1:
        return np.linspace(a0, a1, 5)
    return np.array([a0, (a0 + g) / 2.0, g, (g + a1) / 2.0, a1])


def gripper_marks(q_pose17, q_cam17, side, calib, width_m=None, model_xml=None) -> dict:
    """The `side` gripper at the 17-joint pose q_pose17, in the head camera's frame as it stood at
    q_cam17, in full-frame pixels through `calib` (a HeadCalib), its lens included: with the stock
    slot's pose and the OAK's factory lens, pinhole alone would put the idle grip at (914.7, 802.0),
    below the frame, where the lens shows it at (865.1, 727.5).

    The gripper comes from upper_body's MuJoCo model (_hand_frames, full precision) in the
    levelled body frame at q_pose17, and is expressed in torso_link as it stands at q_cam17:
    p = R^T (p_body - pos). The camera rides torso_link, so a pose that turns the waist is drawn
    where it would be against the scene as the frame shows it; waist_moved_deg says how far that
    pose turns the torso. For the frame's own pose (q_pose17 == q_cam17) this is
    hand_frames(frame="torso").

    Returns {"side", "wrist", "grip", "tip": [u, v] or None, "pad_open": [pad_a, pad_b],
    "pad_closed": [pad_a, pad_b] or None, "approach": polyline, "width_mm": float or None,
    "open_mm": the width pad_open is drawn at, "waist_moved_deg", "torso": {wrist, grip, tip} in
    torso_link at q_cam17 (metres), "hidden": the parts not in view}. A pad is a jaw's inner face,
    width/2 along the jaw axis from the fingers' line, over the jaws (_jaw_along): pad_a runs from
    the finger ends back, pad_b out to them, so pad_a + pad_b is one bracket. With width_m (the
    gripper's own reading) pad_open is drawn at it and pad_closed is None; without it (not homed,
    no telemetry) pad_open is fully open (the spec's open_gap_m) and pad_closed shut. "approach"
    runs along the fingers from the wrist to APPROACH_M past their ends. A point, or a line with a
    point, that is behind the camera or past the lens model's fold (HeadCalib.project_torso) is
    None, and named in "hidden"; whether a pixel is inside the frame is the caller's.

    A ValueError for a pose that is not 17 finite numbers, an unknown side or a width that is not a
    number >= 0; the model's own errors (no mujoco, no model file) are raised as they come."""
    from asena.device import upper_body as ub

    if side not in GRIPPER_SIDES:
        raise ValueError(f"side must be 'right' or 'left', not {str(side)[:24]!r}")
    qp = _joints17(q_pose17, "the drawn pose")
    qc = _joints17(q_cam17, "the frame's pose")
    if width_m is not None:
        w = float(width_m) if _real(width_m) else math.nan
        if not (math.isfinite(w) and w >= 0.0):
            raise ValueError(f"a jaw width is a number of metres >= 0, not {width_m!r}")
    mc = ub._scratch(ub._load(ub.DEFAULT_MODEL if model_xml is None else model_xml))
    h = ub._hand_frames(mc, qp, frame="body", raw=True).get(side)
    if h is None:
        raise ValueError(f"the robot model has no {side} wrist")
    _, R_pose = ub._express(mc, "torso")  # _hand_frames left mc standing at q_pose
    ub._set_upper(mc, qc)
    o_cam, R_cam = ub._express(mc, "torso")
    pos = o_cam - np.array([0.0, 0.0, mc["z0"]])  # torso_link's origin in the body frame
    wrist = R_cam.T @ (h["pos"] - pos)
    f, j = R_cam.T @ h["fingers"], R_cam.T @ h["jaw"]

    along = _jaw_along(ub)
    open_m = float(ub._GRIPPER["open_gap_m"]) if width_m is None else float(width_m)

    def pads(width: float) -> list[np.ndarray]:
        a = wrist + along[::-1, None] * f + (width / 2.0) * j
        b = wrist + along[:, None] * f - (width / 2.0) * j
        return [a, b]

    parts: list[tuple[str, np.ndarray]] = [
        ("wrist", wrist[None, :]),
        ("grip", (wrist + ub.GRIP_M * f)[None, :]),
        ("tip", (wrist + ub.TIP_M * f)[None, :]),
        ("approach", wrist + np.linspace(0.0, ub.TIP_M + APPROACH_M, AXIS_POINTS)[:, None] * f),
    ]
    parts += [(f"pad_open{k}", p) for k, p in enumerate(pads(open_m))]
    if width_m is None:
        parts += [(f"pad_closed{k}", p) for k, p in enumerate(pads(0.0))]
    uv, ok = calib.project_torso(np.vstack([p for _, p in parts]))
    got: dict[str, list | None] = {}
    i = 0
    for name, p in parts:
        n = len(p)
        seg_uv, seg_ok = uv[i : i + n], ok[i : i + n]
        i += n
        pts = [[round(float(u), 2), round(float(v), 2)] for u, v in seg_uv]
        got[name] = pts if bool(seg_ok.all()) else None
    hidden = [n for n in ("wrist", "grip", "tip", "approach") if got[n] is None]
    for kind in ("pad_open", "pad_closed"):
        if f"{kind}0" in got and (got[f"{kind}0"] is None or got[f"{kind}1"] is None):
            hidden.append(kind)
    return {
        "side": side,
        "wrist": got["wrist"] and got["wrist"][0],
        "grip": got["grip"] and got["grip"][0],
        "tip": got["tip"] and got["tip"][0],
        "pad_open": [got["pad_open0"], got["pad_open1"]],
        "pad_closed": [got["pad_closed0"], got["pad_closed1"]] if width_m is None else None,
        "approach": got["approach"],
        "width_mm": None if width_m is None else round(float(width_m) * 1000.0, 1),
        "open_mm": round(open_m * 1000.0, 1),
        "waist_moved_deg": round(_turn_deg(R_cam, R_pose), 2),
        "torso": {
            "wrist": [round(float(x), 4) for x in wrist],
            "grip": [round(float(x), 4) for x in wrist + ub.GRIP_M * f],
            "tip": [round(float(x), 4) for x in wrist + ub.TIP_M * f],
        },
        "hidden": hidden,
    }


def gripper_draw(gm: dict) -> list[dict]:
    """render's marks for a gripper_marks answer, in drawing order (later on top): the axis, the
    closed jaws, the open (or reported) jaws, then the wrist and the grip, ringed and named. A part
    that is not in view is left out. The jaws carry no label: at the whole frame the idle gripper
    is about 30x45 picture pixels, and "open", "closed", "grip" and "wrist" would stack over one
    another there; gripper_words names the colours."""
    out: list[dict] = []
    if gm.get("approach"):
        out.append({"poly": gm["approach"], "color": GRIP_AXIS})
    for poly in gm.get("pad_closed") or ():
        if poly:
            out.append({"poly": poly, "color": GRIP_CLOSED})
    for poly in gm.get("pad_open") or ():
        if poly:
            out.append({"poly": poly, "color": GRIP_OPEN})
    for name in ("wrist", "grip"):
        p = gm.get(name)
        if p:
            out.append({"u": p[0], "v": p[1], "label": name, "color": GRIP_OPEN})
    return out


def gripper_words(gm: dict, what: str, win: Window, w: int, h: int, width_note: str = "") -> str:
    """The line head_look says about a gripper_marks answer drawn in `win` of a w x h frame: each
    point's pixel (and whether the window, the frame or the camera shows it), the jaws and why
    their width is unknown (`width_note`), and how far the drawn pose turns the torso."""

    def at(name: str) -> str:
        p = gm.get(name)
        if p is None:
            return f"{name}: not in this camera's view"
        u, v = p
        if not (-0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5):
            return f"{name} ({u:.1f}, {v:.1f}), outside the frame"
        shown = "" if win.contains(u, v) else ", outside this window"
        return f"{name} ({u:.1f}, {v:.1f}){shown}"

    x, y, z = gm["torso"]["grip"]
    if gm.get("pad_closed") is not None:
        jaws = (
            f"jaws: width unknown ({width_note or 'no reading'}), so fully open "
            f"({gm['open_mm']:.0f} mm, magenta) and closed (violet) are both drawn"
        )
    else:
        jaws = f"jaws: {gm['width_mm']:.0f} mm apart as the gripper reports it (magenta)"
    line = (
        f"gripper ({gm['side']}, {what}): {at('grip')}, {at('tip')}, {at('wrist')} · the grip in "
        f"your torso frame [{x:.3f}, {y:.3f}, {z:.3f}] m · {jaws}"
    )
    unseen = {
        "approach": "the fingers' line",
        "pad_open": "the jaws",
        "pad_closed": "the closed jaws",
    }
    gone = [words for n, words in unseen.items() if n in (gm.get("hidden") or ())]
    if gone:
        line += " · not drawn, out of this camera's view: " + ", ".join(gone)
    turn = float(gm.get("waist_moved_deg") or 0.0)
    if turn >= WAIST_NOTE_DEG:
        line += (
            f" · that pose turns your torso {turn:.1f}° from this frame's, and the camera rides "
            "the torso: the gripper is drawn against the scene as this frame shows it"
        )
    return line
