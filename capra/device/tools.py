"""The device toolbox: one implementation, two surfaces.

Every tool here is called identically by the MCP server (the coding agent)
and the HTTP endpoints (capra.device.client.Robot, the agent's skills).
Rules that hold for both:

  * backend refusal prose passes through VERBATIM — the honest feedback
    the agent learns from; this layer never paraphrases a refusal into a
    friendlier lie;
  * every call emits an /operator/events record (the record lives in the
    bag, not in a file the callers could rewrite);
  * proposals carry no authority: goto/leg/nudge return the facade's
    "proposed" reply and execution waits on a person's GO.
    The device layer never sends a GO verb and holds no gate token;
  * recurring state RIDES THE RETURNS (SoC, halts, the jaws): telling the
    agent once does not work, carrying the state on every reply does.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import errno
import json as _json
import math
import os
import subprocess
import sys
import time

#: images staged by the tool call IN FLIGHT — per-call by construction,
#: so concurrent calls cannot steal each other's pictures and a failed
#: call cannot leak its own onto the next reply
_CALL_IMAGES: contextvars.ContextVar = contextvars.ContextVar("capra_call_images", default=None)


def _outcome_text(outcome) -> str:
    """The twin drive's last_result as one word or its dict's 'result'."""
    if isinstance(outcome, dict):
        return str(outcome.get("result", outcome))
    return str(outcome or "no result")


#: the twin lane: the agent's experiment room — served only where a twin is configured
TWIN_TOOLS = frozenset(
    {
        "twin_scene",
        "twin_scene_get",
        "twin_move",
        "twin_remove",
        "twin_reset",
        "twin_body",
        "twin_upper_body",
        "twin_nudge",
        "twin_view",
    }
)
#: the head camera: served only where an OAK wire is configured. They stay listed while the
#: camera unit is off and refuse then (the MCP tool list is fixed at process start, and the unit
#: runs on demand)
HEAD_TOOLS = frozenset({"head_look", "point_to_3d"})
#: the gripper: the jaws' own card, served only where a gripper wire is configured — listed while
#: its service is down (it refuses then), the head tools' rule. Both grippers are served
GRIP_TOOLS = frozenset({"gripper"})
#: the grasp lane: a look, the planner, the chain on the cards — served where a head camera AND
#: a gripper wire are configured (the planner needs the one, the chain the other); the jailed
#: agent cannot run the planner itself (capra/device/grasp_lane.py)
GRASP_TOOLS = frozenset({"grasp_look", "grasp_plan", "grasp_post"})
LANE_TOOLS = (
    frozenset({"upper_body", "observe", "walk"})
    | HEAD_TOOLS
    | GRIP_TOOLS
    | TWIN_TOOLS
    | GRASP_TOOLS
)  # coding-agent's own verbs + the twin lane


def _enter_dir(fd: int, name: str) -> int:
    """The fd of the directory `name` inside the directory open as `fd`: made when missing, then
    opened with O_NOFOLLOW, so a link there (or a file) is refused with an OSError, never
    followed. `name` is one name: '', '.', '..' and anything with a slash are refused too."""
    if name in ("", ".", "..") or "/" in name or "\0" in name:
        raise OSError(errno.EINVAL, f"{name!r} is not one directory name")
    try:
        os.mkdir(name, 0o775, dir_fd=fd)
    except FileExistsError:
        pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)


class _ScratchSink:
    """Files written into the agent's scratch WITHOUT following symlinks. The agent owns the
    directory and this process runs as the operator, so a planted link where a file (or the views
    directory) should be would make the device server clobber any operator-writable file —
    the gate token, authorized_keys. Every name is opened
    relative to a pinned directory fd with O_NOFOLLOW; a link is refused (ELOOP), never followed.
    `path` is the directory's name, for the text a tool returns (None for one opened by fd).

    A sink is only ever reached by fd (walk, sub), never opened by its path: O_NOFOLLOW guards a
    path's last name only, so an ancestor the agent swapped for a link between a check and the
    open would take the writes out of the scratch."""

    def __init__(self, path, fd: int) -> None:
        self.path = path
        self.fd = fd

    @classmethod
    def walk(cls, base, names, path=None) -> _ScratchSink:
        """The directory reached from the directory `base` (opened by its path, which the caller
        trusts: none of it is the agent's) through `names`, one name at a time, each made when
        missing and entered by fd with O_NOFOLLOW (_enter_dir). A link anywhere on the way, put
        there before or during the walk, raises OSError; nothing is followed. `path` is the name
        the tool's text gives it."""
        fd = os.open(str(base), os.O_RDONLY | os.O_DIRECTORY)
        try:
            for name in names:
                nxt = _enter_dir(fd, name)
                os.close(fd)
                fd = nxt
        except BaseException:
            os.close(fd)
            raise
        return cls(path, fd)

    def sub(self, name: str) -> _ScratchSink:
        return _ScratchSink(
            None if self.path is None else self.path / name, _enter_dir(self.fd, name)
        )

    def unlink(self, name: str) -> None:
        """Remove the file `name` here, if there is one (a link is removed, never followed)."""
        try:
            os.unlink(name, dir_fd=self.fd)
        except FileNotFoundError:
            pass

    def open(self, name: str):
        fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o664, dir_fd=self.fd
        )
        return os.fdopen(fd, "wb")

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


# ---- head_look's helpers ------------------------------------------------------------------------

#: how long a look waits for a frame the camera captured after the call started: a look taken
#: right after a motion must not show the scene from before the motion ended (the unit sends 10 Hz)
HEAD_WAIT_S = 0.6
#: pixel points and torso points a look marks, at most, of each
HEAD_MARKS_MAX = 16
#: a torso point's mark, in another colour than the caller's pixel points
TORSO_MARK = (80, 220, 255)
#: the pinned JPEG rides the artifact event inline up to this size, as the harness's own artifacts
#: do (scripts/coding_agent/harness.py ARTIFACT_INLINE_MAX); above it, its hash and size only
HEAD_ARTIFACT_INLINE_MAX = 512 * 1024
#: the gripper overlay's jaw width is the gripper service's own reading (its telemetry, 50 Hz,
#: stamped t_wall on this computer's clock), taken only when it is at most this far from the moment
#: drawn: the frame's capture for gripper="now"; the call for a proposal or a pose, whose jaws stay
#: as wide as they are (jaw motions are cards). Further off, or null (not homed), the
#: width is unknown and both the open and the closed jaws are drawn
HEAD_JAW_TOL_S = 2.0


def _head_gripper_args(gripper, q17, side) -> tuple[str, list[float] | None]:
    """head_look's gripper arguments checked before any wait: (the mode, "" for none; the pose's 17
    joints for gripper="pose", else None). A ValueError says what to give."""
    from capra.device.head_view import GRIPPER_MODES, GRIPPER_SIDES

    def real(x) -> bool:  # a number, never a bool or a text that reads as one
        return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)

    mode = "" if gripper is None else gripper
    if mode not in ("", *GRIPPER_MODES):
        raise ValueError(
            "gripper must be 'now' (your gripper as this frame shows it), 'proposal' (where the "
            "arm proposal waiting on the person's card ends) or 'pose' (at the 17 joints you pass "
            "as q17)"
        )
    if side not in GRIPPER_SIDES:
        raise ValueError("side must be 'right' or 'left'")
    if mode != "pose":
        if q17 is not None:
            raise ValueError("q17 is read only with gripper='pose': leave it out, or draw a pose")
        return mode, None
    ok = isinstance(q17, list | tuple) and len(q17) == 17
    if not ok or not all(real(x) for x in q17):
        raise ValueError(
            "q17 must be 17 joint angles in radians, in SONIC order (waist yaw, roll, pitch, then "
            "each arm joint left then right), as upper_body takes them"
        )
    q = [float(x) for x in q17]
    if any(abs(x) > math.pi for x in q):
        raise ValueError("q17's joint angles are radians within ±π; one is beyond it")
    return mode, q


def _head_jaw_width(
    tap, side: str, t_ref: float, ref: str, pinned: dict | None = None
) -> tuple[float | None, str]:
    """(the `side` jaw width in metres, "") from the gripper service's telemetry on the tap
    ("gripper:<side>"), or (None, why it is unknown, in words for the agent). `t_ref` is the moment
    drawn, `ref` its name in the words ("this frame's capture", "now"). A pinned frame's jaws come
    from `pinned`, the readings the pin took at its capture (Pin.grippers): the tap's newest
    reading is not that frame's, and a close after the capture would draw the frame's jaws
    shut."""
    if pinned is not None:
        snap = pinned.get(side)
        if not isinstance(snap, dict):
            return None, (
                f"no reading from the {side} gripper within {HEAD_JAW_TOL_S:g} s of {ref} (its "
                "service was not running, or not yet)"
            )
    else:
        try:
            got = tap.latest(f"gripper:{side}")
        except Exception:  # noqa: BLE001
            got = None
        if not got or not isinstance(got[0], dict):
            return None, f"no reading from the {side} gripper: its service is not running"
        snap = got[0]
    t = snap.get("t_wall")
    t = float(t) if isinstance(t, int | float) and not isinstance(t, bool) else math.nan
    if not math.isfinite(t):
        return None, f"the {side} gripper's reading carries no time"
    if abs(t - t_ref) > HEAD_JAW_TOL_S:
        return None, f"the {side} gripper's newest reading is {abs(t - t_ref):.1f} s from {ref}"
    w = snap.get("width_mm")
    if w is None:
        return None, f"the {side} gripper is not homed, so it reports no width"
    w = float(w) if isinstance(w, int | float) and not isinstance(w, bool) else math.nan
    if not (math.isfinite(w) and w >= 0.0):
        return None, f"the {side} gripper's reading carries no usable width"
    return w / 1000.0, ""


def _head_grip_readings(tap, t_cap) -> dict:
    """side -> the gripper service's reading nearest a frame's capture time (within HEAD_JAW_TOL_S,
    by its own t_wall), for the pin: the jaws as that frame shows them."""
    out: dict = {}
    if tap is None or t_cap is None:
        return out
    for side in hv_sides():
        try:
            got = tap.nearest(f"gripper:{side}", t_cap, key="t_wall", tol_s=HEAD_JAW_TOL_S)
        except Exception:  # noqa: BLE001
            got = None
        if got is not None and isinstance(got[0], dict):
            out[side] = got[0]
    return out


def _grip_num(x) -> float | None:
    """`x` as a float when it is a finite number — never a bool, never a text that reads as one
    (the rule head_look's gripper arguments apply) — else None."""
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        return None
    return float(x)


def _grip_telemetry(tap, side: str, now: float) -> tuple[dict | None, float | None]:
    """(the `side` gripper service's newest reading on the tap, how far its own stamp t_wall sits
    from `now`): (None, None) without a reading, (reading, None) when it carries no usable stamp.
    Fresh is within HEAD_JAW_TOL_S — _head_jaw_width's rule; the service and this process share
    the robot's clock. gripper() checks it before it proposes (a card the person approves that a
    silent service never answers teaches nothing) and reads it after its card resolves: the jaws'
    verdict IS the telemetry, so the service's own words ride beside the facade's
    outcome."""
    if tap is None:
        return None, None
    try:
        got = tap.latest(f"gripper:{side}")
    except Exception:  # noqa: BLE001
        got = None
    if not got or not isinstance(got[0], dict):
        return None, None
    t = _grip_num(got[0].get("t_wall"))
    return got[0], (None if t is None else abs(now - t))


def _grip_words(snap: dict) -> str:
    """The service's reading as one line — 'right HOLDING 36 mm at 0.50 Nm (holding 36 mm at
    0.50 Nm (expected ~36 mm))': the side, the state VERBATIM (a slip is an EMPTY whose reason
    begins 'LOST:'), the width ('no width' before homing), the squeeze while HOLDING, and the
    service's reason. Nothing here judges."""
    side = str(snap.get("side") or "right")
    state = str(snap.get("state") or "UNKNOWN")
    w = _grip_num(snap.get("width_mm"))
    line = f"{side} {state} " + (f"{w:.0f} mm" if w is not None and w >= 0.0 else "no width")
    nm = _grip_num(snap.get("hold_nm"))
    if state == "HOLDING" and nm is not None:
        line += f" at {nm:.2f} Nm"
    reason = str(snap.get("reason") or "")
    return line + (f" ({reason})" if reason else "")


def _grip_state_line(grippers) -> str:
    """The jaws on state()'s line — ' · grip R=HOLDING 36 mm 0.50 Nm · L=off' — from the facade's
    get_state, which passes the drive's snapshot of each gripper it serves through as it came:
    per side the state VERBATIM, the width ('not homed' before homing), the squeeze while
    HOLDING, FROZEN while a stop holds the jaws, the service's own words on a FAULT, and the
    telemetry's age when the drive calls it stale; a side the drive does not serve reads off
    (both sides can be served). '' when the drive serves no gripper at all: a drive without
    grippers reports {}, and state()'s line then carries no jaws."""
    if not isinstance(grippers, dict):
        return ""
    blocks = {s: g for s, g in grippers.items() if isinstance(g, dict) and g}
    if not blocks:
        return ""
    parts = []
    for side, letter in (("right", "R"), ("left", "L")):
        g = blocks.get(side)
        if g is None:
            parts.append(f"{letter}=off")
            continue
        state = str(g.get("state") or "UNKNOWN")
        words = f"{letter}={state}"
        w = _grip_num(g.get("width_mm"))
        if w is not None:
            words += f" {w:.0f} mm"
        elif state != "UNKNOWN":
            words += " not homed"
        nm = _grip_num(g.get("hold_nm"))
        if state == "HOLDING" and nm is not None:
            words += f" {nm:.2f} Nm"
        if g.get("frozen") is True and state != "FROZEN":
            words += " FROZEN"
        fault = g.get("fault") or (g.get("reason") if state == "FAULT" else None)
        if state == "FAULT":
            words += f" — {fault or 'latched until a person resets it'}"
        elif fault:
            words += f" FAULT: {fault}"
        if g.get("stale"):
            age = _grip_num(g.get("age_s"))
            words += f" (telemetry stale {age:.1f} s)" if age is not None else " (no telemetry)"
        parts.append(words)
    return " · grip " + " · ".join(parts)


def _grip_news(side: str, prev: tuple | None, g: dict) -> tuple[tuple, str | None]:
    """One gripper's snapshot against the (state, frozen) pair the agent last saw of it: (the pair
    to remember, the line to push or None). Pushed ONCE each, on the transition — to EMPTY with a
    'LOST:' reason (the object slipped: the service writes that reason from a hold alone, so it
    certifies the slip even when the pair last seen was a lagging GRASPING), to FAULT, and a
    freeze (frozen while HOLDING, or the state FROZEN: a HALT/STOP holds the jaws where they are).
    The first observation (prev None) seeds silently, so a device restart re-announces nothing.
    Best effort off the snapshot's end state: a slip that began and was released between two
    decorated replies shows only as what the jaws read now (the tap keeps no event frames)."""
    state = str(g.get("state") or "UNKNOWN")
    frozen = g.get("frozen") is True
    cur = (state, frozen)
    if prev is None or prev == cur:
        return cur, None
    reason = str(g.get("reason") or "")
    if state == "FAULT" and prev[0] != "FAULT":
        fault = g.get("fault") or reason or "latched until a person resets it"
        return cur, f"GRIPPER {side} FAULT: {fault} — a person resets it"
    if state == "EMPTY" and prev[0] != "EMPTY" and reason.startswith("LOST:"):
        return cur, f"GRIPPER {side}: the object slipped — {reason}"
    froze = (state == "FROZEN" and prev[0] != "FROZEN") or (
        state == "HOLDING" and frozen and not prev[1]
    )
    if froze:
        w = _grip_num(g.get("width_mm"))
        width = f"{w:.0f} mm" if w is not None else "no width"
        return cur, (
            f"GRIPPER {side} froze at {width} (a HALT/STOP): "
            f"{reason or 'the jaws hold where they are until a person acts'}"
        )
    return cur, None


def hv_sides() -> tuple[str, ...]:
    from capra.device.head_view import GRIPPER_SIDES

    return GRIPPER_SIDES


def _coords(v, n: int, what: str) -> list[tuple[float, ...]]:
    """`v` as at most HEAD_MARKS_MAX finite n-vectors ([] for None), else a ValueError that says
    `what` the argument must be."""
    if v is None:
        return []
    out: list | None = []
    try:
        for p in list(v):
            c = tuple(float(x) for x in p) if isinstance(p, list | tuple) else ()
            if len(c) != n or not all(math.isfinite(x) for x in c):
                raise ValueError
            out.append(c)
    except (TypeError, ValueError):
        out = None
    if out is None or len(out) > HEAD_MARKS_MAX:
        raise ValueError(f"{what}, at most {HEAD_MARKS_MAX} of them")
    return out


def _head_depth_arrays(meta: dict, payload: bytes) -> dict | None:
    """An oak_depth frame as plain arrays under the keys /raw/oak_depth serves (a look's
    depth.npz), or None when the payload is not h x w little-endian u16. A lens that is not known
    (geometry neither raw nor pinhole, K or dist missing or not finite) is written 'unknown' with
    NaN K and dist, never guessed. server._raw_oak serves these very arrays, so the
    rule is written once."""
    import numpy as np

    from capra.device.head_view import capture_time

    w, h = meta.get("w"), meta.get("h")
    if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
        return None
    if len(payload) != 2 * w * h:
        return None

    def finite(v, shape=None):
        try:
            a = np.asarray(v, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        good = a.shape == shape if shape is not None else (a.ndim == 1 and a.size > 0)
        return a if good and np.isfinite(a).all() else None

    def num(x) -> float:
        try:
            return float(x)
        except (TypeError, ValueError):
            return math.nan

    K, dist, geometry = (
        finite(meta.get("K"), (3, 3)),
        finite(meta.get("dist")),
        meta.get("geometry"),
    )
    if geometry not in ("raw", "pinhole") or K is None or dist is None:
        geometry, K, dist = "unknown", np.full((3, 3), np.nan), np.full(14, np.nan)
    seq, t_cap = meta.get("seq"), capture_time(meta)
    return {
        "depth_mm": np.frombuffer(payload, "<u2").reshape(h, w),
        "seq": np.int64(seq if isinstance(seq, int) and not isinstance(seq, bool) else -1),
        "run": str(meta.get("run") or ""),
        "t_cap": np.float64(np.nan if t_cap is None else t_cap),
        "K": K,
        "dist": dist,
        "geometry": geometry,
        "baseline_m": np.float64(num(meta.get("baseline_m"))),
        "fx_mono": np.float64(num(meta.get("fx_mono"))),
        "aligned_to": str(meta.get("aligned_to") or ""),
    }


#: the files a look's save writes into its frame's folder, and the only ones the folder holds
HEAD_SAVE_FILES = ("raw.jpg", "meta.json", "calib.json", "depth.npz")


def _head_save_dir(pin) -> str:
    """The folder a look's files go in, inside save_dir: frame_<seq>_<the run's first 8 letters>,
    so a frame's files never share a folder with another frame's, a restarted camera's frame of
    the same number included. The run is the wire's text: only its letters, digits, '-' and '_'
    are kept."""
    run = "".join(c for c in str(pin.run) if c.isascii() and (c.isalnum() or c in "-_"))[:8]
    return f"frame_{int(pin.seq)}_{run or 'norun'}"


def _head_save(sink: _ScratchSink, pin, calib, why: str) -> tuple[object, list[str]]:
    """A look's files, written through `sink` (never through a link planted there) into a folder
    of the frame's own (_head_save_dir, made and entered by fd): raw.jpg (the wire's JPEG byte for
    byte), meta.json (the frame's description, its depth frame's and the body sample), calib.json
    (only a calibration that applies to this frame) and depth.npz. A file of HEAD_SAVE_FILES this
    save does not write is removed from the folder (a link is removed, never followed), so the
    folder never holds an earlier save's calib.json or depth.npz beside this one's meta.json.
    Returns (the folder, for the text; the names written and, for each file not written, why).

    (Written into save_dir itself, a second look with the same save_dir would leave the first
    frame's depth.npz and calib.json beside its own raw.jpg and meta.json, and the agent's code
    would pair one frame's pixels with another's depth.)"""
    import io

    import numpy as np

    name = _head_save_dir(pin)
    try:
        folder = sink.sub(name)
    except OSError as exc:
        where = None if sink.path is None else sink.path / name
        return where, [f"nothing written: {name} is not a plain directory ({exc.strerror or exc})"]
    out: list[str] = []

    def put(name: str, data: bytes) -> None:
        try:
            with folder.open(name) as fh:
                fh.write(data)
            out.append(name)
        except OSError as exc:
            out.append(f"{name} not written ({exc.strerror or exc})")

    try:
        put("raw.jpg", pin.jpeg)
        doc = {
            "frame": pin.seq,
            "run": pin.run,
            "t_cap": pin.t_cap,
            "t_pin": pin.t_pin,
            "rgb": pin.meta,
            "depth": None if pin.depth is None else pin.depth[0],
            "body": pin.body,
            "calibration": "ok" if calib is not None else why,
            "calib_id": None if calib is None else calib.calib_id,
        }
        put("meta.json", _json.dumps(doc, indent=1, default=str).encode())
        if calib is not None:
            put("calib.json", _json.dumps(calib.doc, indent=1).encode())
        else:  # the reason is on the calibration line, and in meta.json
            out.append("calib.json not written (no calibration applies to this frame)")
        arrays = None if pin.depth is None else _head_depth_arrays(pin.depth[0], pin.depth[1])
        if pin.depth is None:
            out.append("depth.npz not written (this frame has no depth)")
        elif arrays is None:
            out.append("depth.npz not written (its depth frame is malformed)")
        else:
            buf = io.BytesIO()
            np.savez(buf, **arrays)  # uncompressed, like /raw/oak_depth: 2 MB in ms, not 130 ms
            put("depth.npz", buf.getvalue())
        for stale in set(HEAD_SAVE_FILES) - set(out):  # an earlier save's file must not stay
            try:
                folder.unlink(stale)
            except OSError:
                pass
        return folder.path, out
    finally:
        folder.close()


# ---- upper_body(grasp=)'s helpers ---------------------------------------------------------------

#: grasp's keys: the gripper, the target in the torso frame, the head-camera frame it came from
GRASP_KEYS = ("side", "target", "frame")
#: a grasp target further than this from torso_link's origin is out of any reach: a target in
#: millimetres, or in another frame, is refused rather than put on the card a metre off
GRASP_TARGET_MAX_M = 1.5
#: the jaws straddle a target that sits along the fingers within the jaws (the spec's "jaws" box,
#: base to finger ends), along the jaw inside the fully open jaws with this much to spare each
#: side, and across both within the jaws' own half-thickness (the same box)
GRASP_GAP_SPARE_M = 0.01
#: from this torso turn between now and the motion's end the card's picture says so: the head
#: camera rides the torso, so the live picture moves off the drawn jaws while such a motion plays
#: (measured: 5° of waist yaw moves the reach grip ~43 px)
GRASP_WAIST_NOTE_DEG = 1.0
#: the card's picture (nav_upper_body's params.preview) holds at most this many
#: points per line and this many characters per string: the facade refuses a block past them
PREVIEW_LINE_MAX = 16
PREVIEW_TEXT_MAX = 120

# ---- the grasp verbs' bounds: the stage chain, the jaw card, the sidestep ----------------------

#: a chain's stages at most — an open, a reach, a close, a lift, a release (the facade's STAGE_MAX)
STAGES_MAX = 6
#: how far a later arm stage's row 0 may sit from the previous arm stage's final pose, per joint.
#: Tighter than validate's START_TOL_RAD 0.3 (the belt: the facade's join tolerance and the
#: drive's UB_START_TOL): the drive seeds the next job from row 0 and slews at 2.5 rad/s, so a
#: 0.3 rad join snaps the arm ~0.12 s with the bag in the jaws
STAGE_JOIN_TOL_RAD = 0.02
#: both YAM grippers — the facade's GRIPPER_SIDES
GRIPPER_SIDES_SERVED = ("right", "left")
#: open and close ride the drive's token-gated `gripper` verb, release its tokenless
#: `gripper_release`; the facade routes them — the facade's GRIPPER_ACTIONS
GRIPPER_ACTIONS = ("open", "close", "release")
#: the jaws' travel a width may name (mm), inside the service's own open bounds — the closed-at-
#: hold width + 1 to the stroke − 1, 3..91.5 mm with the shipped priors — refused before any card
GRIPPER_WIDTH_MM = (3.0, 91.0)
#: nudge(sideways_m)'s bounds, the facade's SIDESTEP_MIN_M/MAX_M: under the drive's arrival
#: tolerance (0.10 m) the gait does not step; past 0.30 m a sidestep is a walk
SIDESTEP_MIN_M = 0.12
SIDESTEP_MAX_M = 0.30
#: how far ahead of the body's centre a pose carried through a walk (hold=True) may reach — the
#: furthest forward of the wrist, the grip point and the finger ends of either hand at the
#: motion's final pose (upper_body.forward_extent): the planner's AGENT_RADIUS_M, mirrored from
#: capra/nav/map/footprint.py the way STAGES_MAX mirrors STAGE_MAX. That radius covers the
#: walking pose's 0.33 m half-WIDTH; a held pose rides every later walk, and nothing else checks
#: its reach ahead: the grippers reach 0.19 m ahead at SONIC's idle and 0.14 m at the walking
#: pose, present_right's apex 0.55 m, a grip point tucked to the chest ~0.26 m — so a carried bag
#: past the radius would meet the door frame the planner clears
CARRY_FORWARD_MAX_M = 0.35


def _grasp_args(grasp) -> tuple[str, list[float], int | None]:
    """upper_body's grasp argument checked before anything is proposed: (the side, the target's
    three torso coordinates, the frame number or None). A ValueError says what to give."""
    from capra.device.head_view import GRIPPER_SIDES

    shape = (
        'grasp must be {"side": "right" or "left", "target": [x, y, z] (metres in your torso '
        'frame, as point_to_3d answers), "frame": the frame number you measured it in (optional)}'
    )
    if not isinstance(grasp, dict):
        raise ValueError(shape)
    extra = sorted(str(k)[:24] for k in grasp if k not in GRASP_KEYS)
    if extra:
        raise ValueError(f"{shape}; {', '.join(extra[:3])} is not one of its keys")
    side = grasp.get("side", "right")
    if side not in GRIPPER_SIDES:
        raise ValueError("grasp's side must be 'right' or 'left'")
    tgt = grasp.get("target")
    ok = isinstance(tgt, list | tuple) and len(tgt) == 3
    if not ok or not all(
        isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) for x in tgt
    ):
        raise ValueError(
            "grasp's target must be [x, y, z]: three numbers, metres in your torso frame, as "
            "point_to_3d answers"
        )
    target = [float(x) for x in tgt]
    reach = math.sqrt(sum(x * x for x in target))
    if reach > GRASP_TARGET_MAX_M:
        raise ValueError(
            f"grasp's target is {reach:.2f} m from your torso's origin, beyond any reach (under "
            f"{GRASP_TARGET_MAX_M:g} m): give it in metres, in your torso frame, as point_to_3d "
            "answers"
        )
    frame = grasp.get("frame")
    if frame is not None and not (isinstance(frame, int) and not isinstance(frame, bool)):
        raise ValueError("grasp's frame must be the frame number a look reported, or left out")
    return side, target, frame


# ---- the grasp verbs' arguments: gripper()'s and a chain's stages' -----------------------------

#: the jaw actions in words, for gripper()'s refusal and a gripper stage's
GRIPPER_ACTION_WORDS = (
    "'open' (to width_mm, default fully open), 'close' (squeeze until the jaws stop, then hold) "
    "or 'release' (open fully from a hold)"
)
#: a stage's keys: an arm stage names its trajectory or a saved motion, a gripper stage the
#: gripper and, with open or close, a width
STAGE_ARM_KEYS = ("name", "trajectory", "motion")
STAGE_GRIP_KEYS = ("name", "gripper", "width_mm")
STAGE_SHAPE = (
    'a stage is {"name": a short word for the card, "trajectory": {...}} or {"name", "motion": a '
    'saved motion\'s name} for an arm stage, {"name": "close" | "open" | "release", "gripper": '
    '"right", "width_mm": mm (optional)} for a gripper stage'
)


def _grip_args(side, action, width_mm) -> float | None:
    """gripper()'s arguments, and a gripper stage's, checked before any card in one order — the
    side, the action, a width where none is read, a width the service would refuse — with the
    facade's own numbers (GRIPPER_*): the width as a float, None for none. A ValueError says what
    to give."""
    if side not in GRIPPER_SIDES_SERVED:
        raise ValueError("side must be 'right' or 'left'")
    if action not in GRIPPER_ACTIONS:
        raise ValueError(f"action must be {GRIPPER_ACTION_WORDS}")
    if width_mm is None:
        return None
    if action == "release":
        raise ValueError(
            "width_mm is read with open (the width to move to) and close (the width you expect "
            "the object to stop at); release opens fully"
        )
    lo, hi = GRIPPER_WIDTH_MM
    width = _grip_num(width_mm)
    if width is None or not lo <= width <= hi:
        raise ValueError(
            f"width_mm must be {lo:g}..{hi:g} mm (the jaws' travel; the service refuses outside it)"
        )
    return width


def _stage_args(stage, k: int) -> dict:
    """Stage k of upper_body(stages=) checked before anything is validated or proposed: an arm
    stage as {"kind": "arm", "name", "trajectory", "motion"} (one of the two given), a gripper
    stage as the wire's {"kind": "gripper", "name", "side", "action"} with width_mm (open) or
    expect_width_mm (close) when a width was given — the keys gripper() sends, since the service
    reads a close's width as the width EXPECTED (gripper_core). The name is the card's word
    (REACH 1/3), cut as the facade cuts it. A ValueError says what to give, naming the stage."""
    if not isinstance(stage, dict):
        raise ValueError(f"stage {k} must be an object: {STAGE_SHAPE}")
    raw = stage.get("name")
    name = " ".join(str(raw).split())[:24] if isinstance(raw, str) else ""
    if not name:
        raise ValueError(
            f"stage {k} needs a name: a short word for the person's card (reach, close, lift, ...)"
        )
    who = f"stage {k} ({name})"
    if "gripper" in stage:
        extra = sorted(str(key)[:24] for key in stage if key not in STAGE_GRIP_KEYS)
        if extra:
            raise ValueError(
                f"{who}: {', '.join(extra[:3])} is not one of a gripper stage's keys; {STAGE_SHAPE}"
            )
        if name not in GRIPPER_ACTIONS:
            raise ValueError(f"{who}: a gripper stage's name is its action: {GRIPPER_ACTION_WORDS}")
        try:
            width = _grip_args(stage.get("gripper"), name, stage.get("width_mm"))
        except ValueError as exc:
            raise ValueError(f"{who}: {exc}") from None
        out = {"kind": "gripper", "name": name, "side": stage["gripper"], "action": name}
        if width is not None:
            out["width_mm" if name == "open" else "expect_width_mm"] = width
        return out
    extra = sorted(str(key)[:24] for key in stage if key not in STAGE_ARM_KEYS)
    if extra:
        raise ValueError(
            f"{who}: {', '.join(extra[:3])} is not one of an arm stage's keys; {STAGE_SHAPE}"
        )
    traj, motion = stage.get("trajectory"), stage.get("motion")
    if traj and motion:
        raise ValueError(f"{who}: give either a trajectory or a saved motion's name, not both")
    if not traj and not motion:
        raise ValueError(f"{who}: give a trajectory, a saved motion's name (motion) or a gripper")
    return {"kind": "arm", "name": name, "trajectory": traj, "motion": str(motion or "")}


def _carry_refused(model, q_end) -> str | None:
    """The refusal for a pose that would ride every walk (hold=True) with the jaws further ahead
    of the body's centre than the planner clears (CARRY_FORWARD_MAX_M), or None when it fits: the
    furthest forward of the wrist, the grip point and the finger ends of either hand at `q_end`
    (upper_body.forward_extent), the side named, the number from the model, the clearance in
    words (the refs publish no radius). Checked device-side like the stage join, before any card,
    for a hold alone — a hold=False motion hangs the arm and rides no walk."""
    from capra.device import upper_body as ub

    reach = ub.forward_extent(q_end, model)
    side = max(reach, key=reach.__getitem__, default=None)
    # the rows' joints are rounded (as_rows, 4 dp) and so is the reach: the boundary belongs to
    # the agent, as the join's does
    if side is None or reach[side] <= CARRY_FORWARD_MAX_M + 1e-9:
        return None
    return (
        f"a held pose rides every walk, and this one ends with the {side} jaws {reach[side]:.2f} m "
        "ahead of your centre — further than the planner clears around you: tuck the carry closer "
        "to your chest (or hold=False)"
    )


def _grasp_geometry(model, side: str, target, q_cap, q_cam, q_end) -> dict:
    """Where the `side` grip lands at the pose q_end against a grasp target given in torso_link as
    it stood at q_cap (the frame the target was measured in, else now), through upper_body's MuJoCo
    model at full precision. The target goes into the levelled body frame by torso_frame's rule
    (pos + R @ target); the offset target - grip is split along the gripper's own axes at q_end:
    "along" the fingers (+ when the target lies beyond the grip), "jaw" (the axis the jaws close
    along; its sign carries no meaning) and "across" both. "out" is how far along the fingers from
    the wrist the target sits, "miss" the straddle limits it breaks as (card words, agent words),
    none when the jaws straddle it, and "target_cam" the target in torso_link as it stands at
    q_cam: the camera's pose for the card's picture. Metres; a ValueError for a side the model
    lacks."""
    import numpy as np

    from capra.device import upper_body as ub

    mc = ub._scratch(ub._load(model))
    lift = np.array([0.0, 0.0, mc["z0"]])

    def torso(q):
        ub._set_upper(mc, q)
        o, R = ub._express(mc, "torso")
        return o - lift, R

    pos, R = torso(q_cap)
    p = pos + R @ np.asarray(target, dtype=float)
    h = ub._hand_frames(mc, q_end, frame="body", raw=True).get(side)
    if h is None:
        raise ValueError(f"the robot model has no {side} wrist")
    f, j = h["fingers"], h["jaw"]
    d = p - h["grip"]
    along, jaw, across = float(d @ f), abs(float(d @ j)), abs(float(d @ np.cross(f, j)))
    out = float((p - h["pos"]) @ f)
    box = next(b for b in ub._GRIPPER["boxes"] if b["name"] == "jaws")
    a0 = float(box["center"][0]) - float(box["half"][0])
    a1 = float(box["center"][0]) + float(box["half"][0])
    gap = float(ub._GRIPPER["open_gap_m"]) / 2.0 - GRASP_GAP_SPARE_M
    thick = float(box["half"][2])

    def mm(x: float) -> str:
        return f"{x * 1000.0:.0f}"

    miss = []
    if out < a0:
        miss.append(
            (
                "misses: behind the jaws",
                f"it sits {mm(out)} mm out along the fingers, nearer the wrist than the jaws "
                f"({mm(a0)}-{mm(a1)} mm)",
            )
        )
    elif out > a1:
        miss.append(
            (
                "misses: past the finger ends",
                f"it sits {mm(out)} mm out along the fingers, past the finger ends ({mm(a1)} mm)",
            )
        )
    if jaw >= gap:
        miss.append(
            (
                "misses: outside the open jaws",
                f"it is {mm(jaw)} mm from the grip along the jaw, outside the fully open jaws "
                f"(under {mm(gap)} mm, a centimetre to spare each side)",
            )
        )
    if across > thick:
        miss.append(
            (
                "misses: beside the jaws",
                f"it is {mm(across)} mm from the grip across both, beyond the jaws' "
                f"half-thickness ({mm(thick)} mm)",
            )
        )
    pos_c, R_c = torso(q_cam)
    return {
        "dist": float(np.linalg.norm(d)),
        "along": along,
        "jaw": jaw,
        "across": across,
        "out": out,
        "miss": miss,
        "target_cam": (R_c.T @ (p - pos_c)).tolist(),
    }


def _grasp_words(side: str, geo: dict) -> tuple[str, str, str]:
    """(the card's grasp line, which goes FIRST in the summary: the tool and the facade both cut
    the summary at 160 characters; the same without the split, the caption of the card's picture;
    the agent's line) for a _grasp_geometry answer."""

    def mm(x: float) -> int:
        return int(round(x * 1000.0)) or 0  # never "-0"

    d, a, j, c = mm(geo["dist"]), mm(geo["along"]), mm(geo["jaw"]), mm(geo["across"])
    verdict = geo["miss"][0][0] if geo["miss"] else "jaws straddle it"
    card = (
        f"grasp {side}: grip {d} mm from target (fingers {a:+d}, jaw {j}, across both {c} mm) · "
        f"{verdict}"
    )
    caption = f"grasp {side}: grip {d} mm from target · {verdict}"
    agent = (
        f"grasp ({side}): where this motion ends, the grip is {d} mm from the target: the target "
        f"is {abs(a)} mm {'beyond' if a >= 0 else 'short of'} the grip along the fingers, {j} mm "
        f"from it along the jaw, {c} mm across both; "
        + (
            "the jaws do not straddle it: " + "; ".join(w for _, w in geo["miss"])
            if geo["miss"]
            else "the jaws straddle it"
        )
    )
    return card, caption, agent


def _grasp_cam(q_cam, body) -> dict:
    """The camera's pose the picture was drawn for: the waist (the three waist joints of q_cam,
    what moves the head with the torso) and the pelvis IMU quaternion of the body sample, at its
    capture time. The deck draws the jaws over a LIVE frame; the frame's own pose (the viewer's
    body tap) must match this one, or the marks are off the scene (a 0.1 rad waist turn after
    the card puts the grip 55 px from where it was drawn)."""
    bs = body if isinstance(body, dict) else {}
    quat = bs.get("quat_wxyz")
    try:
        quat = [round(float(x), 5) for x in quat] if quat is not None and len(quat) == 4 else None
        if quat is not None and not all(math.isfinite(x) for x in quat):
            quat = None
    except (TypeError, ValueError):
        quat = None
    t = _p3d_stamp(bs)
    return {
        "t": round(float(t if t is not None else time.time()), 3),
        "waist": [round(float(v), 4) for v in list(q_cam)[:3]],
        "quat": quat,
    }


def _grasp_preview(gm: dict, target_uv, calib, text: str, cam: dict | None = None) -> dict:
    """The card's picture block (nav_upper_body's params.preview) from a
    head_view.gripper_marks answer, the target's pixel (None when the camera cannot show it) and
    the calibration it was drawn through. Built inside the facade's bounds (_valid_preview): a
    point or a line that falls further than a frame's width or height outside the frame is left
    out (None, or an empty line), a line holds at most PREVIEW_LINE_MAX points, a string at most
    PREVIEW_TEXT_MAX characters. jaw_open is the two open (or reported) pads as one bracket,
    jaw_closed the closed one (empty when the width is known)."""
    W, H = int(calib.width), int(calib.height)

    def inside(p) -> bool:
        try:
            u, v = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            return False
        ok = math.isfinite(u) and math.isfinite(v)
        return ok and -W <= u <= 2 * W and -H <= v <= 2 * H

    def point(p):
        return (
            [round(float(p[0]), 2), round(float(p[1]), 2)] if p is not None and inside(p) else None
        )

    def line(*parts) -> list:
        pts = [p for part in parts if part for p in part]
        if len(pts) > PREVIEW_LINE_MAX or not all(inside(p) for p in pts):
            return []
        return [[round(float(u), 2), round(float(v), 2)] for u, v in pts]

    return {
        "kind": "grasp",
        "v": 1,
        "side": gm["side"],
        "w": W,
        "h": H,
        "calib_id": str(calib.calib_id)[:PREVIEW_TEXT_MAX],
        "text": text[:PREVIEW_TEXT_MAX],
        "target_px": point(target_uv),
        "grip_px": point(gm.get("grip")),
        "tip_px": point(gm.get("tip")),
        "wrist_px": point(gm.get("wrist")),
        "jaw_open": line(*(gm.get("pad_open") or ())),
        "jaw_closed": line(*(gm.get("pad_closed") or ())),
        "approach": line(gm.get("approach")),
        "width_mm": gm.get("width_mm"),
        "waist_moved_deg": float(gm.get("waist_moved_deg") or 0.0),
        "cam": cam if cam is not None else {"t": 0.0, "waist": [0.0, 0.0, 0.0], "quat": None},
    }


def _grasp_picture(tap, calib_path, model, geo: dict, side: str, q_cam, q_end, caption: str):
    """The card's picture for a grasp: {"preview": the block, "gm": the gripper_marks answer,
    "target_uv": the target's pixel or None, "width_note": why the jaw width is unknown or "",
    "why": ""}, or {"preview": None, "why": why there is none}. Drawn through the calibration of
    the camera the deck shows (the newest colour frame's: the card's picture is the deck's live
    head-camera snapshot), for the camera as it stands now (q_cam): the jaws where the motion ends
    (q_end), as wide as the gripper reports (unknown: fully open and closed), and the target.
    Without a calibration for that camera there is no picture, and the line stays."""
    import numpy as np

    from capra.device import head_view as hv

    if tap is None:
        return {"preview": None, "why": "this device server taps no sensor wires"}
    newest = tap.latest("oak_rgb")
    if not newest or not isinstance(newest[0], dict):
        return {
            "preview": None,
            "why": "no head-camera frame has arrived (the camera unit is not running), so no "
            "calibration can be matched to the camera the card would show",
        }
    calib, why = hv.load_calib_for(newest[0], calib_path)
    if calib is None:
        return {"preview": None, "why": why}
    width_m, note = _head_jaw_width(tap, side, time.time(), "now")
    gm = hv.gripper_marks(q_end, q_cam, side, calib, width_m, model)
    uv, ok = calib.project_torso(np.array([geo["target_cam"]]))
    target_uv = [float(uv[0, 0]), float(uv[0, 1])] if bool(ok[0]) else None
    turn = float(gm.get("waist_moved_deg") or 0.0)
    text = caption
    if turn >= GRASP_WAIST_NOTE_DEG:
        text += f" · the torso turns {turn:.1f}° by the end"
    body = tap.latest("state")
    cam = _grasp_cam(q_cam, body[0] if body else None)
    return {
        "preview": _grasp_preview(gm, target_uv, calib, text, cam),
        "gm": gm,
        "target_uv": target_uv,
        "width_note": note,
        "why": "",
    }


def _grasp_picture_words(pic: dict) -> str:
    """The agent's line about the card's picture (a _grasp_picture answer): what is drawn where,
    or why there is no picture."""
    pv = pic.get("preview")
    if pv is None:
        return f"no picture on the card: {pic['why']}; the grasp line is on the card all the same"
    gm, W, H = pic["gm"], pv["w"], pv["h"]

    def at(name: str, p) -> str:
        if p is None:
            return f"{name}: not in the camera's view"
        u, v = p
        out = "" if (-0.5 <= u <= W - 0.5 and -0.5 <= v <= H - 0.5) else ", outside the frame"
        return f"{name} ({u:.1f}, {v:.1f}){out}"

    if gm.get("width_mm") is not None:
        jaws = f"the jaws {gm['width_mm']:.0f} mm apart, as the gripper reports"
    else:
        jaws = (
            f"the jaws fully open ({gm['open_mm']:.0f} mm) and closed, the width being unknown "
            f"({pic.get('width_note') or 'no reading'})"
        )
    line = (
        f"card picture: the live head-camera frame (calibration {pv['calib_id']}) with "
        f"{at('the target', pic.get('target_uv'))}, and where this motion ends "
        f"{at('the grip', gm.get('grip'))} and {jaws}"
    )
    unseen = {"approach": "the fingers' line", "pad_open": "the jaws", "pad_closed": "closed jaws"}
    gone = [words for n, words in unseen.items() if n in (gm.get("hidden") or ())]
    if gone:
        line += "; not drawn, out of the camera's view: " + ", ".join(gone)
    turn = float(pv.get("waist_moved_deg") or 0.0)
    if turn >= GRASP_WAIST_NOTE_DEG:
        line += (
            f"; this motion turns your torso {turn:.1f}° by its end, and the camera rides the "
            "torso: the drawing is for the camera as it stands now, so the live picture moves off "
            "it while the motion plays"
        )
    return line


# ---- point_to_3d's helpers ----------------------------------------------------------------------

#: the stereo window must be at least this full of depth to be read as the point's depth; below it
#: the counter plane stands in (holes: shiny or crinkled film, glass, screens)
P3D_MIN_VALID = 0.4
#: a counter height given above the soles is known to about this, 1-sigma: the model's
#: straight-legged stance stands ~2 cm taller than SONIC's bent knees, not corrected (not
#: measured on the robot)
P3D_STANCE_SIGMA_M = 0.02
#: the pelvis IMU's up, 1-sigma, for the plane methods. Open: not measured while SONIC balances
P3D_UP_SIGMA_DEG = 0.5
#: a counter plane from the stereo depth needs this many depth pixels in the band under the target,
#: and at least this share of them on the plane
P3D_PLANE_MIN_POINTS = 30
P3D_PLANE_MIN_INLIERS = 0.5
#: a single pixel's band: under its 9x9 depth window, this many colour pixels wide and tall
P3D_POINT_BAND = (64, 32)
#: at most this many band pixels are read (an even stride): plenty for the fit, cheap to invert
P3D_BAND_MAX = 4000
#: a box's top row is searched for up the vertical through its base, this far
P3D_BOX_MAX_H_M = 1.5
#: a box narrower or shorter than this (camera pixels) is no box
P3D_BOX_MIN_PX = 2.0
#: the grasp budget: a point is within it when 2-sigma along its least sure direction is at most
#: this, its depth window is not MIXED and every term of its sigma is known (reported, never
#: refused: the person sees it on the card)
P3D_BUDGET_M = 0.02
#: the newest body sample is fresh when its capture time "t" is at most this old (the capture
#: time, never the receipt time)...
P3D_BODY_MAX_AGE_S = 2.0
#: ...and at most this far ahead of the device server's clock: the drive stamps its samples on the
#: same Thor clock, so a stamp further ahead is a clock that stepped, not a sample taken now
P3D_BODY_AHEAD_S = 0.5
#: a box's front face is sought with its normal within this of the line of sight: any face the
#: camera sees (_p3d_face_plane)
P3D_FACE_MAX_DEG = 89.0
#: past this angle off the lens axis the factory model extrapolates: it puts the corners 75-76.5°
#: off-axis, while the device reports a 127° diagonal
P3D_EDGE_DEG = 60.0
#: the picture a pointing attaches: a window at this zoom on the target
P3D_PICTURE_ZOOM = 2.0
#: the depth window's box and the counter band, drawn in the picture
P3D_WINDOW_MARK = (120, 255, 120)


def _p3d_target(u, v, box) -> tuple[str, tuple[float, ...]]:
    """point_to_3d's target as ("point", (u, v)) or ("box", (u0, v0, u1, v1)) with u0 < u1 and
    v0 < v1, else a ValueError that says what to give."""
    both = "give the pixel as u and v, or box=[u0, v0, u1, v1], in full-frame camera pixels"

    def num(x) -> float:
        if isinstance(x, bool):
            raise ValueError
        f = float(x)
        if not math.isfinite(f):
            raise ValueError
        return f

    if box is not None:
        if u is not None or v is not None:
            raise ValueError(f"{both}, not both")
        try:
            b = [num(x) for x in box] if isinstance(box, list | tuple) else []
        except (TypeError, ValueError):
            b = []
        if len(b) != 4:
            raise ValueError(
                "box must be [u0, v0, u1, v1]: four camera pixels (the rulers' units) around "
                "the object's front face"
            )
        u0, u1 = sorted((b[0], b[2]))
        v0, v1 = sorted((b[1], b[3]))
        if u1 - u0 < P3D_BOX_MIN_PX or v1 - v0 < P3D_BOX_MIN_PX:
            raise ValueError(
                f"box [{b[0]:g}, {b[1]:g}, {b[2]:g}, {b[3]:g}] is not a box: give its corners at "
                f"least {P3D_BOX_MIN_PX:g} pixels apart, or the pixel as u and v"
            )
        return "box", (u0, v0, u1, v1)
    if u is None or v is None:
        raise ValueError(both)
    try:
        return "point", (num(u), num(v))
    except (TypeError, ValueError):
        raise ValueError(f"{both}: u and v must be numbers") from None


def _p3d_counter(h) -> float | None:
    """counter_height_m as a float (None stays None), else a ValueError that says what it is."""
    if h is None:
        return None
    try:
        f = float(h) if not isinstance(h, bool) else math.nan
    except (TypeError, ValueError):
        f = math.nan
    if not (math.isfinite(f) and 0.0 <= f <= 2.0):
        raise ValueError(
            "counter_height_m must be the counter's height above the floor you stand on, in "
            "metres (a number from 0 to 2)"
        )
    return f


def _p3d_stamp(sample) -> float | None:
    """A body sample's capture time "t" as a finite float, else None (missing, null, not a
    number)."""
    t = sample.get("t") if isinstance(sample, dict) else None
    if t is None or isinstance(t, bool):
        return None
    try:
        t = float(t)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) else None


def _p3d_body_now(tap) -> tuple[dict | None, str]:
    """(the newest body sample, "") when its capture time "t" is fresh: at most P3D_BODY_MAX_AGE_S
    old and at most P3D_BODY_AHEAD_S ahead of this clock. Else (None, why): why is "" when there is
    no sample or it is too old (body_moved's "no fresh body sample now" says so), and the refusal
    when the sample carries no capture time or one in the future.

    By the capture time only: a sample without one cannot be judged by when it arrived (as
    upper_body.measured_frame does for a wire that carries none), because the drive republishes its
    latest sample at 20 Hz whether or not a new one was read, so a receipt time says nothing about
    when the joints were measured; and a stamp in the future must not pass as fresh, however far
    ahead it is."""
    try:
        got = tap.latest("state")
    except Exception:  # noqa: BLE001
        return None, ""
    if not got or not isinstance(got[0], dict):
        return None, ""
    meta = got[0]
    stamp = _p3d_stamp(meta)
    if stamp is None:
        return None, (
            "the newest body sample carries no capture time, so whether the body moved since the "
            "frame is unknown; look again (if this repeats, the body wire is not stamping its "
            "samples: ask the person)"
        )
    age = time.time() - stamp
    if age < -P3D_BODY_AHEAD_S:
        return None, (
            f"the newest body sample is stamped {-age:.1f} s in the future, so whether the body "
            "moved since the frame is unknown; look again (if this repeats, the robot's clock "
            "has stepped: ask the person)"
        )
    if age > P3D_BODY_MAX_AGE_S:
        return None, ""
    return meta, ""


def _p3d_q17(body) -> list[float] | None:
    """A body sample's 17 upper-body joints in SONIC order (what upper_body.torso_frame takes), or
    None when its q is not 29 finite numbers."""
    from capra.device.upper_body import UB_FROM_BODY

    q = body.get("q") if isinstance(body, dict) else None
    if not isinstance(q, list | tuple) or len(q) != 29:
        return None
    try:
        out = [float(q[i]) for i in UB_FROM_BODY]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(x) for x in out) else None


def _p3d_basis(n):
    """Two unit vectors square to the unit vector n and to each other."""
    import numpy as np

    e1 = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _p3d_tilt(n, a: float, b: float):
    """The unit vector n turned by the small angles a and b (radians) about two axes square to it:
    a plane's normal or the up, perturbed for the numerical covariance."""
    import numpy as np

    n = np.asarray(n, dtype=np.float64) / np.linalg.norm(n)
    e1, e2 = _p3d_basis(n)
    m = n + a * e1 + b * e2
    return m / np.linalg.norm(m)


def _p3d_top_height(base, up, v0: float, K, dist) -> float | None:
    """How far up the vertical through `base` (camera frame, `up` the world's up there) the image
    reaches row v0: the height of an object standing at base whose top front edge the picture
    shows on row v0; None when the vertical never reaches that row within P3D_BOX_MAX_H_M.

    A row, not the pixel above the box's bottom centre: seen 47° down, a vertical edge leans in the
    picture (the synthetic bag's front face, 0.12 m to the right, leans 63 px over its 250 px). The
    ray through the pixel straight above the base passes 3.8 cm beside the vertical, and the
    closest point on the vertical to it is 8 mm short of the top; the vertical's own
    image crosses row v0 exactly at the top."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    base, up = np.asarray(base, dtype=np.float64), np.asarray(up, dtype=np.float64)

    def over(h):  # > 0 while the vertical is still below row v0 in the picture
        return og.project(base[None, :] + np.atleast_1d(h)[:, None] * up, K, dist)[0][:, 1] - v0

    hs = np.linspace(0.0, P3D_BOX_MAX_H_M, 301)
    s = over(hs)
    # a crossing needs both ends finite: project gives NaN at and behind the camera plane, so a
    # vertical that reaches that plane before row v0 (a head pitched past ~60°) has no crossing
    # there, never a sign flip taken for the top (checked at 47°, 60° and 75°)
    idx = np.flatnonzero(np.isfinite(s[:-1]) & np.isfinite(s[1:]) & (s[:-1] > 0) & (s[1:] <= 0))
    if not idx.size:
        return None
    lo, hi = float(hs[idx[0]]), float(hs[idx[0] + 1])
    while hi - lo > 1e-7:  # bisection: 16 steps from the 5 mm bracket
        mid = 0.5 * (lo + hi)
        if over(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _p3d_on_plane(K, dist, kind: str, target, n, d, up, on: str = "stand"):
    """The point a plane answers, in the camera frame (n . p + d = 0 the plane, `up` the world's up
    there or None). A point: where the pixel's ray meets the plane. A box, target = (bottom-centre
    u, bottom row v1, top row v0), answers the middle of its front face, whose bottom edge is where
    the bottom-centre pixel's ray meets the plane (the base):
      on="stand": the plane is the counter the box stands on; its height runs up the vertical
        through the base to the top row (_p3d_top_height), then oak_geometry.box_on_plane;
      on="face": the plane is the box's own front face (stereo); its height runs up the face,
        along the up as it lies in the face, to the top row (without an up: to where the top-centre
        pixel's ray meets the face).
    Returns (point (3,), {"height_m", ...} for a box or None), or None when a ray misses the plane
    or nothing at that base reaches the top row."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    if kind == "point":
        hit = og.ray_plane(og.pixel_ray([target], K, dist)[0], n, d)
        return None if hit is None else (hit["point"], None)
    um, v1, v0 = target
    ray_b = og.pixel_ray([[um, v1]], K, dist)[0]
    hit = og.ray_plane(ray_b, n, d)
    if hit is None:
        return None
    base = hit["point"]
    if on == "face":
        nn = np.asarray(n, dtype=np.float64) / np.linalg.norm(n)
        w = None if up is None else np.asarray(up) - (np.asarray(up) @ nn) * nn
        if w is None or np.linalg.norm(w) < 0.3:  # no up, or a face lying nearly flat
            top = og.ray_plane(og.pixel_ray([[um, v0]], K, dist)[0], n, d)
            if top is None:
                return None
            return (base + top["point"]) / 2.0, {
                "height_m": float(np.linalg.norm(top["point"] - base))
            }
        w = w / np.linalg.norm(w)
        h = _p3d_top_height(base, w, v0, K, dist)
        return None if h is None else (base + w * (h / 2.0), {"height_m": h})
    h = _p3d_top_height(base, up, v0, K, dist)
    if h is None:
        return None
    top = base + h * np.asarray(up) / np.linalg.norm(up)
    b = og.box_on_plane(ray_b, top / top[2], n, d, up)
    return None if b is None else (b["grasp"], b)


def _p3d_plane_cov(K, dist, kind: str, target, n, d, up, s_n: float, s_d: float, on="stand"):
    """(point, box dict, covariance (3, 3)) of _p3d_on_plane in the camera frame, or None.

    Numerical: central differences of the answer over the pointing (POINT_SIGMA_PX per pixel
    coordinate: u and v of a point; a box's bottom-centre u and v and its top row), the plane's
    tilt (s_n radians about two axes) and offset (s_d metres), and for a box the up (the IMU's,
    P3D_UP_SIGMA_DEG), each taken as independent: cov = J diag(sigma^2) J^T."""
    import numpy as np

    from capra.device.head_view import POINT_SIGMA_PX

    n = np.asarray(n, dtype=np.float64)
    nn = float(np.linalg.norm(n))
    n, d = n / nn, float(d) / nn
    x0 = list(target)
    got = _p3d_on_plane(K, dist, kind, x0, n, d, up, on)
    if got is None:
        return None
    s_up = math.radians(P3D_UP_SIGMA_DEG)
    terms = [(i, 0.25, POINT_SIGMA_PX) for i in range(len(x0))]
    terms += [("na", 1e-4, s_n), ("nb", 1e-4, s_n), ("d", 1e-4, s_d)]
    if kind == "box" and up is not None:
        terms += [("ua", 1e-4, s_up), ("ub", 1e-4, s_up)]
    cols, sig = [], []
    for key, h, s in terms:
        pair = []
        for sign in (1.0, -1.0):
            x, nx, dx, ux = list(x0), n, d, up
            if isinstance(key, int):
                x[key] += sign * h
            elif key == "na":
                nx = _p3d_tilt(n, sign * h, 0.0)
            elif key == "nb":
                nx = _p3d_tilt(n, 0.0, sign * h)
            elif key == "d":
                dx = d + sign * h
            elif key == "ua":
                ux = _p3d_tilt(up, sign * h, 0.0)
            else:
                ux = _p3d_tilt(up, 0.0, sign * h)
            r = _p3d_on_plane(K, dist, kind, x, nx, dx, ux, on)
            if r is None:  # a grazing plane: the answer is not differentiable here
                return None
            pair.append(r[0])
        cols.append((pair[0] - pair[1]) / (2.0 * h))
        sig.append(s)
    J = np.column_stack(cols)
    return got[0], got[1], J @ np.diag(np.square(sig)) @ J.T


def _p3d_depth_points(depth: dict, uv_d):
    """Camera-frame points of the depth image at the integer depth pixels uv_d (M, 2), each along
    its OWN pixel's ray through the depth frame's lens (z = the depth in metres): (points (N, 3),
    the depth pixels used (N, 2)), keeping only depths in 0.15-1.5 m (depth_window's range)."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    img = depth["depth_mm"]
    H, W = img.shape
    uv_d = np.asarray(uv_d, dtype=np.int64).reshape(-1, 2)
    inside = (uv_d[:, 0] >= 0) & (uv_d[:, 0] < W) & (uv_d[:, 1] >= 0) & (uv_d[:, 1] < H)
    uv_d = uv_d[inside]
    z = img[uv_d[:, 1], uv_d[:, 0]].astype(np.float64) / 1000.0
    keep = (z >= 0.15) & (z <= 1.5)
    uv_d, z = uv_d[keep], z[keep]
    if not len(z):
        return np.zeros((0, 3)), uv_d
    rays = og.pixel_ray(uv_d.astype(np.float64), depth["K"], depth["dist"])
    pts = z[:, None] * rays
    ok = np.isfinite(pts).all(axis=1)
    return pts[ok], uv_d[ok]


def _p3d_stereo_sigma(depth: dict, z: float) -> float:
    """The stereo unit's own depth noise at z (oak_geometry.stereo_sigma_z with the depth frame's
    fx_mono and baseline_m), or NaN when the frame does not carry them."""
    from capra.sensors import oak_geometry as og

    fx, base = float(depth.get("fx_mono", math.nan)), float(depth.get("baseline_m", math.nan))
    if not (math.isfinite(fx) and fx > 0 and math.isfinite(base) and base > 0):
        return math.nan
    return float(og.stereo_sigma_z(z, fx, base))


def _p3d_band_plane(calib, depth: dict, kind: str, target, up_c) -> tuple[dict | None, str]:
    """The counter plane under the target, fitted to the stereo depth (the camera frame): ({n, d,
    s_n, s_d, n_points, inlier_frac, tilt_deg, band}, "") or (None, why not). The band is the
    box's width and half its height straight under it (a pixel: P3D_POINT_BAND under its window).

    s_d is the fit's own standard error on the offset with the stereo noise at the band's depth
    added as a floor the fit cannot average away (a depth bias shifts every point alike); s_n is
    the fit's standard error on the tilt."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    if kind == "point":
        u, v = target
        bw, bh = P3D_POINT_BAND
        bu0, bu1, bv0, bv1 = u - bw / 2.0, u + bw / 2.0, v + 5.0, v + 4.0 + bh
    else:
        u0, v0, u1, v1 = target
        bu0, bu1, bv0, bv1 = u0, u1, v1 + 1.0, v1 + max(2.0, 0.5 * (v1 - v0))
    us = np.arange(max(0, math.ceil(bu0)), min(calib.width - 1, math.floor(bu1)) + 1)
    vs = np.arange(max(0, math.ceil(bv0)), min(calib.height - 1, math.floor(bv1)) + 1)
    band = (float(bu0), float(bv0), float(bu1), float(bv1))
    if not (us.size and vs.size):
        return None, "the band under it is outside the frame"
    step = max(1, math.ceil(math.sqrt(us.size * vs.size / P3D_BAND_MAX)))
    uu, vv = np.meshgrid(us[::step].astype(np.float64), vs[::step].astype(np.float64))
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    uv_d = og.to_depth_pixel(uv, calib.K, calib.dist, depth["K"], depth["dist"])
    uv_d = np.unique(np.floor(uv_d[np.isfinite(uv_d).all(axis=1)] + 0.5), axis=0)
    pts, _ = _p3d_depth_points(depth, uv_d)
    if len(pts) < P3D_PLANE_MIN_POINTS:
        return None, (
            f"the band under it has depth at {len(pts)} pixels ({P3D_PLANE_MIN_POINTS} needed for "
            "the counter plane)"
        )
    fit = og.fit_plane(pts, up_c)
    if fit is None or fit["inlier_frac"] < P3D_PLANE_MIN_INLIERS:
        return None, "no level surface was found in the band under it"
    n, d = fit["n"], fit["d"]
    inl = np.abs(pts @ n + d) < 0.005  # fit_plane's own inlier threshold
    s_n, s_d, _ = _p3d_plane_sigmas(pts[inl], n, d, depth)
    return {
        "n": n,
        "d": d,
        "s_n": s_n,
        "s_d": s_d,
        "n_points": int(len(pts)),
        "inlier_frac": float(fit["inlier_frac"]),
        "tilt_deg": float(fit["tilt_deg"]),
        "band": band,
    }, ""


def _p3d_plane_sigmas(pts, n, d, depth: dict) -> tuple[float, float, float]:
    """(s_n, s_d, spread) of a plane n . p + d = 0 fitted to the depth points pts: the fit's
    standard errors on its tilt (radians) and offset (metres), the offset's with the stereo noise
    at the points' depth added as a floor the fit cannot average away (a depth bias shifts every
    point alike), and the points' spread about the plane (IQR / 1.349, depth_window's measure)."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    r = pts @ n + d
    m = len(r)
    s_fit = (float(np.std(r, ddof=min(3, m - 1))) if m > 1 else 0.0) / math.sqrt(max(m, 1))
    e1, e2 = _p3d_basis(n)
    c = pts - pts.mean(axis=0)
    extent = max(1e-6, min(float(np.std(c @ e1)), float(np.std(c @ e2))))
    floor = _p3d_stereo_sigma(depth, float(np.median(pts[:, 2])))
    q25, q75 = np.percentile(r, [25.0, 75.0])
    return (
        s_fit / extent,
        math.hypot(s_fit, floor if math.isfinite(floor) else 0.0),
        float(q75 - q25) / og.IQR_TO_SIGMA,
    )


def _p3d_face_plane(depth: dict, win: dict) -> dict | None:
    """A box's front face from the stereo depth of its window: the window's DOMINANT surface, the
    plane the most of its points lie near (oak_geometry.fit_plane's seeded RANSAC, within twice
    the stereo noise at the window's depth but at least 5 mm, its normal within P3D_FACE_MAX_DEG
    of the line of sight and turned toward the camera), refitted to those points; as {n, d, s_n,
    s_d, spread_m, mixed, n_points}; None with under 10 points, points along a line, or no such
    plane. s_n and s_d are the fit's, on the points it was fitted to; the spread is of ALL the
    window's points about it, so a second surface shows in it. The spread is ABOUT the face: the
    window's raw depth spread on a face seen 47° down is its slope, not two surfaces (the
    synthetic bag's upright face reads 28 mm).

    The dominant surface, not a least-squares plane through every point: a window half on a face
    470 mm away and half on one at 510 mm tilts that plane 16° across the two, with 11.3 mm of
    spread about it: never MIXED, and "within" at 8.8 mm with its point on neither surface. About
    the dominant surface the spread is 29.7 mm. On a clean face every point lies near it, and the
    plane is the least-squares one through all of them."""
    import numpy as np

    from capra.sensors import oak_geometry as og

    if win.get("window") is None:
        return None
    wu0, wv0, wu1, wv1 = win["window"]
    vv, uu = np.mgrid[wv0 : wv1 + 1, wu0 : wu1 + 1]
    uv_d = np.column_stack([uu.ravel(), vv.ravel()])
    if len(uv_d) > 2000:
        uv_d = uv_d[:: math.ceil(len(uv_d) / 2000)]
    pts, _ = _p3d_depth_points(depth, uv_d)
    if len(pts) < 10:
        return None
    centroid = pts.mean(axis=0)
    sv = np.linalg.svd(pts - centroid, compute_uv=False)
    if sv[1] < 1e-4:  # the points lie along a line: no face to take a normal of
        return None
    # near: within the stereo noise, so a clean face keeps its points whatever its range, while
    # a second surface a few noise widths back is not taken in by a plane tilted across the two
    # (within MIXED_SPREAD_M, 15 mm, a tilted plane holds 90 % of that 40 mm step, either surface
    # 50 %)
    s_st = _p3d_stereo_sigma(depth, float(np.median(pts[:, 2])))
    near = max(0.005, 2.0 * s_st) if math.isfinite(s_st) else 0.005
    # "up" here is toward the camera: fit_plane turns the normal along it
    fit = og.fit_plane(pts, -centroid, max_tilt_deg=P3D_FACE_MAX_DEG, thresh_m=near)
    if fit is None:
        return None
    n, d = fit["n"], fit["d"]
    inl = np.abs(pts @ n + d) < near  # fit_plane's own inliers
    s_n, s_d, _ = _p3d_plane_sigmas(pts[inl], n, d, depth)
    spread = float(np.subtract(*np.percentile(pts @ n + d, [75.0, 25.0]))) / og.IQR_TO_SIGMA
    return {
        "n": n,
        "d": d,
        "s_n": s_n,
        "s_d": s_d,
        "spread_m": spread,
        "mixed": bool(spread > og.MIXED_SPREAD_M),
        "n_points": int(len(pts)),
    }


def _p3d_compute(
    calib,
    kind: str,
    target,
    depth: dict | None,
    depth_why: str,
    depth_fix: str,
    counter_h: float | None,
    q17,
    model,
    quat,
) -> dict:
    """point_to_3d's measurement, off the event loop: {"refused": why} or the answer.

    calib is the frame's HeadCalib, kind/target _p3d_target's, depth the frame's usable
    _head_depth_arrays or None (depth_why says why, depth_fix what to do), counter_h metres above
    the soles or None, q17 the frame's joints (for upper_body.torso_frame on `model`), quat its
    pelvis quaternion. The methods in order: stereo, then the counter plane from the stereo depth
    under the target, then the counter at counter_h; otherwise a refusal naming what each lacked.
    MuJoCo is used for torso_frame alone: without it the stereo method still answers."""
    import numpy as np

    from capra.device import upper_body as _ub
    from capra.device.head_view import POINT_SIGMA_PX
    from capra.sensors import oak_geometry as og

    K, dist = calib.K, calib.dist
    R_tc, t_tc = calib.T_torso_cam[:3, :3], calib.T_torso_cam[:3, 3]
    if kind == "point":
        u, v = target
        centre = (u, v)
        named = {"c": (u, v)}
        what = f"pixel ({u:.1f}, {v:.1f})"
    else:
        u0, v0, u1, v1 = target
        um, vm = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        centre = (um, vm)
        named = {"c": (um, vm), "bm": (um, v1), "tm": (um, v0), "bl": (u0, v1), "br": (u1, v1)}
        named.update(tl=(u0, v0), tr=(u1, v0), ml=(u0, vm), mr=(u1, vm))  # the rim, for depth
        what = "box"
    # every ray this answer needs in one inversion (the lens inverse is most of its cost)
    ray_arr = og.pixel_ray(list(named.values()), K, dist)
    if not np.isfinite(ray_arr).all():
        return {
            "refused": f"{what if kind == 'point' else 'part of this box'} has no ray in this "
            "camera's lens model (the model folds there, near the edge of the frame); point "
            "nearer the middle of the frame"
        }
    rays = dict(zip(named, ray_arr))
    if depth is None and counter_h is None:
        return {
            "refused": f"{depth_why}, so point_to_3d needs the stereo unit, or counter_height_m: "
            f"{depth_fix}, or give counter_height_m (the counter's height above the floor you "
            "stand on, in metres)"
        }

    notes: list[str] = []
    try:
        tf = _ub.torso_frame(q17, model) if q17 is not None else None
        tf_why = "" if q17 is not None else "the frame's body sample carries no joint positions"
    except Exception as exc:  # noqa: BLE001 — no model here: the stereo method still answers
        tf, tf_why = None, f"the robot model cannot be loaded here: {type(exc).__name__}: {exc}"
    up_t, up_why = None, ""
    if tf is None:
        up_why = f"which way is up is unknown ({tf_why[:160]})"
    else:
        try:
            up_t = og.up_in_torso(tf["R"], quat)
        except (TypeError, ValueError):  # zeros (before the IMU's first packet), or not numbers
            up_why = (
                "this frame's body sample carries no IMU orientation, so which way is up is unknown"
            )
    up_c = None if up_t is None else R_tc.T @ up_t

    # ---- stereo: the depth window at the pixel (the central part of a box)
    win = None
    if depth is not None:
        # the depth pixel of a colour pixel: its ray through the depth frame's own lens
        # (oak_geometry.to_depth_pixel, on the rays already inverted)
        Kd, dd = depth["K"], depth["dist"]
        if kind == "point":
            win = og.depth_window(depth["depth_mm"], center_d=og.project(rays["c"], Kd, dd)[0][0])
        else:
            rim = np.array([rays[k] for k in ("tl", "tr", "bl", "br", "tm", "bm", "ml", "mr")])
            rd = og.project(rim, Kd, dd)[0]
            if np.isfinite(rd).all():
                win = og.depth_window(
                    depth["depth_mm"],
                    box_d=(rd[:, 0].min(), rd[:, 1].min(), rd[:, 0].max(), rd[:, 1].max()),
                )
            else:
                win = {"z_m": math.nan, "spread_m": math.nan, "valid_frac": 0.0, "n": 0}
                win.update(mixed=False, window=None)
    plane, band_why, face, method = None, "", None, ""
    if win is not None and win["valid_frac"] >= P3D_MIN_VALID:
        method = "stereo"
        z = float(win["z_m"])
        s_st = _p3d_stereo_sigma(depth, z)
        if not math.isfinite(s_st):  # not counted, and said: see noise_missing below
            s_st = 0.0
        # a box answers the middle of its front face, as the plane methods do: its window's
        # face, from its bottom row up to its top row. The box's centre pixel is not that middle:
        # seen 47° down the face leans in the picture, and the synthetic bag's centre pixel sits
        # 3.5 cm to its side
        fp = _p3d_face_plane(depth, win) if kind == "box" else None
        got = None
        if fp is not None:
            got = _p3d_plane_cov(
                K, dist, kind, (um, v1, v0), fp["n"], fp["d"], up_c, fp["s_n"], fp["s_d"], "face"
            )
        if got is not None:
            p_c, onb, cov_c = got
            if fp["mixed"]:
                # two surfaces in the window: which one the object is does not average away. The
                # face's s_d is its fit's standard error, the spread / sqrt(N): how well the plane
                # is placed, not which surface it is (a window of 470 and 530 mm depths would
                # answer 5.6 mm at 2-sigma, "within", 30 mm from either surface). So the spread
                # goes in whole, as depth along the ray, as the pixel's window spread does below:
                # the larger of the window's depth spread and the spread about the face, the
                # latter as depth (a gap g along the normal is g / |n. r| in depth along the ray r
                # = [x, y, 1])
                r = p_c / p_c[2]
                s_amb = max(
                    float(win["spread_m"]),
                    fp["spread_m"] / max(abs(float(fp["n"] @ r)), 1e-3),
                )
                cov_c = cov_c + s_amb**2 * np.outer(r, r)
            win = {**win, "spread_m": fp["spread_m"], "mixed": fp["mixed"], "about_face": True}
            ends = [og.ray_plane(rays[k], fp["n"], fp["d"]) for k in ("bl", "br")]
            face = {
                "normal_c": fp["n"],
                "width_m": math.nan
                if None in ends
                else float(np.linalg.norm(ends[1]["point"] - ends[0]["point"])),
                "height_m": float(onb["height_m"]),
            }
        else:
            p_c = z * rays["c"]
            s_z = math.hypot(s_st, float(win["spread_m"]))
            J2 = og.local_jacobian([centre], K, dist)[0]
            cov_c = og.cov_cam(rays["c"][:2], z, s_z, POINT_SIGMA_PX, J2)
            if kind == "box":
                face = {"normal_c": None, "width_m": math.nan, "height_m": math.nan}
                notes.append(
                    "the box's front face could not be fitted to its depth, so the point is its "
                    "centre pixel at the window's median depth, not the middle of its face"
                )
    else:
        # ---- a plane: the counter under the target, from the stereo depth or the given height
        why_not = []
        if depth is None:
            why_not.append(depth_why)
        else:
            why_not.append(
                f"the depth at this {'pixel' if kind == 'point' else 'box'} is too sparse "
                f"({win['valid_frac']:.0%} of its window has depth, {P3D_MIN_VALID:.0%} needed)"
            )
            if up_c is None:
                band_why = f"the counter plane needs the up, and {up_why}"
            else:
                plane, band_why = _p3d_band_plane(calib, depth, kind, target, up_c)
                if plane is not None:
                    method = "plane:stereo"
            if plane is None:
                why_not.append(band_why)
        if plane is None and counter_h is not None:
            if up_c is None:
                why_not.append(f"counter_height_m needs the up, and {up_why}")
            else:
                pos = np.asarray(tf["pos"], dtype=np.float64)
                up_b = np.asarray(tf["R"], dtype=np.float64) @ up_t
                # the torso origin's height above the floor along gravity (the floor through the
                # body frame's origin, under the soles): pos[2] with the pelvis level
                h_t0 = float(up_b @ pos)
                cam_h = h_t0 + float(up_t @ t_tc)
                if counter_h > cam_h - 0.05:
                    return {
                        "refused": f"counter_height_m {counter_h:.3f} m is not below the head "
                        f"camera, which is {cam_h:.2f} m above the floor you stand on; give the "
                        "counter's height in metres above that floor"
                    }
                plane = {
                    "n": up_c,
                    "d": float(up_t @ t_tc) + h_t0 - counter_h,
                    "s_n": math.radians(P3D_UP_SIGMA_DEG),
                    "s_d": P3D_STANCE_SIGMA_M,
                    "band": None,
                }
                method = "plane:given"
        if plane is None:
            if counter_h is None:
                why_not.append(
                    "give counter_height_m (the counter's height above the floor you stand on, in "
                    "metres) to point on the counter instead"
                )
            return {"refused": "; ".join(w for w in why_not if w)}
        # why the stereo method did not answer, said first on the depth line
        plane["instead_of"] = "; ".join(w for w in why_not if w)
        x = centre if kind == "point" else (um, v1, v0)
        got = _p3d_plane_cov(
            K, dist, kind, x, plane["n"], plane["d"], up_c, plane["s_n"], plane["s_d"]
        )
        if got is None:
            return {
                "refused": (
                    "this pixel's ray does not meet the counter plane in front of the camera"
                    if kind == "point"
                    else "no object standing on the counter where this box's bottom row meets it "
                    f"reaches its top row within {P3D_BOX_MAX_H_M:g} m: draw the box around the "
                    "object's front face, its bottom row where it stands"
                )
            }
        p_c, onb, cov_c = got
        grazing = og.ray_plane(rays["c"] if kind == "point" else rays["bm"], plane["n"], plane["d"])
        plane["grazing_deg"] = None if grazing is None else float(grazing["grazing_deg"])
        if kind == "box":
            base_l = og.ray_plane(rays["bl"], plane["n"], plane["d"])
            base_r = og.ray_plane(rays["br"], plane["n"], plane["d"])
            width = (
                float(np.linalg.norm(base_r["point"] - base_l["point"]))
                if base_l is not None and base_r is not None
                else math.nan
            )
            face = {"normal_c": None, "width_m": width, "height_m": float(onb["height_m"])}

    p_t = R_tc @ p_c + t_tc
    cov_t = og.cov_torso(cov_c, R_tc, p_t - t_tc, calib.pos_std_m, calib.rot_std_rad)
    cov_t = 0.5 * (cov_t + cov_t.T)
    off = math.degrees(math.atan(math.hypot(rays["c"][0], rays["c"][1])))  # off_axis_deg's rule
    # the stereo methods' sigma counts the stereo unit's own depth noise from the depth frame's
    # baseline_m and fx_mono; a unit that could not read its stereo calibration leaves them unset,
    # and the sigma is then without that term (at 1.1 m that answers "within" at 7.5 mm, where
    # the stereo noise alone is 22.7 mm at 2-sigma). plane:given reads no depth
    noise_missing = method != "plane:given" and not math.isfinite(_p3d_stereo_sigma(depth, 1.0))
    if noise_missing:
        notes.append(
            "the stereo noise term is missing: this frame's depth did not carry its stereo "
            "baseline and focal length (baseline_m, fx_mono), so the sigma above is without the "
            "depth noise of the stereo unit, which grows with the square of the range; ask the "
            "person to restart the oak_stereo unit (it could not read its stereo calibration), "
            "then look again"
        )
    return {
        "method": method,
        "noise_missing": noise_missing,
        "mixed": bool(method == "stereo" and win["mixed"]),
        "what": what,
        "p_c": p_c,
        "p_t": p_t,
        "cov_t": cov_t,
        "sigma": np.sqrt(np.clip(np.diag(cov_t), 0.0, None)),
        "sigma_up": None if up_t is None else float(math.sqrt(max(0.0, up_t @ cov_t @ up_t))),
        "worst_2s": 2.0 * math.sqrt(max(0.0, float(np.linalg.eigvalsh(cov_t).max()))),
        "win": win,
        "plane": plane,
        "face": face,
        "range_m": float(np.linalg.norm(p_c)),
        "off_axis_deg": off,
        "notes": notes,
        "body": None if tf is None else np.asarray(tf["pos"]) + np.asarray(tf["R"]) @ p_t,
        "tf_why": tf_why,
        "up_why": up_why,
        "R_tc": R_tc,
    }


class Toolbox:
    """The tool handlers. Backends injected (tests pass fakes):
    ``probe``/``main`` expose .call(action, params, rcv_ms=None) and its async
    form .acall; ``events`` is an EventPublisher."""

    def __init__(self, probe, main, events) -> None:
        self.probe = probe
        self.main = main
        self.events = events
        #: the toolset label /tools reports: "raw", "raw+twin" where a twin is configured (set by
        #: build_toolbox)
        self.toolset_name = "raw"
        #: the read-only wire tap behind /raw/scan|pose|body;
        #: None when the device server runs without the sensor wires
        self.tap = None
        self.twin = None  # the twin lane, set by the server when configured
        #: reflection | idle — set via POST /phase (token-gated), never by a tool: the reflection
        #: turn must not be able to move the robot, and that has to hold server-side, not as a
        #: sentence in the prompt.
        self.phase = "idle"
        #: per gripper side, the (state, frozen) pair the agent last saw of it on a decorated
        #: reply: a slip, a fault and a freeze are pushed once each, on the transition
        self._grip_seen: dict = {}

    # ---- plumbing -----------------------------------------------------------

    def _emit(self, kind: str, **fields) -> None:
        self.events.emit(kind, **fields)

    async def _decorations(self) -> str:
        """Recurring state riding every substantive return: SoC, a halt and the jaws' news
        (pushed ONCE each: measured, a pull-side tool for such state gets about 4
        calls in 100 questions, so push is the rule). Never raises; a decoration
        failure must not break the tool it rides on."""
        notes = []
        st: dict = {}
        try:
            st = await self.probe.acall("get_state", {}, rcv_ms=1500)
            soc = st.get("soc")
            if soc is not None:
                fl = " · BATTERY FLOOR" if st.get("battery_floor") else ""
                notes.append(f"soc={int(soc)}%{fl}")
                # the soft wrap-up threshold rides the trailer, on every
                # decorated reply
                if st.get("battery_floor") is not True and int(soc) <= 24:
                    notes.append(
                        "WRAP UP NOW: return toward HOME with "
                        "margin — the drive refuses all motion "
                        "at 20%"
                    )
            # a HALT that fired BETWEEN tool calls: pushed ONCE on the
            # next decorated reply, so the agent learns of it — mid-goto
            # the wait loop already reports it
            lh = st.get("last_halt")
            if (
                isinstance(lh, dict)
                and lh.get("t")
                and lh["t"] != getattr(self, "_halt_seen_t", None)
            ):
                age = max(0.0, time.time() - float(lh["t"]))
                # age-capped: _halt_seen_t lives in THIS process while
                # last_halt persists in the facade, so without the cap
                # every device restart would re-surface a halt from a
                # previous session as a fresh alarm. Also never announce
                # the operator's own verb. MARK SEEN ONLY WHAT GETS
                # HANDLED: marking before the filters would permanently
                # swallow a real halt whose announcement is merely late
                # (a first tool call 11 min after the button).
                if lh.get("why") == "device halt()":
                    self._halt_seen_t = lh["t"]  # own verb: not news
                elif age < 600:
                    self._halt_seen_t = lh["t"]
                    notes.append(
                        f"HALTED {lh.get('why', '?')} "
                        f"({age:.0f}s ago) — the human (or a "
                        "safety chain) stopped everything; "
                        "reassess before more motion"
                    )
                else:
                    self._halt_seen_t = lh["t"]
                    notes.append(
                        f"NOTE: a HALT was pressed {age / 60:.0f} "
                        "min ago and never surfaced until now "
                        f"({lh.get('why', '?')}); the state "
                        "since then reflects a stopped robot"
                    )
        except Exception:  # noqa: BLE001
            pass
        try:
            # the jaws: a slip, a fault, a freeze that happened BETWEEN tool calls,
            # pushed ONCE each on the next decorated reply, the halt's rule — read off the
            # drive's snapshot the facade passes through in the same get_state. The first sight
            # of a side seeds silently: the device restarts, and a hold that predates this
            # process is not news. An event that began and ended between two
            # replies shows only as the jaws' end state (the tap keeps no event frames).
            for side, g in (st.get("grippers") or {}).items():
                if isinstance(g, dict) and g:
                    self._grip_seen[side], line = _grip_news(
                        str(side), self._grip_seen.get(side), g
                    )
                    if line:
                        notes.append(line)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.phase != "idle":
                notes.append(f"phase={self.phase}")
        except Exception:  # noqa: BLE001
            pass
        return ("\n[" + " | ".join(notes) + "]") if notes else ""

    # ---- perception ---------------------------------------------------------

    #: where tools may save files for the agent: its scratch root (set from the config)
    agent_scratch_root: str = "/srv/capra_agent/scratch"

    def _scratch_dir(self, path: str, arg: str = "save_dir") -> tuple[_ScratchSink | None, str]:
        """The directory a tool writes the agent's files into: `path` resolved against the scratch
        root (relative paths inside it), refused outside it, made when missing, and opened as a
        _ScratchSink (its .path the resolved directory), which never follows a link planted
        inside. (sink, "") or (None, the ERROR the tool returns, naming its argument `arg`). One
        rule for observe(save_dir), upper_body(record_dir), twin_upper_body(record_dir) and
        head_look(save_dir), so no tool's copy drifts (a mkdir must never raise out of a tool).

        The check is by name (resolved: a link that points out is refused in these words); the
        directory is then reached by fd, from the root's parent through the root and every name
        below it, each made when missing and entered with O_NOFOLLOW (_ScratchSink.walk). (A check
        and a pathname mkdir/open would be two steps, so the agent could swap an ANCESTOR for a
        link between them, and O_NOFOLLOW guards the last name only.) The
        root itself is walked into, not trusted by name: the harness root it sits in is
        group-writable by the jailed agent (thor_agent_jail.sh, setgid 2775), so the agent can
        rename its scratch. Only the root's parent, the operator's configuration, is resolved."""
        from pathlib import Path as _P

        conf = _P(self.agent_scratch_root).expanduser().absolute()
        base, head = (conf.parent.resolve(), [conf.name]) if conf.name else (conf.resolve(), [])
        root = base / conf.name if conf.name else base
        cand = _P(path).expanduser()
        try:
            cand = (cand if cand.is_absolute() else root / cand).resolve()
        except (OSError, ValueError, RuntimeError) as exc:  # a NUL byte, a loop of links
            return None, f"ERROR: {arg} {str(path)[:120]!r} is not a directory name ({exc})"
        if root not in cand.parents and cand != root:
            return None, f"ERROR: {arg} must be inside your scratch ({root})"
        try:
            if not os.path.isdir(base):  # the operator's side, made by name as before
                os.makedirs(base, exist_ok=True)
            return _ScratchSink.walk(base, [*head, *cand.relative_to(root).parts], cand), ""
        except (OSError, ValueError) as exc:
            return None, f"ERROR: {arg} {cand} is not a plain directory ({exc})"

    async def observe(
        self,
        views: int = 4,
        hfov_deg: float = 90.0,
        still_s: float = 1.0,
        save_dir: str = "",
        cam_pitch_deg: float | None = None,
        cam_roll_deg: float | None = None,
    ) -> str:
        """One look in one call: where you are, what is around you, what you see.

        Text: your pose in the map frame (the goto frame), battery, the nearest obstacle per 30°
        sector around your heading (12 sectors, obstacle band 0.15–1.8 m above the floor, out to
        8 m) and the free distance straight ahead. Two images: a contact sheet of `views` levelled
        perspective views around the horizon (front first, then left-positive azimuths, `hfov_deg`
        each) and a top-down of the levelled scan (8 m radius; x forward-at-boot up the page, y to
        the RIGHT — exactly the goto frame) with your pose as the red arrow. The scan is `still_s`
        seconds of registered lidar frames — stand still for it. `save_dir` (a directory inside your
        scratch) also receives the full-size views, the sheet, the top-down and the points (npz,
        map frame) for your own scripts. cam_pitch_deg/cam_roll_deg: the camera tilt you measured
        this session (else the model's default); the views are only as level as that number."""
        import asyncio
        import io
        import math as _m
        import time as _t

        import numpy as _np

        t_start = _t.time()
        r = await self.probe.acall("get_state", {}, rcv_ms=2500)
        if r.get("status") != "ok" or not r.get("map_pose"):
            return f"ERROR: no pose ({r.get('message', 'get_state failed')})"
        mp = r["map_pose"]
        x0, y0 = float(mp["position"][0]), float(mp["position"][1])
        hdg = float(mp["heading_deg"])
        soc = r.get("soc")
        tap = getattr(self, "tap", None)
        notes: list[str] = []
        out_dir = None
        sink = None
        if save_dir:
            sink, err = self._scratch_dir(save_dir, "save_dir")
            if sink is None:
                return err
            out_dir = sink.path

        # ---- the scan: still_s of registered frames, already in the agent's map frame
        pts_list: list = []
        seen_t: set = set()
        if tap is not None:
            t_end = _t.time() + max(0.0, float(still_s))
            while True:
                got = tap.latest("slam_scan")
                if got is not None:
                    meta, payload, _ = got
                    tm = float(meta.get("t", 0.0))
                    if tm not in seen_t:
                        seen_t.add(tm)
                        try:
                            pts_list.append(
                                _np.frombuffer(payload, dtype="<f4").reshape(-1, 3).copy()
                            )
                        except ValueError:
                            pass
                if _t.time() >= t_end:
                    break
                await asyncio.sleep(0.1)
        sector_txt, free_ahead, n_pts, floor_z = "no scan frames (SLAM lane down?)", None, 0, None
        topdown_png = None
        P = _np.concatenate(pts_list) if pts_list else _np.zeros((0, 3), dtype="<f4")
        if P.shape[0] >= 50:  # an empty or near-empty window is 'no scan', not a crash
            # the slam_scan wire IS the agent's map frame — x forward at boot, y RIGHT, z DOWN,
            # the numbers goto()/state() speak (tap.py, /raw/scan?frame=map). No flip: a flip
            # here would mirror every sector about the map's y=0 line and read the ceiling as the
            # floor
            n_pts = int(P.shape[0])
            dx, dy = P[:, 0] - x0, P[:, 1] - y0
            rng = _np.hypot(dx, dy)
            near = rng < 4.0
            floor_z = (
                float(_np.percentile(P[near, 2], 95))
                if near.any()
                else float(_np.percentile(P[:, 2], 95))
            )
            band = (
                (P[:, 2] < floor_z - 0.15) & (P[:, 2] > floor_z - 1.8) & (rng > 0.3) & (rng <= 8.0)
            )
            bearing = _np.degrees(_np.arctan2(dy, dx)) - hdg  # clockwise-positive, like the heading
            rel = (bearing + 180.0) % 360.0 - 180.0
            sec = (_np.round(rel / 30.0).astype(int)) % 12
            names = [
                "ahead",
                "30° right",
                "60° right",
                "90° right",
                "120° right",
                "150° right",
                "behind",
                "150° left",
                "120° left",
                "90° left",
                "60° left",
                "30° left",
            ]
            parts = []
            for k in range(12):
                m = band & (sec == k)
                parts.append(
                    f"{names[k]} {float(rng[m].min()):.1f}" if m.any() else f"{names[k]} >8"
                )
            sector_txt = " · ".join(parts)
            fa = band & (_np.abs(rel) <= 15.0)
            free_ahead = float(rng[fa].min()) if fa.any() else 8.0
            try:
                from PIL import Image, ImageDraw

                S, R = 640, 8.0
                ppm = S / (2 * R)
                im = Image.new("RGB", (S, S), (255, 255, 255))
                dr = ImageDraw.Draw(im)
                for g in range(-8, 9):
                    c = int(S / 2 + g * ppm)
                    dr.line([(c, 0), (c, S)], fill=(235, 235, 235))
                    dr.line([(0, c), (S, c)], fill=(235, 235, 235))
                step = max(1, n_pts // 40000)
                px = im.load()
                for sel, col in ((~band, (200, 200, 200)), (band, (40, 40, 40))):
                    q = P[sel][::step]
                    u = (S / 2 + (q[:, 1] - y0) * ppm).astype(int)
                    v = (S / 2 - (q[:, 0] - x0) * ppm).astype(int)
                    ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
                    for uu, vv in zip(u[ok], v[ok]):
                        px[int(uu), int(vv)] = col
                h = _m.radians(hdg)
                tip = (S / 2 + _m.sin(h) * 0.6 * ppm, S / 2 - _m.cos(h) * 0.6 * ppm)
                dr.line([(S / 2, S / 2), tip], fill=(220, 30, 30), width=4)
                dr.ellipse([S / 2 - 6, S / 2 - 6, S / 2 + 6, S / 2 + 6], fill=(220, 30, 30))
                dr.text(
                    (6, 4),
                    f"top-down 8 m · x fwd-at-boot up · y right → · hdg {hdg:.0f}°",
                    fill=(0, 0, 0),
                )
                buf = io.BytesIO()
                im.save(buf, "PNG")
                topdown_png = buf.getvalue()
            except Exception as exc:  # noqa: BLE001
                notes.append(f"top-down failed ({type(exc).__name__})")
            if sink is not None:
                try:
                    with sink.open("points.npz") as fh:
                        _np.savez_compressed(
                            fh,
                            xyz_map=P.astype("<f4"),
                            pose=_np.array([x0, y0, hdg]),
                            floor_z_down=floor_z,
                        )
                except OSError as exc:
                    notes.append(f"points.npz not written ({exc.strerror or exc})")

        # ---- the views: the camera wire's equirect cut into levelled perspectives
        sheet_jpg = None
        cam_txt = "no camera frame"
        if tap is not None and int(views) > 0:
            got = tap.latest("rgb360")
            if got is not None:
                meta, payload, t_rx = got
                age = _t.time() - t_rx

                def _cut():
                    from PIL import Image

                    from capra.twin.camera import CameraModel, contact_sheet, standard_views

                    pano = Image.open(io.BytesIO(payload)).convert("RGB")
                    cam = CameraModel()
                    if cam_pitch_deg is not None or cam_roll_deg is not None:
                        cam = cam.tilted(float(cam_pitch_deg or 0.0), float(cam_roll_deg or 0.0))
                    vs = standard_views(
                        pano, cam, n=int(views), hfov_deg=float(hfov_deg), size=(960, 720)
                    )
                    sheet = contact_sheet(vs, cols=2 if len(vs) > 1 else 1, thumb_w=880)
                    b = io.BytesIO()
                    sheet.save(b, "JPEG", quality=82)
                    if sink is not None:
                        views_dir = sink.sub("views")
                        try:
                            for v in vs:
                                nm = v.name or f"az{int(v.yaw_deg):03d}"
                                with views_dir.open(f"{nm}.jpg") as fh:
                                    Image.fromarray(v.image).save(fh, "JPEG", quality=88)
                            with sink.open("sheet.jpg") as fh:
                                sheet.save(fh, "JPEG", quality=85)
                        finally:
                            views_dir.close()
                    return b.getvalue(), pano.size

                try:
                    sheet_jpg, size = await asyncio.to_thread(_cut)
                    tilt = (
                        f", tilt {cam_pitch_deg or 0:+.1f}°/{cam_roll_deg or 0:+.1f}°"
                        if cam_pitch_deg is not None
                        else ", model tilt (measure yours)"
                    )
                    cam_txt = (
                        f"{views} views × {hfov_deg:.0f}° from a {size[0]}×{size[1]} "
                        f"frame {age:.1f} s old{tilt}"
                    )
                except Exception as exc:  # noqa: BLE001
                    cam_txt = f"views failed ({type(exc).__name__}: {str(exc)[:60]})"
        if sheet_jpg:
            self._attach(sheet_jpg, "observe_views")
        if topdown_png:
            self._attach(topdown_png, "observe_topdown", fmt="png")
            if sink is not None:
                try:
                    with sink.open("topdown.png") as fh:
                        fh.write(topdown_png)
                except OSError as exc:
                    notes.append(f"topdown.png not written ({exc.strerror or exc})")
        if sink is not None:
            sink.close()
        self._emit(
            "device_result",
            tool="observe",
            ok=True,
            n_pts=n_pts,
            views=int(views),
            free_ahead_m=free_ahead,
            took_s=round(_t.time() - t_start, 2),
        )
        lines = [
            f"observe @ map ({x0:.2f}, {y0:.2f}) hdg {hdg:.1f}° · "
            f"soc={soc if soc is not None else '?'}% · "
            f"{_t.time() - t_start:.1f} s",
            (
                f"scan: {n_pts} pts from {len(seen_t)} frames over {still_s:.1f} s, "
                f"floor at z_down {floor_z:.2f}"
                if n_pts
                else "scan: " + sector_txt
            ),
        ]
        if n_pts:
            lines.append(f"nearest obstacle per 30° sector (m, clockwise from ahead): {sector_txt}")
            lines.append(f"free straight ahead (±15°): {free_ahead:.1f} m")
        imgs = [
            n
            for n, ok in (("contact sheet", bool(sheet_jpg)), ("top-down", bool(topdown_png)))
            if ok
        ]
        lines.append(
            f"views: {cam_txt}; images attached: "
            + (", ".join(imgs) or "none")
            + " (top-down: 8 m radius, x fwd-at-boot up, y right — the goto frame; red arrow = you)"
        )
        if out_dir is not None:
            lines.append(
                f"saved: {out_dir} (views/, sheet.jpg, topdown.png, points.npz in the map frame)"
            )
        lines += notes
        return "\n".join(lines)

    # ---- the head camera ----------------------------------------------------------------------

    #: the installed head-camera calibration (build_toolbox sets it from --head-calib)
    head_calib_path: str = "~/.capra/head_oak_calib.json"
    #: the frames the agent looked at (head_view.PinStore), shared with /raw/oak?seq=; build_toolbox
    #: makes one, a Toolbox built by hand gets one at its first look
    head_pins = None

    def _head_pins(self):
        if getattr(self, "head_pins", None) is None:
            from capra.device.head_view import PinStore

            self.head_pins = PinStore()
        return self.head_pins

    def _head_pin(self, tap, frame):
        """(the pin, "") that frame=N names, or (None, why not in the agent's words): the one
        lookup head_look(frame=) and point_to_3d share. N alone, judged against the camera's
        current run (the newest colour frame's): a pin from before a restart is refused, and so
        is a number pinned in two runs (head_view.PinStore.lookup)."""
        newest = tap.latest("oak_rgb")
        return self._head_pins().get(frame, current=newest[0].get("run") if newest else None)

    async def _head_frame(self, tap, t_call: float) -> tuple[tuple | None, bool]:
        """The colour frame a look takes, as the tap's (meta, jpeg, t_received), and whether the
        camera captured it after `t_call`; (None, False) when no frame is kept.

        It waits up to HEAD_WAIT_S for a frame captured after the call started, so that a look
        taken right after a motion shows the scene after it, and among those takes the newest one
        whose depth arrived (by run and seq: the two come on two wires). While the stereo unit runs
        (a kept frame of the same run says depth=true, or a fresh depth frame of that run is kept)
        a frame without depth is not taken before the wait ends: that unit sends depth with every
        second frame, so a paired frame is one frame away (0.1 s at 10 fps). A colour-only unit's
        frames all say depth=false and are taken at once. Past the wait: the newest frame
        captured after the call, depth or not; failing that (the camera sent nothing new for the
        whole wait), the newest kept frame (preferring one with depth), from before the call,
        which the caller dates in its text and refuses beyond OAK_STALE_S by its capture age."""
        import asyncio

        from capra.device import head_view as hv

        want_depth = bool(getattr(tap, "oak_depth_wire", None))

        def has_depth(f) -> bool:
            seq, run = f[0].get("seq"), f[0].get("run")
            if not isinstance(seq, int) or isinstance(seq, bool):
                return False
            return tap.by_seq("oak_depth", seq, run=run) is not None

        def newest_paired(frames):
            return next((f for f in reversed(frames) if has_depth(f)), None) if want_depth else None

        def captured_after(f) -> bool:
            # a capture time ahead of this clock proves nothing: such a frame is never "new", and
            # the caller refuses it by its age (else a frame stamped 30 s ahead would be taken
            # over the newest one, which has no capture time at all)
            tc = hv.capture_time(f[0])
            return tc is not None and t_call < tc <= time.time() + hv.OAK_STALE_S

        def pairing(f, kept) -> bool:
            # whether f's unit sends depth: a depth=false frame alone says nothing, since the
            # stereo unit marks every second frame so (at the real 10 Hz the odd frame comes
            # first in about half the looks, and would be pinned without depth 0.1 s before its
            # successor's pair arrives)
            if not want_depth:
                return False
            run = f[0].get("run")
            if any(k[0].get("run") == run and k[0].get("depth") is True for k in kept):
                return True
            d = tap.latest("oak_depth")
            age = None if d is None or d[0].get("run") != run else hv.capture_age_s(d[0])
            return age is not None and abs(age) <= hv.OAK_STALE_S

        deadline = t_call + HEAD_WAIT_S
        while True:
            kept = tap.recent("oak_rgb")
            new = [f for f in kept if captured_after(f)]
            got = newest_paired(new)
            if got is not None:
                return got, True
            if new and not pairing(new[-1], kept):  # colour only: no depth to wait for
                return new[-1], True
            if time.time() >= deadline:
                break
            await asyncio.sleep(0.02)
        if new:  # no frame of the call's had its depth within the wait: the newest, without
            return new[-1], True
        if not kept:
            return None, False
        return newest_paired(kept) or kept[-1], False

    async def _head_pending_arm_pose(self) -> tuple[list[float] | None, str]:
        """(the final row's 17 joints of the arm proposal waiting on the person's card, "") from
        the facade's proposal record, or (None, why not, in words for the agent). Pending means
        proposed and not yet answered: an approved, running or finished motion is not drawn as
        one to come."""
        try:
            pr = await self.probe.acall("pixel_proposal", {}, rcv_ms=2500)
        except Exception as exc:  # noqa: BLE001 — the probe's own errors come back as a dict
            pr = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        if not isinstance(pr, dict) or pr.get("status") != "ok":
            msg = str((pr or {}).get("message") or "no reply")[:120]
            return None, f"the pending proposal could not be read ({msg}); try again"
        p = pr.get("proposal") or {}
        if p.get("src") != "upper_body" or p.get("state") != "proposed":
            last = f": the last one is {p.get('state')}" if p.get("src") == "upper_body" else ""
            return None, f"no arm proposal is waiting on the person's card{last}"
        rows = p.get("rows")
        row = rows[-1] if isinstance(rows, list) and rows else None
        q = row[1:] if isinstance(row, list) and len(row) == 18 else []
        if len(q) != 17 or not all(
            isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) for x in q
        ):
            return None, "the pending arm proposal carries no final pose"
        return [float(x) for x in q], ""

    async def _head_gripper(self, tap, pin, mode: str, q_pose, side: str) -> dict:
        """What head_look's gripper overlay needs besides the calibration, read before the picture
        is drawn: {"what": the mode in the text's words, "q_pose" (the joints drawn) and "q_cam"
        (the frame's own, from its body sample), "width_m" and "width_note" (_head_jaw_width), and
        "why": "" or why the overlay is refused}. The calibration is checked where the picture is
        drawn, and refuses first.

        A pose other than the frame's (a proposal, or q17) is drawn where it would be against the
        scene as the frame shows it: that holds only while the body stands where it stood at the
        frame's capture, so it is refused as point_to_3d refuses (head_view.body_moved). The
        frame's own gripper is drawn whatever happened since: it is what the frame shows."""
        from capra.device import head_view as hv

        what = {
            "now": "as this frame shows it",
            "proposal": "where the pending arm proposal ends",
            "pose": "at the pose you gave",
        }[mode]
        out = {"what": what, "q_pose": None, "q_cam": None, "width_m": None, "width_note": ""}
        q_cam = _p3d_q17(pin.body)
        if q_cam is None:
            out["why"] = (
                "this frame has no body sample with your joints at its capture time, so where your "
                "arm and the camera were is unknown; look again (if this repeats, ask the person: "
                "the body wire is silent)"
            )
            return out
        out["q_cam"] = q_cam
        if mode == "now":
            out["q_pose"] = q_cam
        elif mode == "pose":
            out["q_pose"] = list(q_pose)
        else:
            out["q_pose"], why = await self._head_pending_arm_pose()
            if why:
                out["why"] = why
                return out
        if mode != "now":
            then = pin.body if _p3d_stamp(pin.body) is not None else None
            body_now, now_why = _p3d_body_now(tap)
            why = now_why if then is not None and now_why else hv.body_moved(then, body_now)
            if why:
                out["why"] = why
                return out
        if mode == "now" and pin.t_cap is not None:
            out["width_m"], out["width_note"] = _head_jaw_width(
                tap, side, pin.t_cap, "this frame's capture", pinned=pin.grippers or {}
            )
        else:
            out["width_m"], out["width_note"] = _head_jaw_width(tap, side, time.time(), "now")
        out["why"] = ""
        return out

    async def head_look(
        self,
        crop: list | None = None,
        zoom: float = 2.0,
        frame: int | None = None,
        points: list | None = None,
        torso_points: list | None = None,
        gripper: str = "",
        q17: list | None = None,
        side: str = "right",
        save_dir: str = "",
    ) -> str:
        """One still frame from the HEAD camera, with rulers in camera pixels.

        The head camera sits in your head, pitched down toward your hands and what is within your
        reach. Its frame is the RAW 1280x800 colour image, not undistorted: straight lines bow near
        the edges. Every pixel here and in point_to_3d is a full-frame pixel (u to the right, v
        down, pixel centres at whole numbers), never a 0..1 fraction. Without `crop` the picture
        is the whole frame; crop=[u, v] centres a window on that pixel, `zoom` 1 to 3 picture
        pixels per camera pixel (the picture is 768x480: zoom 2 shows 384x240 camera pixels, zoom
        3 shows 256x160). The rulers are labelled in full-frame pixels at every zoom: read a pixel
        off them as it is, never rescale it.

        A look without `frame` waits up to 0.6 s for a frame the camera captures after this call
        started (with the stereo unit running, the newest one whose depth arrived); if none comes,
        it takes the newest frame of the last 2 s and says it is from before this call. It PINS
        the frame together with your body's joints and IMU at its capture time. The result names
        it: frame N. frame=N shows a pinned frame again, at another crop or zoom, without taking a
        new one; point_to_3d(frame=N, ...) measures in exactly that frame. Your last 8 looks stay
        pinned, each for 10 min after you last looked at it. Frame numbers start again when the
        camera restarts: while two pinned frames share a number, frame=N names neither and is
        refused; look again and use the new look's number.

        points: [[u, v], ...] full-frame pixels to mark, numbered 1, 2, ... torso_points:
        [[x, y, z], ...] metres in your TORSO frame, drawn T1, T2, ... where the camera's
        calibration puts them. save_dir: a directory inside your scratch; each look saves into a
        folder of its own there, frame_<N>_<run>, which the result names: raw.jpg (the frame
        exactly as the camera sent it), meta.json (its description and the body sample),
        calib.json (the calibration, when one applies to this frame) and depth.npz (the depth,
        when the frame has one). Nothing else is in that folder.

        gripper: draws your `side` gripper ('right', the default, or 'left') into the frame where
        the camera's calibration puts it: 'now' as this frame shows it (your joints at its capture
        time), 'proposal' where the arm proposal waiting on the person's card ends (its last row),
        or 'pose' at q17, 17 joint angles in radians in SONIC order as upper_body takes them.
        Drawn: the wrist and the grip point between the jaws (ringed and named), the line the
        fingers point along, from the wrist to 8 cm past the finger ends, and the jaws' inner
        faces (magenta), as far apart as the gripper reports; when it reports no width (not
        homed, or its service is not running) the jaws fully open (magenta) and closed (violet)
        are both drawn. The result gives each point's pixel and the grip in your torso frame. A
        pose other than this frame's is drawn against the scene as this frame shows it, which
        holds only while your body stands where it stood then (refused otherwise, as point_to_3d
        refuses); the result says how far that pose turns your torso, which the camera rides.

        Without a calibration installed for this camera, the picture still comes, and
        torso_points, the gripper and point_to_3d refuse; the result says why. The camera runs
        only when the person starts it. The result also says when the picture was NOT attached
        (images off, or this device server's image budget spent)."""
        import asyncio
        import dataclasses
        import hashlib

        from capra.device import head_view as hv

        t_call = time.time()

        def refuse(why: str) -> str:
            self._emit("device_result", tool="head_look", ok=False, refused=why[:200])
            return f"REFUSED: {why}"

        tap = getattr(self, "tap", None)
        if tap is None:
            return refuse("this device server taps no sensor wires, so it has no head camera")
        # the arguments first, then the scratch: a typo must cost no wait
        try:
            pts = _coords(
                points, 2, "points must be a list of [u, v] camera pixels (the rulers' units)"
            )
            tps = _coords(
                torso_points,
                3,
                "torso_points must be a list of [x, y, z] metres in your torso frame",
            )
            hv.window(crop, zoom)
            mode, q_pose = _head_gripper_args(gripper, q17, side)
        except ValueError as exc:
            return refuse(str(exc))
        sink = None
        if save_dir:
            sink, err = self._scratch_dir(save_dir, "save_dir")
            if sink is None:
                return err
        try:
            pins = self._head_pins()
            fresh = False  # this look pinned the frame for the first time
            after_call = False
            if frame is not None:
                # a pin from before a restart, or a number two runs share, is refused by name
                pin, why = self._head_pin(tap, frame)
                if pin is None:
                    return refuse(why)
                if pin.depth is None:  # pinned before its depth arrived: the ring may hold it now
                    late = tap.by_seq("oak_depth", pin.seq, run=pin.run)
                    pin = pin if late is None else dataclasses.replace(pin, depth=late)
            else:
                if not getattr(tap, "oak_wire", None):
                    return refuse(
                        "this device server was started without the head-camera wire, so it has "
                        "no head camera"
                    )
                rgb, after_call = await self._head_frame(tap, t_call)
                if rgb is None:
                    return refuse(
                        "no head-camera frame has arrived: the camera unit (oak, or oak_stereo for "
                        "colour with depth) is not running; ask the person to start it (the "
                        "deck's STACK panel)"
                    )
                meta = rgb[0]
                now = time.time()
                age = hv.capture_age_s(meta, now)
                # stale by CAPTURE time, however recently it arrived
                if age is None:
                    return refuse(
                        "the newest head-camera frame carries no capture time, so its age is "
                        "unknown; ask the person to restart the camera unit (the deck's STACK "
                        "panel)"
                    )
                if age > hv.OAK_STALE_S:
                    return refuse(
                        f"the newest head-camera frame was captured {age:.1f} s ago (stale beyond "
                        f"{hv.OAK_STALE_S:g} s by capture time): the camera unit has stopped "
                        "sending; ask the person to check it (the deck's STACK panel)"
                    )
                if age < -hv.OAK_STALE_S:
                    return refuse(
                        f"the newest head-camera frame's capture time is {-age:.1f} s ahead of "
                        "this computer's clock; ask the person to restart the camera unit (the "
                        "deck's STACK panel)"
                    )
                seq, run = meta.get("seq"), meta.get("run")
                if not (isinstance(seq, int) and not isinstance(seq, bool) and run):
                    return refuse(
                        "the head-camera frame carries no frame number and run, so it cannot be "
                        "pinned; ask the person to restart the camera unit (the deck's STACK "
                        "panel)"
                    )
                run = str(run)
                depth = tap.by_seq("oak_depth", seq, run=run)
                t_cap = hv.capture_time(meta)
                near = tap.nearest("state", t_cap, tol_s=0.1)
                body = near[0] if near is not None else None
                grips = _head_grip_readings(tap, t_cap)
                old, _ = pins.get(seq, run=run, now=now)
                if old is not None:  # the camera sent nothing newer: the same frame again
                    pin = dataclasses.replace(
                        old,
                        depth=old.depth or depth,
                        body=old.body or body,
                        grippers=old.grippers or grips,
                    )
                else:
                    pin = hv.Pin(run, seq, rgb, depth, body, now, grips)
                    fresh = True
            meta = pin.meta
            try:
                fw, fh = int(meta.get("w") or hv.FRAME_W), int(meta.get("h") or hv.FRAME_H)
                win = hv.window(crop, zoom, fw, fh)
            except (TypeError, ValueError) as exc:
                return refuse(str(exc))
            calib_path = getattr(self, "head_calib_path", "")
            where = (
                "the whole frame"
                if crop is None
                else f"zoom {win.s:g} at ({float(crop[0]):.0f}, {float(crop[1]):.0f})"
            )
            title = f"frame {pin.seq} · {where} · rulers: camera pixels"
            marks = [{"u": u, "v": v, "label": str(i + 1)} for i, (u, v) in enumerate(pts)]
            # the gripper overlay's joints and jaw width; the calibration is _draw's
            grip = await self._head_gripper(tap, pin, mode, q_pose, side) if mode else None
            model = None
            if grip is not None:
                from pathlib import Path as _P

                model = _P(self.robot_model)
                if not model.is_absolute():
                    model = _P(__file__).resolve().parents[2] / model

            def _draw():
                calib, why = hv.load_calib_for(meta, calib_path)
                projected = []
                if calib is not None and tps:
                    uv, ok = calib.project_torso(tps)
                    projected = [
                        (float(uv[i, 0]), float(uv[i, 1]), bool(ok[i])) for i in range(len(tps))
                    ]
                gm, grip_why = None, ""
                if grip is not None:
                    # without a calibration for this frame the overlay refuses first, whatever
                    # else it lacks; the picture still comes
                    grip_why = why if calib is None else grip["why"]
                    if not grip_why:
                        try:
                            gm = hv.gripper_marks(
                                grip["q_pose"], grip["q_cam"], side, calib, grip["width_m"], model
                            )
                        except Exception as exc:  # noqa: BLE001 — no model here: the picture stays
                            grip_why = (
                                f"the robot model could not place your arm here "
                                f"({type(exc).__name__}: {str(exc)[:160]})"
                            )
                shown = (hv.gripper_draw(gm) if gm is not None else []) + marks
                shown += [
                    {"u": u, "v": v, "label": f"T{i + 1}", "color": TORSO_MARK}
                    for i, (u, v, ok) in enumerate(projected)
                    if ok
                ]
                # the caption is not lengthened for the overlay: the idle gripper is drawn in the
                # caption's band (picture rows 418-459, the caption's 450-467), and naming the
                # gripper there brings its end to 20 px of the jaws (measured); the text names
                # the overlay instead
                return calib, why, projected, gm, grip_why, hv.render(pin.jpeg, win, shown, title)

            try:
                calib, why_uncal, projected, gm, grip_why, png = await asyncio.to_thread(_draw)
            except Exception as exc:  # noqa: BLE001 — a frame that will not decode is refused
                return refuse(
                    f"frame {pin.seq}'s picture could not be made ({type(exc).__name__}: "
                    f"{str(exc)[:120]}); look again"
                )
            # pinned once it rendered; a look at a pinned frame restarts its time
            pin = dataclasses.replace(pin, t_pin=time.time())
            pins.put(pin)

            before = len(self._attach_slot())
            spent = getattr(self, "_images_sent", 0)
            self._attach(png, f"head_look:{pin.seq}", fmt="png")
            attached = len(self._attach_slot()) > before
            if attached:
                img_txt = f"image attached ({hv.DISPLAY_W}x{hv.DISPLAY_H})"
            elif spent >= self.IMAGE_BUDGET:
                img_txt = (
                    f"image NOT attached: this device server's image budget is spent "
                    f"({spent}/{self.IMAGE_BUDGET}); the frame is pinned all the same, and your "
                    f'code can read it (Robot.raw_oak(seq={pin.seq}, run="{pin.run}")) or '
                    "save_dir can write it"
                )
            else:
                img_txt = "image NOT attached: it could not be encoded; look again"

            saved_at, saved = None, []
            if sink is not None:
                saved_at, saved = await asyncio.to_thread(_head_save, sink, pin, calib, why_uncal)

            # ---- the text
            lines = []
            cap_age = hv.capture_age_s(meta)
            age_txt = (
                f"captured {cap_age:.2f} s ago" if cap_age is not None else "capture time unknown"
            )
            if frame is not None:
                age_txt += ", shown again"
            elif not after_call:
                age_txt += f", before this call: no newer frame came within {HEAD_WAIT_S:g} s"
            lines.append(f"head camera: frame {pin.seq} (run {pin.run}), {age_txt}")
            lines.append(
                f"window: u {win.u0:.0f}-{win.u0 + win.w - 1:.0f}, v {win.v0:.0f}-"
                f"{win.v0 + win.h - 1:.0f} of the {fw}x{fh} raw frame, {win.s:g} picture px per "
                "camera px; the rulers are camera pixels"
            )
            if pin.depth is not None:
                lines.append("depth: yes, aligned to this frame")
            elif not getattr(tap, "oak_depth_wire", None):
                lines.append("depth: none (this device server was started without the depth wire)")
            elif meta.get("depth") is True:
                lines.append(
                    "depth: none for this frame: its depth frame did not arrive; look again for "
                    "one with depth"
                )
            else:
                lines.append(
                    "depth: none for this frame (only the oak_stereo unit sends depth, with every "
                    "second frame)"
                )
            if calib is not None:
                lines.append(f"calibration: ok (calib {calib.calib_id})")
            else:
                lines.append(
                    f"calibration: {why_uncal}; torso_points and point_to_3d refuse, the picture "
                    "still works"
                )
            if pin.body is None:
                lines.append(
                    "body: no body sample at this frame's capture time, so point_to_3d will "
                    "refuse this frame; look again (if this repeats, ask the person: the body "
                    "wire is silent)"
                )
            if pts:
                lines.append(
                    "points: "
                    + " · ".join(
                        f"{i + 1} ({u:.1f}, {v:.1f})"
                        + ("" if win.contains(u, v) else " outside this window")
                        for i, (u, v) in enumerate(pts)
                    )
                )
            if tps:
                if calib is None:
                    lines.append(f"torso points: not drawn ({why_uncal})")
                else:
                    parts = []
                    for i, ((x, y, z), (u, v, ok)) in enumerate(zip(tps, projected)):
                        head = f"T{i + 1} [{x:.3f}, {y:.3f}, {z:.3f}] m"
                        if not ok:
                            parts.append(f"{head}: not in this camera's view")
                        elif not (-0.5 <= u <= fw - 0.5 and -0.5 <= v <= fh - 0.5):
                            parts.append(f"{head} -> ({u:.1f}, {v:.1f}), outside the frame")
                        else:
                            out = "" if win.contains(u, v) else ", outside this window"
                            parts.append(f"{head} -> ({u:.1f}, {v:.1f}){out}")
                    lines.append("torso points: " + " · ".join(parts))
            if grip is not None:
                if gm is not None:
                    lines.append(
                        hv.gripper_words(gm, grip["what"], win, fw, fh, grip["width_note"])
                    )
                else:
                    lines.append(f"gripper overlay refused: {grip_why}")
            lines.append(img_txt)
            if sink is not None:
                lines.append(f"saved: {saved_at} ({', '.join(saved)})")
            if len(pins.runs_of(pin.seq)) > 1:
                # said now, not at the pointing: a look that drew a number the camera's previous
                # run left pinned would otherwise cost the agent a refused call (frame=N alone
                # never settles for the newer of the two)
                lines.append(
                    f"pinned: frame {pin.seq}, but a frame from before the camera restarted is "
                    f"pinned as frame {pin.seq} too, so frame={pin.seq} names two pictures and "
                    "is refused; look again and use that look's frame number"
                )
            else:
                lines.append(
                    f"pinned: frame {pin.seq}; point_to_3d(frame={pin.seq}, ...) measures in "
                    f"exactly this frame. Your last {pins.max_pins} looks stay pinned, "
                    f"{pins.ttl_s / 60.0:g} min each"
                )

            self._emit(
                "device_result",
                tool="head_look",
                ok=True,
                frame=pin.seq,
                run=pin.run,
                crop=None if crop is None else [float(crop[0]), float(crop[1])],
                zoom=win.s,
                depth=pin.depth is not None,
                calibrated=calib is not None,
                attached=attached,
                pins=len(pins),
                # only when asked: a plain look's event carries no gripper block
                **(
                    {}
                    if grip is None
                    else {
                        "gripper": {
                            "mode": mode,
                            "side": side,
                            "drawn": gm is not None,
                            "grip": None if gm is None else gm["grip"],
                            "width_mm": None if gm is None else gm["width_mm"],
                            "waist_moved_deg": None if gm is None else gm["waist_moved_deg"],
                            "refused": None if gm is not None else grip_why[:200],
                        }
                    }
                ),
            )
            if fresh:
                # the frame the agent saw, byte for byte, into the deck's gallery and the bag
                # ('frame', not 'seq': the events lane stamps its own seq on every event)
                jpeg = pin.jpeg
                art = {
                    "tool": "head_look",
                    "path": f"head/{pin.seq}.jpg",
                    "bytes": len(jpeg),
                    "sha256": hashlib.sha256(jpeg).hexdigest(),
                    "mime": "image/jpeg",
                    "frame": pin.seq,
                    "run": pin.run,
                    "t_cap": pin.t_cap,
                    "kind_of": "read",
                }
                if len(jpeg) <= HEAD_ARTIFACT_INLINE_MAX:
                    art["inline_b64"] = base64.b64encode(jpeg).decode()
                else:
                    art["inline_dropped"] = True
                self._emit("artifact", **art)
            return "\n".join(lines)
        finally:
            if sink is not None:
                sink.close()

    async def point_to_3d(
        self,
        frame: int,
        u: float | None = None,
        v: float | None = None,
        box: list | None = None,
        counter_height_m: float | None = None,
        picture: bool = True,
    ) -> str:
        """Where a pixel of a head-camera frame you looked at is, in your TORSO frame.

        frame: the frame number a look reported (head_look pins it, with your joints and IMU at
        its capture time). Give EITHER the pixel as u, v OR box=[u0, v0, u1, v1] around an
        object's FRONT FACE: u0 and u1 where its bottom edge ends left and right, v1 the row of
        that bottom edge (where it stands), v0 the row of its top front edge. Full-frame camera
        pixels, read off the rulers as they are.

        The answer is in torso_link (x forward, y left, z up of your chest), the frame a grasp
        target takes, with nothing to convert, together with its 1-sigma per torso axis and the
        method, tried in this order:
          stereo: the median depth of a small window at the pixel (the middle 40 % of a box),
            when at least 40 % of that window has depth (the oak_stereo unit must be running);
          plane:stereo: where the object's own depth has holes (shiny or crinkled film, glass),
            the counter plane fitted to the depth in a band under it, the object standing on it;
          plane:given: without usable depth, the counter at counter_height_m (metres above the
            floor you stand on), known to about 2 cm.
        A box on a plane answers the middle of its front face; a single pixel on a plane answers
        where its ray meets the counter, which is right only for a pixel ON the counter.

        It refuses, and says what it needs, when the frame is not calibrated, not pinned
        (expired, dropped, or from before the camera restarted), its number names two pinned
        frames (the camera restarted between them), has no body sample, has no fresh body
        sample now (by its capture time: none, over 2 s old, or stamped in the future), or when
        your body moved since the frame (the pelvis more than 1°, the waist more than 0.01 rad,
        the odometry more than 1 cm; the answer says when there was no odometry to compare): then
        look again and point in the new frame.

        Also returned: how full the depth window was and its spread (a window across the edge of
        two surfaces is flagged MIXED), the range from the camera, how far off the lens axis the
        pixel is, the same point in your BODY frame at the frame's joints (for scene boxes only),
        a box's width, height and front-face normal, and whether 2-sigma along the least sure
        direction is within the 2 cm grasp budget (reported, never refused): never within for a
        MIXED window, and unknown when the depth frame did not carry what its stereo noise is
        computed from. picture=True
        attaches the frame at zoom 2 with the depth window and the point projected back into
        it."""
        import asyncio
        from pathlib import Path as _P

        import numpy as np

        from capra.device import head_view as hv
        from capra.sensors import head_oak_calib as hoc
        from capra.sensors import oak_geometry as og

        def refuse(why: str) -> str:
            self._emit("device_result", tool="point_to_3d", ok=False, refused=why[:200])
            return f"REFUSED: {why}"

        tap = getattr(self, "tap", None)
        if tap is None:
            return refuse("this device server taps no sensor wires, so it has no head camera")
        try:
            kind, target = _p3d_target(u, v, box)
            counter_h = _p3d_counter(counter_height_m)
        except ValueError as exc:
            return refuse(str(exc))
        calib_path = getattr(self, "head_calib_path", "")
        # 1. a calibration at all, first: an uncalibrated robot answers alike whatever frame is
        # named (a first load inverts the lens over the whole frame, ~30 ms: off the loop)
        calib, why = await asyncio.to_thread(hoc.load_head_calib, calib_path)
        if calib is None:
            return refuse(why)
        # 2. the pinned frame, in the camera's current run, and the only one of its number
        pin, why = self._head_pin(tap, frame)
        if pin is None:
            return refuse(why)
        # 1b. the calibration was solved in THAT frame's image: only the pin says which image. Off
        # the loop: a reinstall since step 1 reloads, and the lens check costs ~30 ms
        calib, why = await asyncio.to_thread(hv.load_calib_for, pin.meta, calib_path)
        if calib is None:
            return refuse(why)
        W, H = calib.width, calib.height
        for cu, cv in [target] if kind == "point" else [target[:2], target[2:]]:
            if not (-0.5 <= cu <= W - 0.5 and -0.5 <= cv <= H - 0.5):
                return refuse(
                    f"({cu:g}, {cv:g}) is outside the {W}x{H} frame: give full-frame camera "
                    "pixels, read off the rulers as they are"
                )
        # 3-4. the body sample of the frame's capture time against the newest one (fresh by its
        # capture time): the frame's pixels mean what they meant only while the torso stays put.
        # Both by their capture times alone: never by when a sample arrived, and a sample stamped
        # in the future never passes as fresh. A look pins only a sample found by its capture
        # time (WireTap.nearest), so a pinned one without it is no sample of the frame's time
        then = pin.body if _p3d_stamp(pin.body) is not None else None
        body_now, now_why = _p3d_body_now(tap)
        why = now_why if then is not None and now_why else hv.body_moved(then, body_now)
        if why:
            return refuse(why)
        odom_note = hv.odometry_not_compared(then, body_now)
        # the frame's depth: pinned with it, or arrived since
        dep = pin.depth or tap.by_seq("oak_depth", pin.seq, run=pin.run)
        depth, depth_why, depth_fix = None, "", "ask the person to check the oak_stereo unit"
        if dep is None:
            depth_why = f"frame {pin.seq} has no depth"
            if pin.meta.get("depth") is True:
                # the stereo unit sent it this frame's depth, and it never arrived: the unit is up,
                # so asking the person to start it would cost a round trip for nothing
                depth_fix = "look again (the stereo unit is running; this frame's depth was lost)"
            else:
                depth_fix = "ask the person to start the oak_stereo unit, then look again"
        else:
            depth = _head_depth_arrays(dep[0], dep[1]) if isinstance(dep[0], dict) else None
            if depth is None:
                depth_why = f"frame {pin.seq}'s depth frame is malformed"
            elif depth["geometry"] == "unknown":
                # never guessed raw or pinhole: a guess puts the pixel on the wrong
                # depth pixel, near an edge on the wrong surface
                depth_why = (
                    f"frame {pin.seq}'s depth does not say which lens it is aligned to (geometry "
                    "unknown), and a pixel is never matched to depth by a guess"
                )
                depth = None
        model = _P(self.robot_model)
        if not model.is_absolute():
            model = _P(__file__).resolve().parents[2] / model
        try:
            res = await asyncio.to_thread(
                _p3d_compute,
                calib,
                kind,
                target,
                depth,
                depth_why,
                depth_fix,
                counter_h,
                _p3d_q17(pin.body),
                model,
                pin.body.get("quat_wxyz"),
            )
        except Exception as exc:  # noqa: BLE001 — a failed measurement is a refusal, not a crash
            return refuse(
                f"frame {pin.seq}: the point could not be computed ({type(exc).__name__}: "
                f"{str(exc)[:120]}); look again"
            )
        if "refused" in res:
            return refuse(res["refused"])

        # ---- the text
        method, win, plane, face = res["method"], res["win"], res["plane"], res["face"]
        p_t, sig = res["p_t"], res["sigma"]
        if kind == "point":
            what = f"pixel ({target[0]:.1f}, {target[1]:.1f})"
        else:
            what = "box [{:.0f}, {:.0f}, {:.0f}, {:.0f}]".format(*target)
        lines = [f"point_to_3d: frame {pin.seq} (run {pin.run}), {what}: method {method}"]
        grav = (
            "" if res["sigma_up"] is None else f" ({res['sigma_up'] * 1000:.1f} mm along gravity)"
        )
        no_noise = res["noise_missing"]
        lines.append(
            f"torso [{p_t[0]:.4f}, {p_t[1]:.4f}, {p_t[2]:.4f}] m, 1-sigma "
            f"[{sig[0] * 1000:.1f}, {sig[1] * 1000:.1f}, {sig[2] * 1000:.1f}] mm per torso "
            f"axis{grav}" + (", without the stereo noise term (below)" if no_noise else "")
        )
        # the verdict: never "within" for a MIXED window, whatever its sigma, and never "within"
        # with a term of the sigma missing: unknown then, unless the sigma without it is already
        # past the budget (the missing term only adds)
        budget = f"the {P3D_BUDGET_M * 100:g} cm grasp budget"
        worst = f"2-sigma along its least sure direction is {res['worst_2s'] * 1000:.1f} mm"
        if res["mixed"]:
            within = False
            verdict = (
                f"NOT within {budget}: the depth window straddles two surfaces (MIXED, below), so "
                f"which one the point is on is unknown; {worst}, the surfaces' spread counted"
            )
        elif res["worst_2s"] > P3D_BUDGET_M:
            within = False
            verdict = f"NOT within {budget}: {worst}" + (
                " even without the stereo noise term" if no_noise else ""
            )
        elif no_noise:
            within = None
            verdict = (
                f"whether it is within {budget} is unknown: {worst} without the stereo noise "
                "term, which would add to it"
            )
        else:
            within = True
            verdict = f"within {budget}: {worst}"
        lines.append(verdict)
        if method == "stereo":
            about = " about its front face" if win.get("about_face") else ""
            txt = (
                f"depth: {win['n']} window pixels with depth ({win['valid_frac']:.0%}), spread"
                f"{about} {win['spread_m'] * 1000:.1f} mm"
            )
            if win["mixed"]:
                txt += (
                    f"; MIXED: the window straddles two surfaces (spread above "
                    f"{og.MIXED_SPREAD_M * 1000:g} mm), so the point may lie on either; "
                    + (
                        "point a few pixels inside the object"
                        if kind == "point"
                        else "draw the box tighter, around the object's front face alone, or "
                        "point a few pixels inside the object"
                    )
                )
            if win.get("about_face"):
                txt += (
                    f"; the point is the middle of that face, {face['height_m']:.3f} m from the "
                    "box's bottom row up to its top row"
                )
        elif method == "plane:stereo":
            txt = (
                f"depth: {plane['instead_of']}; the counter plane stands in, fitted to "
                f"{plane['n_points']} depth pixels in the band under it ({plane['inlier_frac']:.0%}"
                f" on the plane, {plane['tilt_deg']:.1f}° from level)"
            )
        else:
            txt = (
                f"depth: {plane['instead_of']}; the counter at counter_height_m {counter_h:.3f} m "
                f"stands in, known to about {P3D_STANCE_SIGMA_M * 100:g} cm (the model's "
                "straight-legged stance)"
            )
        lines.append(txt)
        if method != "stereo":
            if kind == "point":
                lines.append(
                    "the point is where this pixel's ray meets the counter: right only for a pixel "
                    "ON the counter; for an object standing on it, give its box"
                )
            else:
                lines.append(
                    f"the point is the middle of the front face of an object {face['height_m']:.3f}"
                    " m tall, standing where the box's bottom row meets the counter"
                )
            if plane.get("grazing_deg") is not None and plane["grazing_deg"] < 15.0:
                lines.append(
                    f"the ray meets the counter at a grazing {plane['grazing_deg']:.0f}°: a small "
                    "error in the plane moves the point far along it (counted in the sigma)"
                )
        ax = (
            f"range {res['range_m']:.3f} m from the camera, {res['off_axis_deg']:.1f}° off the "
            "lens axis"
        )
        if res["off_axis_deg"] > P3D_EDGE_DEG:
            ax += (
                "; at the edge of the lens, where the camera model extrapolates: the point may be "
                "worse than its sigma says"
            )
        lines.append(ax)
        body = res["body"]
        if body is not None:
            lines.append(
                f"body frame [{body[0]:.4f}, {body[1]:.4f}, {body[2]:.4f}] m, at this frame's "
                "joints: for scene boxes only (a grasp target stays in the torso frame)"
            )
        else:
            lines.append(f"body frame: not computed ({res['tf_why'][:160]})")
        if odom_note:
            lines.append(odom_note)
        if kind == "box":
            w_m, h_m = face["width_m"], face["height_m"]
            size = (f"{w_m:.3f} m wide" if math.isfinite(w_m) else "width not measured") + (
                f", {h_m:.3f} m tall" if math.isfinite(h_m) else ", height not measured"
            )
            if face["normal_c"] is not None:
                nt = res["R_tc"] @ face["normal_c"]
                lines.append(
                    f"box: {size}; front face normal [{nt[0]:.2f}, {nt[1]:.2f}, {nt[2]:.2f}] in "
                    "the torso frame (toward you)"
                )
            elif method == "stereo":
                lines.append(
                    f"box: {size}; its front face normal was not measured (too few depth "
                    "points on it)"
                )
            else:
                lines.append(
                    f"box: {size} (the width along the counter); its front face is taken as "
                    "upright (no depth on it to measure its normal)"
                )
        lines += res["notes"]

        # ---- the picture: the frame at zoom 2 on the target (a box: zoomed out until it fits),
        # what was sampled, and the point projected back
        if picture:
            if kind == "point":
                win_pic = hv.window(target, P3D_PICTURE_ZOOM, W, H)
            else:
                bw, bh = target[2] - target[0], target[3] - target[1]
                fit = min(P3D_PICTURE_ZOOM, 0.8 * hv.DISPLAY_W / bw, 0.8 * hv.DISPLAY_H / bh)
                win_pic = hv.window(
                    ((target[0] + target[2]) / 2.0, (target[1] + target[3]) / 2.0), fit, W, H
                )

            def _draw():
                marks = [
                    {"u": target[0], "v": target[1], "label": "P"}
                    if kind == "point"
                    else {"box": list(target), "label": "box"}
                ]
                region, name = None, ""
                if method == "stereo" and win.get("window") is not None:
                    wu0, wv0, wu1, wv1 = win["window"]
                    rim = [[wu0 - 0.5, wv0 - 0.5], [wu1 + 0.5, wv0 - 0.5]]
                    rim += [[wu0 - 0.5, wv1 + 0.5], [wu1 + 0.5, wv1 + 0.5]]
                    back = og.project(
                        og.pixel_ray(rim, depth["K"], depth["dist"]), calib.K, calib.dist
                    )[0]
                    if np.isfinite(back).all():
                        region = [*back.min(axis=0).tolist(), *back.max(axis=0).tolist()]
                        name = "depth window"
                elif method == "plane:stereo":
                    region, name = list(plane["band"]), "counter band"
                if region is not None:
                    marks.append({"box": region, "label": name, "color": P3D_WINDOW_MARK})
                uv, ok = calib.project_torso([p_t])
                if ok[0]:
                    marks.append({"u": uv[0, 0], "v": uv[0, 1], "label": "3D", "color": TORSO_MARK})
                title = f"frame {pin.seq} · point_to_3d {method} · rulers: camera pixels"
                return hv.render(pin.jpeg, win_pic, marks, title)

            try:
                png = await asyncio.to_thread(_draw)
            except Exception as exc:  # noqa: BLE001 — the answer stands without its picture
                lines.append(f"picture not made ({type(exc).__name__}: {str(exc)[:120]})")
            else:
                before = len(self._attach_slot())
                spent = getattr(self, "_images_sent", 0)
                self._attach(png, f"point_to_3d:{pin.seq}", fmt="png")
                if len(self._attach_slot()) > before:
                    lines.append(
                        f"picture attached ({hv.DISPLAY_W}x{hv.DISPLAY_H}): frame {pin.seq} at "
                        f"zoom {win_pic.s:.2g}, your {kind} (P or box), what was sampled "
                        "(depth window or counter band) and the point projected back (3D)"
                    )
                elif spent >= self.IMAGE_BUDGET:
                    lines.append(
                        f"picture NOT attached: this device server's image budget is spent "
                        f"({spent}/{self.IMAGE_BUDGET}); the answer above stands without it"
                    )
                else:
                    lines.append("picture NOT attached: it could not be encoded")

        def r5(a):
            return None if a is None else [round(float(x), 5) for x in a]

        spread = math.nan if win is None else float(win["spread_m"])
        self._emit(
            "device_result",
            tool="point_to_3d",
            ok=True,
            frame=pin.seq,
            run=pin.run,
            method=method,
            torso=r5(p_t),
            sigma=r5(sig),
            sigma_up=None if res["sigma_up"] is None else round(res["sigma_up"], 5),
            valid=None if win is None else round(float(win["valid_frac"]), 3),
            spread_mm=round(spread * 1000, 2) if math.isfinite(spread) else None,
            mixed=res["mixed"],
            within_budget=within,  # None: unknown (a term of the sigma is missing)
            body=r5(body),
        )
        return "\n".join(lines)

    async def pano(self, max_w: int = 1024) -> str:
        r = await self.main.acall("pano", {"max_w": int(max_w)}, rcv_ms=20000)
        self._emit("device_result", tool="pano", ok=r.get("status") == "ok")
        if r.get("status") != "ok":
            return f"ERROR: {r.get('message')}"
        import base64 as _b64

        self._attach(_b64.b64decode(r["jpeg_b64"]), "pano")
        return (
            f"pano {r.get('w')}x{r.get('h')} (frame {r.get('frame_id')}, "
            f"age {r.get('age_s')}s; ticks F/R/B/L)" + await self._decorations()
        )

    # ---- state / comms --------------------------------------------------------

    async def state(self) -> str:
        r = await self.probe.acall("get_state", {}, rcv_ms=2500)
        self._emit("device_result", tool="state", ok=r.get("status") != "error")
        if r.get("status") == "error":
            return f"ERROR: {r.get('message')}"
        mp = r.get("map_pose")
        pos = (
            f"map ({mp['position'][0]}, {mp['position'][1]}) hdg {mp['heading_deg']}°"
            if mp
            else "map pose: none (SLAM stale)"
        )
        soc = r.get("soc")
        return (
            f"{pos} · walked {r.get('path_length')} m · "
            f"armed={r.get('armed')} job={r.get('job_active')} · "
            f"soc={soc if soc is not None else '?'}%"
            + (
                " · BATTERY FLOOR (motion refused — human swaps the pack)"
                if r.get("battery_floor")
                else ""
            )
            + f" · guard={'on' if r.get('guard_enabled') else 'observe-only'}"
            + f" · last: {str(r.get('last_result'))[:120]}"
            # the jaws, where the drive serves a gripper: its snapshot as the facade passes it
            # through — a drive without grippers reports none, and the line then carries no jaws
            + _grip_state_line(r.get("grippers"))
            # state() is the tool the failure paths explicitly send the
            # agent to ("check state()"), so it carries the decorations:
            # without them the one place a confused agent is told to look
            # would be a place the HALTED announcement could never appear
            + await self._decorations()
        )

    #: speech is ~14 chars/second aloud; the relay blocks until the
    #: utterance finishes, so the deadline must follow the TEXT
    SAY_CHARS_PER_S = 14.0
    SAY_MAX_CHARS = 300
    SAY_TAIL_S = 1.0  # silence kept after the estimated end of the utterance

    async def say(self, text: str) -> str:
        """Speak. The deadline scales with the text, and a truncation is
        REPORTED — a ~330-char line blocked past the fixed
        12 s deadline and came back as 'Resource temporarily unavailable',
        an IPC error for what was really 'you asked for a long utterance'.
        The agent spent a turn testing whether its socket was broken."""
        import asyncio

        raw = str(text)
        spoken = raw[: self.SAY_MAX_CHARS]
        budget = int(len(spoken) / self.SAY_CHARS_PER_S * 1000) + 8000
        # The drive answers when playback has STARTED, not when it has ended, so a second say (or
        # any next action) would step on the first while the person is still listening. One
        # utterance at a time, and the tool returns only after the estimated speaking time has
        # passed.
        lock = getattr(self, "_say_lock", None)
        if lock is None:
            lock = self._say_lock = asyncio.Lock()
        async with lock:
            t0 = asyncio.get_event_loop().time()
            r = await self.main.acall("say", {"text": spoken}, rcv_ms=budget)
            ok = r.get("status") == "ok"
            if ok:
                speak_s = len(spoken) / self.SAY_CHARS_PER_S + self.SAY_TAIL_S
                await asyncio.sleep(max(0.0, speak_s - (asyncio.get_event_loop().time() - t0)))
        self._emit(
            "device_result", tool="say", ok=ok, chars=len(spoken), truncated=len(raw) > len(spoken)
        )
        if not ok:
            return (
                f"ERROR: {r.get('message')} (spoke {len(spoken)} chars, "
                f"waited {budget / 1000:.0f}s — if this is a timeout, "
                "say it in shorter pieces)"
            )
        if len(raw) > len(spoken):
            return (
                f"said the first {len(spoken)} of {len(raw)} chars — "
                "the rest was NOT spoken; say it in shorter pieces"
            )
        return f"said ({len(spoken) / self.SAY_CHARS_PER_S + self.SAY_TAIL_S:.1f} s)"

    async def listen(self, seconds: float = 6) -> str:
        """Start listening and poll for the result — the facade relay is
        asynchronous so that a recording never makes HALT unavailable."""
        import asyncio

        secs = max(2.0, min(15.0, float(seconds)))
        r = await self.main.acall("listen", {"seconds": secs}, rcv_ms=4000)
        if r.get("status") != "ok":
            self._emit("device_result", tool="listen", ok=False)
            return f"ERROR: {r.get('message')}"
        deadline = asyncio.get_event_loop().time() + secs + 20
        while asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(1.0)
            g = await self.main.acall("listen_result", {}, rcv_ms=4000)
            if g.get("status") == "ok" and not g.get("listening"):
                self._emit("device_result", tool="listen", ok=True)
                return f"heard: {g.get('text') or '(nothing)'}"  # mic_capture's key is `text`
            if g.get("status") == "error":
                self._emit("device_result", tool="listen", ok=False)
                return f"ERROR: {g.get('message')}"
        self._emit("device_result", tool="listen", ok=False)
        return "ERROR: listen did not finish in time"

    # ---- locomotion (proposals only — the device layer never GOes) ------------

    async def _propose_and_wait(
        self,
        action: str,
        params: dict,
        tool: str,
        wait_s: float = 300.0,
        resolved: dict | None = None,
    ) -> str:
        """Propose on the read-only probe port, then poll the proposal record
        to its outcome: it waits on the person's GO or DENY on the deck.
        `resolved` (the caller's own dict) receives how it resolved: {"t",
        "state", "t_resp"} — t_resp is when the card was answered, on the
        facade's clock, the body wire's too — and, for a chain's
        card, "stages" (each stage's fate and t_resp), "stage"
        (the one the card ended on) and "outcome". The caller's, not the
        toolbox's: calls run concurrently, and a shared slot would be
        cleared by another proposal while this one awaits its
        decorations."""
        import asyncio

        r = await self.probe.acall(action, params, rcv_ms=30000)
        self._emit(
            "device_result", tool=tool, ok=True, result=str(r.get("result", r.get("status")))[:40]
        )
        if r.get("result") in ("reselect", "arrived_already"):
            return f"{r.get('result').upper()}: {r.get('reason')}"
        if r.get("result") == "pending":
            return f"PENDING: {r.get('reason')}"
        if r.get("result") != "proposed":
            return f"{r.get('status', 'error')}: {r.get('message') or r.get('reason')}"
        t_prop = None
        misses = 0
        loop = asyncio.get_event_loop()
        # TWO clocks: `wait_s` is how long the card may sit UNANSWERED on the deck;
        # PROPOSAL_HARD_CAP_S bounds the whole call. A walk that the person approved keeps this
        # call open until it ends — the tool's return IS the agent's outcome channel, and a
        # "STILL RUNNING" while the robot walks sends the agent polling state() and reading
        # platform code to learn what happened to its own request.
        # A leg card (leg_pending) is the walk's own pause, not silence: the facade times it out.
        # A stage card (stage_pending) is the chain's: the arm's keep bounds it, and the
        # facade denies the card itself when the keep ends.
        answer_deadline = loop.time() + wait_s
        hard_deadline = loop.time() + self.PROPOSAL_HARD_CAP_S
        while loop.time() < hard_deadline:
            await asyncio.sleep(1.0)
            pr = await self.probe.acall("pixel_proposal", {}, rcv_ms=2500)
            p = pr.get("proposal") or {}
            # A FAILED POLL IS NOT EVIDENCE OF ANYTHING. Read as "the
            # timestamp changed", a transient error (empty proposal,
            # t=None) would report SUPERSEDED while the robot is still
            # walking — and if the FIRST poll failed, t_prop would latch
            # None and every later poll would look superseded. Errors are
            # retried; only a genuinely different, non-null timestamp
            # seen twice means someone took the slot.
            if pr.get("status") == "error" or not p.get("t"):
                misses += 1
                if misses >= 8:
                    return (
                        "LOST CONTACT with the proposal record for ~8 s "
                        f"— check state(); the walk may still be running "
                        f"({pr.get('message', 'no proposal')})"
                    )
                continue
            misses = 0
            if t_prop is None:
                t_prop = p.get("t")
            elif p.get("t") != t_prop:
                return "SUPERSEDED: a newer command took the proposal slot"
            st = p.get("state")
            pending = p.get("leg_pending") or p.get("stage_pending")
            if st == "proposed" and not pending and loop.time() > answer_deadline:
                return (
                    f"NO ANSWER after {wait_s:.0f}s — the card is still on the deck; nobody has "
                    "pressed GO or DENY. Ask the person (say), wait and check state(), or halt()"
                )
            if st in ("denied", "done_arrived", "done_stopped") and resolved is not None:
                resolved.update({"t": t_prop, "state": st, "t_resp": p.get("t_resp")})
                if "stages" in p:
                    # a chain's card: which stages played and how, the stage the card
                    # ended on, the chain's outcome — the tool reports them stage by stage
                    resolved.update(
                        {
                            "stages": p.get("stages"),
                            "stage": p.get("stage"),
                            "outcome": p.get("outcome"),
                        }
                    )
            if st == "denied":
                why = p.get("deny_reason") or "operator DECLINED"
                # WHO resolved it: the deck's record of each card's answer
                self._emit(
                    "proposal_resolved",
                    tool=tool,
                    verdict="denied",
                    by=str(p.get("denied_by") or "human"),
                    reason=why[:120],
                )
                return f"DENIED: {why}"
            if st in ("done_arrived", "done_stopped"):
                face = "ARRIVED" if st == "done_arrived" else "ENDED EARLY"
                self._emit(
                    "proposal_resolved",
                    tool=tool,
                    verdict="go",
                    by=str(p.get("approved_by") or "human"),
                    outcome=st,
                )
                return f"{face}: {p.get('outcome') or ''}" + await self._decorations()
        return (
            f"STILL RUNNING after {self.PROPOSAL_HARD_CAP_S:.0f}s — check state(), or halt() to "
            "stop it"
        )

    #: the whole of one motion call, approved walk included: a 12 m goal is six 2 m cards, each
    #: waiting on a person, so minutes are normal; half an hour is not
    PROPOSAL_HARD_CAP_S = 1800.0

    #: attached images are resized to this width — ~700-900 tokens per
    #: image at Claude vision rates; 4 cardinals ~= 3-4k tokens per look
    ATTACH_MAX_W = 768
    #: images per TASK (reset when the harness posts its task_start note): an agent looking
    #: every turn burns ~4k image tokens per turn, without end. Past this, tools still work and
    #: still describe what they saw —
    #: they just stop attaching, and SAY so, instead of leaving the agent wondering why it went
    #: blind.
    IMAGE_BUDGET = 120

    def _reset_image_budget(self) -> None:
        """A new task gets a fresh image budget (the note lane calls this on task_start)."""
        self._images_sent = 0

    def _attach_slot(self):
        """The staging list for the CALL IN FLIGHT.

        Shared instance state popped at COMPLETION would let concurrent
        tool calls steal each other's images, and a mid-tool exception
        would leak them onto the next reply. A contextvar gives each call
        its own slot with no plumbing through every signature, and an
        exception simply drops that slot."""
        slot = _CALL_IMAGES.get(None)
        if slot is None:
            slot = []
            _CALL_IMAGES.set(slot)
        return slot

    def _attach(self, data: bytes, label: str, fmt: str = "jpeg") -> None:
        """Stage one image for the CURRENT tool reply. Never raises — a
        failed thumbnail must not break the tool it rides on."""
        self._images_sent = getattr(self, "_images_sent", 0)
        if self._images_sent >= self.IMAGE_BUDGET:
            return
        self._images_sent += 1
        try:
            import io

            from PIL import Image

            img = Image.open(io.BytesIO(data))
            if img.width > self.ATTACH_MAX_W:
                img = img.resize(
                    (self.ATTACH_MAX_W, int(img.height * self.ATTACH_MAX_W / img.width))
                )
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=80)
            # the format is what we ACTUALLY encoded, not what the
            # caller asked for: _attach always re-encodes to JPEG, so a
            # caller's fmt="png" would produce an image/png MCP block over
            # JPEG bytes — which the API rejects, erroring the agent's
            # whole turn every time it looks
            self._attach_slot().append({"format": "jpeg", "label": label, "data": buf.getvalue()})
        except Exception as exc:  # noqa: BLE001
            self._emit("device_result", tool="_attach", ok=False, error=str(exc)[:80])

    def take_attachments(self) -> list[dict]:
        """Pop the images staged by THIS call (contextvar-scoped)."""
        out = list(_CALL_IMAGES.get(None) or [])
        # back to None, not to a REUSED empty list: _attach_slot() would
        # otherwise keep appending to the same object, so a later call in
        # the same context would inherit the earlier one's slot
        _CALL_IMAGES.set(None)
        return out

    def _phase_block(self) -> str | None:
        if self.phase == "reflection":
            return (
                "REFUSED: reflection phase — motion disabled. Write "
                "your notes; motion returns with the next mission."
            )
        return None

    async def goto(
        self,
        x: float,
        y: float,
        arrival_m: float | None = None,
        timeout_s: float | None = None,
        summary: str = "",
    ) -> str:
        """Continuous walk to a MAP-frame goal (the campaign pipeline).

        The two EFFORT knobs are yours to set; their safety bounds are
        not: arrival_m may loosen how close counts as arrived (floor
        0.35 m — useful in narrow aisles where the last half-metre is
        the wall), timeout_s may shorten how long the walk keeps trying
        (ceiling is the platform's). Out-of-range values are CLAMPED
        facade-side and the granted values ride the proposal, so what
        the approver sees is what runs.
        summary: one sentence for the person's card — where you are going and why. Write it here
        instead of saying it aloud; the card and the deck show it."""
        gate = self._phase_block()
        if gate:
            return gate
        params: dict = {"x": float(x), "y": float(y)}
        if arrival_m is not None:
            params["arrival_m"] = float(arrival_m)
        if summary:
            params["summary"] = str(summary)[:160]
        if timeout_s is not None:
            params["timeout_s"] = float(timeout_s)
        return await self._propose_and_wait("nav_campaign", params, "goto", wait_s=600.0)

    async def walk(
        self,
        waypoints: list,
        arrival_m: float | None = None,
        timeout_s: float | None = None,
        summary: str = "",
    ) -> str:
        """Propose a walk along YOUR OWN line (coding-agent): the corridor is yours; the
        checks, the legs and the walking are the platform's — the same campaign goto uses.

        waypoints: 2 to 12 [x, y] points in the map frame (the frame state(), goto and observe's
        points.npz speak: x forward at boot, y to the RIGHT), 0.3 to 6 m apart, 12 m in all; the
        first within 1.5 m of where you stand, the last is the goal. The platform densifies the
        line, checks every 0.6 m of it against the lidar map — a point closer than the robot's
        radius (0.35 m) to a known obstacle REFUSES the proposal and names your segment — cuts it
        into legs of up to 2 m, and walks each leg through the same local planner and safety
        checks as goto. Every leg after the first is its own card, and the person sees your line
        drawn on the card's preview before pressing GO. Use walk when you can see the path and the
        map planner cannot know it — the side of a partition you want, a person to approach from
        the front, glass the lidar does not return; use goto when any route to the point will do.
        summary: one sentence for the card. Returns like goto: how far it walked and how it
        ended."""
        gate = self._phase_block()
        if gate:
            return gate
        try:
            wps = [[float(q[0]), float(q[1])] for q in list(waypoints or [])]
        except (TypeError, ValueError, IndexError):
            return "REFUSED: waypoints must be a list of [x, y] pairs in the map frame"
        if not 2 <= len(wps) <= 12:
            return f"REFUSED: give 2 to 12 waypoints (got {len(wps)})"
        params: dict = {"waypoints": wps}
        if arrival_m is not None:
            params["arrival_m"] = float(arrival_m)
        if timeout_s is not None:
            params["timeout_s"] = float(timeout_s)
        if summary:
            params["summary"] = str(summary)[:160]
        return await self._propose_and_wait("nav_campaign", params, "walk", wait_s=600.0)

    #: where the upper-body validator finds the robot model (set by build_toolbox from the config)
    robot_model: str = "backends/g1_mujoco/assets/menagerie/unitree_g1/g1_with_yam.xml"
    #: saved motions by name: the shipped library, then the agent's workspace
    motion_dirs: tuple = ("refs/robot/motions", "/srv/capra_agent/workspace/motions")
    #: lane tools (LANE_TOOLS) this box serves: upper_body, observe and walk, HEAD_TOOLS where an
    #: OAK wire is configured, GRIP_TOOLS where a gripper wire is and TWIN_TOOLS where a twin is
    #: (build_toolbox); empty on a box built by hand
    lanes: frozenset = frozenset()

    async def upper_body(
        self,
        trajectory: dict | None = None,
        hold: bool = False,
        summary: str = "",
        motion: str = "",
        scene: list | None = None,
        record_dir: str = "",
        grasp: dict | None = None,
        stages: list | None = None,
    ) -> str:
        """Propose an upper-body motion (coding-agent): one you designed, or a SAVED
        one replayed by name.

        motion="wave_right" replays a saved motion: the platform re-anchors it to your live joints,
        re-validates it and puts it on the person's card — no design loop needed. Saved motions:
        refs/robot/motions/ (shipped, validated and played on this robot) and <workspace>/motions/
        (your own — save one with capra.device.upper_body.save_motion after it played well). An
        unknown name lists what exists.

        trajectory = {"t": [s...], "q": [[17 targets]...]} in SONIC order (waist yaw/roll/pitch,
        then shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll/pitch/yaw — each left
        then right), or {"joints": [names], "t": [...], "q": [[...]...]} for a subset; joints you
        do not name keep their measured values. Row 0 must start where the arms ARE (a refusal
        tells you the pose). The platform checks the motion in the MuJoCo model — joint limits,
        speed, speed changes at rows, waist lean, self-collision with the hands — and REFUSES with
        the first violation; then it goes to the person's card like any motion. hold=True keeps
        the final pose through later walking (arms tucked through a door) until your next
        upper-body motion, a halt, or HALT; a held pose rides every walk, so it must end with the
        jaws no further ahead of your centre than the planner clears (tucked to the chest) —
        further is REFUSED before any card, saying how far ahead they end. summary: a few words
        for the person's card.

        scene: boxes YOU place around yourself, in the body frame (x forward, y left, z up from
        the floor — also when you planned the hands in the torso frame): [{"name": "door_panel",
        "center": [x, y, z], "size": [lx, ly, lz], "yaw_deg": 0, "touch": false}, ...]. The
        platform checks the motion against them on the same samples as the self-collision:
        entering one REFUSES (the link, the object, the time); an object with touch=true is one you
        mean to meet (a lever) — the result and the card say when the hand reaches it and how close
        the rest came. record_dir: a directory inside your scratch; the play is written there as
        JSON — t on the command's clock, the measured and the commanded joints at every sample,
        both wrists, and the STALL if the joints stopped following a command that kept moving (a
        contact, a limit, or compliance).

        grasp={"side": "right", "target": [x, y, z], "frame": N}: the point you mean to hold
        between the jaws, in your TORSO frame as point_to_3d answers it, and the head-camera frame
        you measured it in (optional; with it, the motion is refused when your body moved since
        that frame, as point_to_3d refuses, and the target is read at that frame's joints). The
        card's summary then BEGINS with where the grip lands at the motion's end against the
        target, split along the fingers (+ when the target lies beyond the grip), along the jaw
        and across both, and whether the jaws straddle it: along the fingers between the jaws'
        base and the finger ends, along the jaw inside the fully open jaws with a centimetre to
        spare each side, across both within the jaws' half-thickness (the gripper's jaws box and
        open_gap_m in refs/robot/gripper_yam.json). With the head camera's calibration installed
        and its camera unit running, the person's card also shows the live head-camera picture
        with the target and the jaws where the motion ends drawn over it (as wide as the gripper
        reports; fully open and closed when it reports no width). Without, there is no picture and
        the line still goes on the card. The result repeats the line and says what the picture
        shows, or why there is none.

        The result reports where the arms LANDED: the measured pose farthest from the start
        against the commanded apex (wrist offset, excursion ratio, largest joint miss), whether
        they followed the command to the end or stalled and when — no need to run your own
        recorder. It also says where the grip SETTLED, in the torso frame, over the last 0.3 s of
        the pose the motion holds (against the commanded pose, in millimetres), or that it did
        not settle — to have a reach read, hold its goal pose ~1 s in the rows
        (trajectory_between(..., hold_s=1.0)); hold=True alone does not lengthen it.

        stages=[...] plays up to 6 stages as ONE chain with one card per stage, the way walk shows
        one card per leg: an arm stage {"name", "trajectory"} or {"name", "motion"} (each at most
        8 s; the first starts where the arms ARE, each later one where the previous arm stage
        ENDS, to 0.02 rad), or a gripper stage {"name": "close"|"open"|"release", "gripper":
        "right", "width_mm"?} (width_mm as a gripper card reads it: with open the width to move
        to, with close the width you expect the object to stop at). Between stages the arm KEEPS
        its final pose only while the next card waits — the card counts down — then it relaxes
        and the chain ends with the reason; think before you call, not between cards. DENY or
        HALT on any card ends the chain. hold applies to the LAST arm stage, and only when the
        chain ends on it: after a chain whose last stage is a gripper stage the arm relaxes (a
        held final pose is checked for its reach ahead of you the same way). The result reports
        each stage in order: an arm stage's play and landing, a gripper stage's
        HOLDING/EMPTY/FAULT with the width. grasp= is judged at the end of the arm stage before
        the first close (else the last arm stage) and its line goes first on THAT card. Give
        stages OR a trajectory/motion, not both. The twin rehearses one motion at a time: it
        takes no stages."""
        gate = self._phase_block()
        if gate:
            return gate
        from pathlib import Path as _P

        from capra.device import upper_body as _ub

        model = _P(self.robot_model)
        if not model.is_absolute():
            model = _P(__file__).resolve().parents[2] / model
        # Where the arms ARE: the measured joints from the body wire (SONIC's idle pose is not this
        # process's neutral: validating against the commanded default snaps both arms and the
        # waist at every onset). A held pose overrides (the drive commands it); the drive's
        # commanded pose is the last resort.
        q_now = None
        cur: dict = {}
        try:
            cur = await self.probe.acall("nav_upper_body_pose", {})
            held = cur.get("upper_body_hold") if cur.get("status") == "ok" else None
            if isinstance(held, list) and len(held) == 17:
                q_now = [float(v) for v in held]
            elif cur.get("status") == "ok":
                pose = cur.get("upper_body_pose")
                if isinstance(pose, list) and len(pose) == 17:
                    q_now = [float(v) for v in pose]
        except Exception:  # noqa: BLE001 — no drive: the validator falls back to neutral
            q_now = None
        measured = _ub.measured_upper_body(getattr(self, "tap", None))
        held_now = cur.get("upper_body_hold") if isinstance(cur, dict) else None
        if measured is not None and held_now is None:
            q_now = measured
        if (
            getattr(self, "tap", None) is not None
            and measured is None
            and not (isinstance(held_now, list) and len(held_now) == 17)
        ):
            # the body wire is configured but silent: nobody knows where the arms ARE, and the
            # drive's commanded default is not an answer (a saved motion anchored to NEUTRAL while
            # the arms sit at SONIC's idle snaps 0.55 rad at the shoulder yaw on the first frame).
            # Refuse; never guess.
            self._emit("device_result", tool="upper_body", ok=False, refused="no measured pose")
            return (
                "REFUSED: no fresh measured arm pose — the body wire (/raw/body) has no frame "
                "under 2 s old, so the motion cannot be anchored to where the arms are; check "
                "state() and the body wire, then retry"
            )
        refuse = self._upper_body_refused
        # the grasp is checked before anything is proposed, like the record's home below; with a
        # frame, the torso the target was measured in must still be the torso now, the rule
        # point_to_3d measured it under
        g_side, g_target, q_cap = None, None, None
        if grasp is not None:
            from capra.device import head_view as hv

            try:
                g_side, g_target, g_frame = _grasp_args(grasp)
            except ValueError as exc:
                return refuse(str(exc))
            tap0 = getattr(self, "tap", None)
            if g_frame is not None:
                if tap0 is None:
                    return refuse(
                        f"grasp's frame {g_frame} cannot be checked: this device server taps no "
                        "sensor wires; leave frame out"
                    )
                pin, why = self._head_pin(tap0, g_frame)
                if pin is None:
                    return refuse(f"grasp's frame: {why}")
                then = pin.body if _p3d_stamp(pin.body) is not None else None
                body_now, now_why = _p3d_body_now(tap0)
                why = now_why if then is not None and now_why else hv.body_moved(then, body_now)
                q_cap = _p3d_q17(pin.body)
                if not why and q_cap is None:
                    why = "its body sample carries no joints, so where your torso was is unknown"
                if why:
                    return refuse(f"grasp's frame {g_frame}: {why}")
        # the record's home is checked BEFORE anything is proposed: a typo must not cost the play
        rec_sink = None
        rec_path = None
        if record_dir:
            rec_sink, err = self._scratch_dir(record_dir, "record_dir")
            if rec_sink is None:
                return err
            rec_path = rec_sink.path / f"upper_body_{time.strftime('%H%M%S')}.json"
        run = {
            "model": model,
            "q_now": q_now,
            "measured": measured,
            "grasp": (g_side, g_target, q_cap) if g_side is not None else None,
            "rec_sink": rec_sink,
            "rec_path": rec_path,
        }
        try:
            if stages is not None:
                # a STAGE CHAIN: one card per stage, the arm kept between the cards
                if trajectory or motion:
                    return refuse("give stages OR a trajectory/motion, not both")
                return await self._upper_body_chain(stages, hold, summary, scene, **run)
            return await self._upper_body_one(trajectory, hold, summary, motion, scene, **run)
        finally:
            # closed on EVERY way out: a refusal after the sink opened — a saved motion's name,
            # a validation — would leak its fd
            if rec_sink is not None:
                rec_sink.close()

    def _upper_body_refused(self, why: str) -> str:
        """upper_body's refusal: on the record with its words, then 'REFUSED: …' for the agent."""
        self._emit("device_result", tool="upper_body", ok=False, refused=why[:200])
        return f"REFUSED: {why}"

    def _arm_sampler(self, tap) -> tuple:
        """(the task sampling the body — None without a tap — its samples, their stamps): the
        measured 17 joints while a card waits and the motion plays. The landing report needs the
        measured pose at the apex, not the drive's commanded final pose; the times make the
        timeline (onset, stall, the record). Each sample is a NEW body sample stamped
        with its capture time: one sample polled or republished twice would look like an arm
        standing still to the settled landing. The capture time is the Thor's clock,
        like the card's t_resp, so the GO bounds the samples the report reads. The caller cancels
        the task once the card resolved."""
        import asyncio

        from capra.device import upper_body as _ub

        samples: list = []
        stamps: list = []

        async def _sample() -> None:
            while True:
                got = _ub.measured_frame(tap, 0.5, after_t=stamps[-1] if stamps else None)
                if got is not None:
                    samples.append(got[0])
                    stamps.append(got[1])
                await asyncio.sleep(0.05)

        task = asyncio.create_task(_sample()) if tap is not None else None
        return task, samples, stamps

    async def _grasp_card(self, model, grasp, q_cam, q_end) -> dict:
        """The grasp on a card for the pose q_end, the camera standing at q_cam: {"side",
        "card": the line that goes FIRST in the card's summary, "agent": the agent's line,
        "straddle", "pic": _grasp_picture's answer}. The line is the model's FK against the target
        and needs no camera; the picture needs the head camera's calibration, and without one the
        card goes without it and says so. The pose drawn is the card's own last row, what the
        drive ends on and what head_look(gripper="proposal") draws; the camera stands where the
        body wire measures the torso now, where the live picture the person sees is taken from. A
        ValueError when the robot model cannot place the gripper: the line was asked for, so there
        is no card without it."""
        import asyncio

        g_side, g_target, q_cap = grasp
        try:
            geo = await asyncio.to_thread(
                _grasp_geometry,
                model,
                g_side,
                g_target,
                q_cap if q_cap is not None else q_cam,
                q_cam,
                q_end,
            )
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"grasp: the robot model could not place your {g_side} gripper "
                f"({type(exc).__name__}: {str(exc)[:160]})"
            ) from None
        card, caption, agent = _grasp_words(g_side, geo)
        try:
            pic = await asyncio.to_thread(
                _grasp_picture,
                getattr(self, "tap", None),
                getattr(self, "head_calib_path", ""),
                model,
                geo,
                g_side,
                q_cam,
                q_end,
                caption,
            )
        except Exception as exc:  # noqa: BLE001 — the line stays without its picture
            pic = {
                "preview": None,
                "why": f"the picture could not be drawn ({type(exc).__name__}: {str(exc)[:120]})",
            }
        return {
            "side": g_side,
            "card": card,
            "agent": agent,
            "straddle": not geo["miss"],
            "pic": pic,
        }

    @staticmethod
    def _grasp_event(gc: dict, **more) -> dict:
        """The grasp block of upper_body's device_result (a _grasp_card answer): the side, the
        card's line, the verdict, whether the card got its picture and, if not, why."""
        pic = gc.get("pic") or {}
        return {
            "side": gc["side"],
            "line": gc["card"],
            "straddle": gc["straddle"],
            "picture": pic.get("preview") is not None,
            "no_picture": None if pic.get("preview") is not None else pic.get("why"),
            **more,
        }

    async def _upper_body_one(
        self,
        trajectory,
        hold,
        summary,
        motion,
        scene,
        *,
        model,
        q_now,
        measured,
        grasp,
        rec_sink,
        rec_path,
    ) -> str:
        """upper_body's one-motion run: a saved motion anchored where the
        arms are, the trajectory validated and proposed as ONE card, the landing and the record
        read from the body samples after the GO. `grasp` is (side, target, q_cap) or None."""
        import asyncio

        from capra.device import upper_body as _ub

        refuse = self._upper_body_refused
        if motion:
            if trajectory:
                return "REFUSED: give either a trajectory or a saved motion's name, not both"
            try:
                saved = _ub.load_motion(motion, tuple(self.motion_dirs))
                trajectory = _ub.anchor_motion(
                    saved, q_now if q_now is not None else list(_ub.NEUTRAL), model
                )
            except (_ub.TrajectoryError, ValueError, TypeError) as exc:
                self._emit("device_result", tool="upper_body", ok=False, refused=str(exc)[:200])
                return f"REFUSED: {exc}"
            if not summary:
                summary = f"saved motion {saved.get('name', motion)}: {saved.get('text', '')}"[:160]
        if not trajectory:
            return "REFUSED: give a trajectory or motion=<saved name>"
        try:
            if scene:
                rep = await asyncio.to_thread(_ub.validate, trajectory, model, q_now, scene)
            else:
                rep = await asyncio.to_thread(_ub.validate, trajectory, model, q_now)
            t, Q = _ub.normalize(trajectory, q_now)
        except (_ub.TrajectoryError, ValueError, TypeError) as exc:
            self._emit("device_result", tool="upper_body", ok=False, refused=str(exc)[:200])
            return f"REFUSED: {exc}"
        rows = _ub.as_rows(t, Q)
        if hold:
            # a held pose rides every later walk: its reach ahead of the centre is checked here,
            # before any card, against the planner's clearance
            why = _carry_refused(model, [float(v) for v in rows[-1][1:]])
            if why:
                return refuse(why)
        scene_txt = str(rep.get("scene_text") or "")
        if scene_txt:
            # the person sees what the agent says is there and how close the motion comes to it
            summary = (f"{summary} · " if summary else "") + scene_txt
        # the grasp (_grasp_card): judged at the card's own last row, the camera where
        # the body wire measures the torso now
        gc: dict = {}
        if grasp is not None:
            q_end = [float(v) for v in rows[-1][1:]]
            q_cam = measured if measured is not None else q_now
            q_cam = [float(v) for v in (q_cam if q_cam is not None else Q[0])]
            try:
                gc = await self._grasp_card(model, grasp, q_cam, q_end)
            except ValueError as exc:
                return refuse(str(exc))
            # FIRST in the summary: the tool and the facade both cut it at 160 characters, and the
            # agent's words and the scene text come after
            summary = gc["card"] + (f" · {summary}" if summary else "")
        pic = gc.get("pic") or {}
        self._emit(
            "device_result",
            tool="upper_body",
            ok=True,
            duration_s=rep["duration_s"],
            hold=bool(hold),
            motion=str(motion or ""),
            scene=scene_txt[:200],
            # only when asked: a motion's event without a grasp carries no grasp block
            **({} if not gc else {"grasp": self._grasp_event(gc)}),
        )
        # the body sampled while the card waits and the motion plays (_arm_sampler)
        sampler, samples, stamps = self._arm_sampler(getattr(self, "tap", None))
        resolved: dict = {}
        params = {"rows": rows, "hold": bool(hold), "summary": str(summary)[:160]}
        if pic.get("preview") is not None:
            # the card's picture, inside the bounds nav_facade._valid_preview holds it to
            params["preview"] = pic["preview"]
        try:
            result = await self._propose_and_wait(
                "nav_upper_body",
                params,
                "upper_body",
                wait_s=600.0,
                resolved=resolved,
            )
        finally:
            if sampler is not None:
                sampler.cancel()
        if gc:
            result += "\n" + gc["agent"] + "\n" + _grasp_picture_words(pic)
        if scene_txt:
            result += "\nscene: " + scene_txt
        if result.startswith("ARRIVED") and samples:
            traj_cmd = {"t": list(t), "q": Q.tolist()}
            # the samples began while the card waited: the arm's rest is read just before the GO,
            # its motion only after it
            t_go = resolved.get("t_resp")
            try:
                land = await asyncio.to_thread(
                    _ub.landing_report, traj_cmd, samples, model, list(stamps), t_go
                )
                self._emit(
                    "device_result", tool="upper_body", ok=True, landing=land.get("text", "")[:240]
                )
                result += "\n" + land["text"]
            except Exception as exc:  # noqa: BLE001 — a landing that cannot be computed is not a failure
                land = {}
                result += f"\nlanding unknown ({type(exc).__name__})"
            if rec_sink is not None:
                try:
                    record = await asyncio.to_thread(
                        _ub.play_record, traj_cmd, samples, list(stamps), model, t_go
                    )
                    doc = {
                        "name": str(motion or summary or "upper_body")[:80],
                        "trajectory": traj_cmd,
                        "scene": scene or None,
                        "landing": land,
                        "record": record,
                    }
                    with rec_sink.open(rec_path.name) as fh:
                        fh.write(_json.dumps(doc).encode())
                    result += (
                        f"\nrecord: {rec_path} (t on the command's clock, q_meas, q_cmd, wrists)"
                    )
                except Exception as exc:  # noqa: BLE001 — the play happened; the file is a courtesy
                    result += f"\nrecord not written ({type(exc).__name__}: {str(exc)[:80]})"
        return result

    async def _upper_body_chain(
        self, stages, hold, summary, scene, *, model, q_now, measured, grasp, rec_sink, rec_path
    ) -> str:
        """upper_body(stages=): the stages checked and validated one after the other —
        each arm stage from where the previous arm stage ENDS (the first from where the arms
        ARE), through validate's belt against that pose and the tighter join the device keeps
        (STAGE_JOIN_TOL_RAD), a gripper stage as gripper() checks its own arguments — the grasp
        judged on the arm stage before the first close (else the last arm stage), then ONE
        nav_upper_body proposal carrying the facade's stages: one card per stage on one slot,
        the arm kept between the cards. The result names the card the chain ended on and reports
        every stage that played, in order: an arm stage's play and its landing, read from the
        body samples between its GO and the next card's; a gripper stage's outcome in the
        facade's words. The record file holds each arm stage's play. `grasp` is (side, target,
        q_cap) or None."""
        import asyncio

        from capra.device import upper_body as _ub

        refuse = self._upper_body_refused
        if not isinstance(stages, list | tuple):
            return refuse(f"stages must be a list of 2 to {STAGES_MAX} stages; {STAGE_SHAPE}")
        if not 2 <= len(stages) <= STAGES_MAX:
            return refuse(f"give 2 to {STAGES_MAX} stages (got {len(stages)})")
        summary = str(summary or "")[:160]
        plans: list[dict] = []
        try:
            for k, st in enumerate(stages, start=1):
                plans.append({**_stage_args(st, k), "k": k})
        except ValueError as exc:
            return refuse(str(exc))
        # each arm stage from where the previous one ENDS: the trajectory as given, or a saved
        # motion anchored there; the join checked BEFORE validate's own belt (0.3 rad, worded for
        # a first motion: 'start where the arms are'), on the rows the facade and the drive
        # compare — the drive seeds the next job from row 0 and slews at its cap, so a join the
        # belt lets through snaps the arm with the object in the jaws (STAGE_JOIN_TOL_RAD)
        q_prev = q_now
        prev_arm = None
        for p in plans:
            if p["kind"] != "arm":
                continue
            who = f"stage {p['k']} ({p['name']})"
            traj = p["trajectory"]
            if p["motion"]:
                try:
                    saved = _ub.load_motion(p["motion"], tuple(self.motion_dirs))
                    traj = _ub.anchor_motion(
                        saved, q_prev if q_prev is not None else list(_ub.NEUTRAL), model
                    )
                except (_ub.TrajectoryError, ValueError, TypeError) as exc:
                    return refuse(f"{who}: {exc}")
                p["saved"] = (
                    f"saved motion {saved.get('name', p['motion'])}: {saved.get('text', '')}"
                )
            try:
                t, Q = _ub.normalize(traj, q_prev)
            except (_ub.TrajectoryError, ValueError, TypeError) as exc:
                return refuse(f"{who}: {exc}")
            rows = _ub.as_rows(t, Q)
            if prev_arm is not None:
                devs = [abs(float(a) - float(b)) for a, b in zip(rows[0][1:], q_prev)]
                j = max(range(len(devs)), key=devs.__getitem__)
                # the rows are rounded to 3 decimals, so an exact 0.02 rad step reads as
                # 0.020000000000000018: the boundary belongs to the agent
                if devs[j] > STAGE_JOIN_TOL_RAD + 1e-9:
                    return refuse(
                        f"{who} must start where stage {prev_arm['k']} ({prev_arm['name']}) ends: "
                        f"{_ub.UPPER_BODY_JOINTS[j]} is {devs[j]:.2f} rad off (stage join "
                        f"{STAGE_JOIN_TOL_RAD:g} rad); begin it at "
                        f"{[round(float(v), 3) for v in q_prev]}"
                    )
            try:
                if scene:
                    rep = await asyncio.to_thread(_ub.validate, traj, model, q_prev, scene)
                else:
                    rep = await asyncio.to_thread(_ub.validate, traj, model, q_prev)
            except (_ub.TrajectoryError, ValueError, TypeError) as exc:
                return refuse(f"{who}: {exc}")
            p.update(
                rows=rows,
                traj={"t": list(t), "q": Q.tolist()},
                duration_s=rep["duration_s"],
                scene_text=str(rep.get("scene_text") or ""),
            )
            q_prev = [float(v) for v in rows[-1][1:]]  # the pose the facade and the drive join on
            prev_arm = p
        # the chain's hold rides every later walk with the LAST arm stage's final pose, and only
        # when the chain ends on it (the facade's rule: after a release the arm relaxes, nothing
        # is parked): that pose's reach ahead of the centre is checked here like the join, before
        # any card, against the planner's clearance
        if hold and prev_arm is not None and plans[-1]["kind"] == "arm":
            why = _carry_refused(model, q_prev)
            if why:
                return refuse(f"stage {prev_arm['k']} ({prev_arm['name']}): {why}")
        arms = [p for p in plans if p["kind"] == "arm"]
        # the grasp stage: the arm stage before the first close — the pose the jaws close in —
        # else the last arm stage
        first_close = next(
            (p["k"] for p in plans if p["kind"] == "gripper" and p["action"] == "close"), None
        )
        before = [p for p in arms if first_close is None or p["k"] < first_close]
        grasp_stage = (before or arms or [None])[-1]
        gc: dict = {}
        if grasp is not None:
            if grasp_stage is None:
                return refuse("grasp needs an arm stage to be judged at: the chain has none")
            q_end = [float(v) for v in grasp_stage["rows"][-1][1:]]
            q_cam = measured if measured is not None else q_now
            q_cam = [float(v) for v in (q_cam if q_cam is not None else arms[0]["traj"]["q"][0])]
            try:
                gc = await self._grasp_card(model, grasp, q_cam, q_end)
            except ValueError as exc:
                return refuse(str(exc))
        pic = gc.get("pic") or {}
        for p in arms:
            # the stage's card line: the chain's summary (a saved motion's own when the chain has
            # none), the scene text after it, the grasp line FIRST on the grasp stage's
            s = summary or p.get("saved", "")
            if p["scene_text"]:
                s = (f"{s} · " if s else "") + p["scene_text"]
            if gc and p is grasp_stage:
                s = gc["card"] + (f" · {s}" if s else "")
            p["summary"] = s[:160]
        self._emit(
            "device_result",
            tool="upper_body",
            ok=True,
            stages=[
                {
                    "name": p["name"],
                    "kind": p["kind"],
                    "duration_s": p.get("duration_s"),
                    **({"action": p["action"]} if p["kind"] == "gripper" else {}),
                }
                for p in plans
            ],
            hold=bool(hold),
            scene=" · ".join(p["scene_text"] for p in arms if p["scene_text"])[:200],
            **({} if not gc else {"grasp": self._grasp_event(gc, stage=grasp_stage["k"])}),
        )
        wire = []
        for p in plans:
            if p["kind"] == "arm":
                st = {"kind": "arm", "name": p["name"], "rows": p["rows"], "summary": p["summary"]}
                if p is grasp_stage and pic.get("preview") is not None:
                    # the card's picture, inside the bounds nav_facade._valid_preview holds it to
                    st["preview"] = pic["preview"]
            else:
                keys = ("kind", "name", "side", "action", "width_mm", "expect_width_mm")
                st = {key: p[key] for key in keys if key in p}
            wire.append(st)
        params = {"stages": wire, "hold": bool(hold), "summary": summary}
        sampler, samples, stamps = self._arm_sampler(getattr(self, "tap", None))
        resolved: dict = {}
        try:
            result = await self._propose_and_wait(
                "nav_upper_body", params, "upper_body", wait_s=600.0, resolved=resolved
            )
        finally:
            if sampler is not None:
                sampler.cancel()
        ended = resolved.get("stage") or {}
        if result.startswith("DENIED: ") and ended:
            # the card the chain ended on, before the facade's reason (an operator's or a halt's
            # names no stage)
            word = str(ended.get("name") or "?").upper()
            label = f"{word} {ended.get('k', '?')}/{ended.get('n', '?')}"
            result = f"DENIED at {label}: " + result[len("DENIED: ") :]
        fates = {s.get("k"): s for s in resolved.get("stages") or [] if isinstance(s, dict)}
        gos = sorted(
            t for t in (_grip_num(s.get("t_resp")) for s in fates.values()) if t is not None
        )
        docs: list[dict] = []
        for p in plans:
            fate = fates.get(p["k"]) or {}
            played = fate.get("state") == "done"
            doc = {
                "k": p["k"],
                "name": p["name"],
                "kind": p["kind"],
                "state": str(fate.get("state") or "pending"),
                "t_resp": fate.get("t_resp"),
                "outcome": str(fate.get("outcome") or ""),
            }
            lines: list[str] = []
            if played:
                lines.append(f"stage {p['k']} {p['name']}: {fate.get('outcome') or 'done'}")
            elif gc and p is grasp_stage:
                # the grasp was judged before any card: its line is news whether or not it played
                lines.append(f"stage {p['k']} {p['name']}: not played")
            if gc and p is grasp_stage:
                lines += [gc["agent"], _grasp_picture_words(pic)]
            if p["kind"] == "gripper":
                keys = ("side", "action", "width_mm", "expect_width_mm")
                doc.update({key: p[key] for key in keys if key in p})
            elif played:
                doc["motion"] = p["motion"]
                if p["scene_text"]:
                    lines.append("scene: " + p["scene_text"])
                if samples:
                    # this stage's samples: up to the next card's GO — the arm stands kept until
                    # then — the last stage's to the end; the report reads the rest just before
                    # this stage's own GO and the motion only after it
                    t_go = _grip_num(fate.get("t_resp"))
                    t_next = next((g for g in gos if t_go is not None and g > t_go), None)
                    keep = [i for i, s in enumerate(stamps) if t_next is None or s < t_next]
                    S, T = [samples[i] for i in keep], [stamps[i] for i in keep]
                    try:
                        land = await asyncio.to_thread(
                            _ub.landing_report, p["traj"], S, model, T, t_go
                        )
                        self._emit(
                            "device_result",
                            tool="upper_body",
                            ok=True,
                            stage=p["k"],
                            landing=land.get("text", "")[:240],
                        )
                        lines.append(land["text"])
                    except Exception as exc:  # noqa: BLE001 — a landing that cannot be computed is not a failure
                        land = {}
                        lines.append(f"landing unknown ({type(exc).__name__})")
                    doc["trajectory"], doc["landing"] = p["traj"], land
                    if rec_sink is not None:
                        try:
                            doc["record"] = await asyncio.to_thread(
                                _ub.play_record, p["traj"], S, T, model, t_go
                            )
                        except Exception as exc:  # noqa: BLE001
                            doc["record"] = {
                                "note": f"not computed ({type(exc).__name__}: {str(exc)[:80]})"
                            }
            docs.append(doc)
            if lines:
                result += "\n" + "\n".join(lines)
        if rec_sink is not None and any("landing" in d for d in docs):
            try:
                doc = {
                    "name": (summary or " · ".join(p["name"] for p in plans))[:80],
                    "scene": scene or None,
                    "state": resolved.get("state"),
                    "outcome": resolved.get("outcome"),
                    "stages": docs,
                }
                with rec_sink.open(rec_path.name) as fh:
                    fh.write(_json.dumps(doc).encode())
                result += (
                    f"\nrecord: {rec_path} (each arm stage's play: t on the command's clock, "
                    "q_meas, q_cmd, wrists)"
                )
            except Exception as exc:  # noqa: BLE001 — the plays happened; the file is a courtesy
                result += f"\nrecord not written ({type(exc).__name__}: {str(exc)[:80]})"
        return result

    async def nudge(
        self, turn_deg: float = 0.0, forward_m: float = 0.0, sideways_m: float = 0.0
    ) -> str:
        """Propose a small move in place: turn by turn_deg (left positive), then step forward_m
        (negative = back). Same card, same human approval as goto.

        sideways_m steps SIDEWAYS with the heading held (+ = your LEFT, like turn_deg), 0.12 to
        0.30 m, used ALONE (turn_deg and forward_m 0); you end facing where you faced. Below
        0.12 m the gait does not step (the drive's arrival tolerance is 0.10 m); further than
        0.30 m, walk. The lidar is blind within 0.55 m of you, so the card asks the person to
        look at the floor beside your feet. The twin rehearses turns and steps only: it takes no
        sideways_m."""
        gate = self._phase_block()
        if gate:
            return gate
        params = {"turn_deg": float(turn_deg), "forward_m": float(forward_m)}
        sw = float(sideways_m)
        if sw:
            # the sidestep rides the wire only when asked for — a plain
            # nudge's params carry no sideways_m
            if params["turn_deg"] or params["forward_m"]:
                return "REFUSED: sideways_m is used alone — turn or step first, then sidestep"
            if not (SIDESTEP_MIN_M <= abs(sw) <= SIDESTEP_MAX_M):
                return (
                    f"REFUSED: sideways_m must be {SIDESTEP_MIN_M:.2f} to {SIDESTEP_MAX_M:.2f} m "
                    "(a shorter step does not happen; a longer one is a walk)"
                )
            params["sideways_m"] = sw
        return await self._propose_and_wait("nudge", params, "nudge", wait_s=60.0)

    # ---- the grasp lane: look, plan, post -------------------------------------------------------

    def _grasp_gate(self, tool: str) -> str:
        if tool not in self.lanes:
            return (
                "REFUSED: the grasp tools ride the coding-agent arm, with a head camera and a gripper "
                "wire configured"
            )
        return ""

    def _grasp_refuse(self, tool: str, why: str) -> str:
        self._emit("device_result", tool=tool, ok=False, refused=why[:200])
        return f"REFUSED: {why}"

    async def grasp_look(self, name: str = "object") -> str:
        """Take the LOOK a grasp is planned from (the grasp lane): the head camera's colour
        frame, its stereo depth, the body sample of that moment and the installed calibration, saved
        under your scratch as grasp/<name>_<time>_{rgb.jpg, depth.zip, body.json, calib.json,
        frame.json}. Then READ the rgb.jpg, pick ONE pixel on the object you want (its body, not
        its reflection or shadow) and call grasp_plan(look, [u, v]). Take the look standing still,
        with the arms at rest, and plan from it within a minute or two: the torso frame it is
        measured in drifts as the body sways, and the planner rebuilds the chain on the live joints
        when it is posted. name: a short word for the object (letters, digits, _ - .)."""
        gate = self._grasp_gate("grasp_look")
        if gate:
            return gate
        from capra.device import grasp_lane as gl

        try:
            res = await asyncio.to_thread(
                gl.take_look, sys.executable, self.agent_scratch_root, name
            )
        except (gl.LaneError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return self._grasp_refuse("grasp_look", str(exc)[:300])
        self._emit("device_result", tool="grasp_look", ok=True, look=res["look"])
        gap = res.get("body_gap_s")
        return (
            f"look {res['look']} saved under {res['dir']}: {res['rgb']} (and _depth.zip, "
            f"_body.json, _calib.json, _frame.json). Body: {res['standing_text']}"
            + (
                f"; the body sample is {gap:+.2f} s from the frame"
                if isinstance(gap, int | float)
                else ""
            )
            + ". Next: read the rgb.jpg, pick a pixel ON the object, then "
            f"grasp_plan(look={res['look']!r}, point_uv=[u, v], name=..., side='auto')."
        )

    async def grasp_plan(
        self,
        look: str,
        point_uv: list,
        name: str = "object",
        side: str = "auto",
        edge: str = "",
    ) -> str:
        """PLAN a grasp of the object under point_uv in a look from grasp_look: SAM
        segments it from your pixel, the stereo gives its points, GraspGenX and the geometric
        generator propose pinches, and every candidate is solved on the robot model through
        PRE-GRASP, SLIDE IN, LIFT and the CARRY home, with the hand's measured landing offsets for
        that hand. Takes 1-3 minutes on this computer. side: 'right', 'left' or 'auto' (the right
        hand first, the left when the right has no chain). The answer is the planner's own lines:
        the object's size and where it stands, how many candidates were reachable and valid, the
        chosen chain with its clearances (mm to the body, the counter and on the carry), or NO CHAIN
        with the reason. When nothing is reachable it also says where to STAND: what worked is the
        object straight in front of the grasping shoulder and about 0.47 m ahead; propose that step
        with nudge(dx, dy, 0), look again, plan again. A plan that reads 'desk' room under 15 mm or
        'carry' under 10 mm is tight: prefer moving the object or the stance. edge: 'KE,BE' gives
        the counter's near edge (torso frame, x = KE*y + BE) when the planner's own reads from the
        stereo — the planner says which it used. Then grasp_post(plan)."""
        gate = self._grasp_gate("grasp_plan")
        if gate:
            return gate
        from capra.device import grasp_lane as gl

        try:
            res = await asyncio.to_thread(
                gl.run_planner,
                sys.executable,
                self.agent_scratch_root,
                look,
                point_uv,
                name,
                side,
                edge,
            )
        except (gl.LaneError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return self._grasp_refuse("grasp_plan", str(exc)[:300])
        self._emit("device_result", tool="grasp_plan", ok=res["ok"], seconds=res["seconds"])
        lines = list(res["summary"])
        if res["ok"]:
            preview = f" · preview: {res['preview']}" if res["preview"] else ""
            lines.append(f"plan: {res['plan']}{preview}")
            lines.append("Next: grasp_post(plan) puts the chain on the person's cards")
        else:
            if res["stance"]:
                lines.append("Where to stand: " + res["stance"])
            for key in ("mask_picture", "nochain_picture"):
                if res.get(key):
                    lines.append(f"picture: {res[key]}")
        return "\n".join(lines) + f"\n({res['seconds']:.0f} s)"

    async def grasp_post(self, plan: str, mode: str = "chain") -> str:
        """POST a plan from grasp_plan as the chain of cards: OPEN the jaws, PRE-GRASP,
        SLIDE IN, close, LIFT, CARRY home — one card per stage, each approved by the person, the
        arm held still between cards for 30 s. The chain is rebuilt on the joints as they are NOW
        and refused if the waist moved since the look or any stage lost its room. mode='reach'
        plays only the way to the pre-grasp and back (no grasp): the calibration reach of a hand
        whose landing is unmeasured. This call returns when the chain has ended, with what each
        stage did and what the jaws read at the close; read the landing of a first chain (each
        stage's 'settled' line in this result) before trusting the next."""
        gate = self._grasp_gate("grasp_post")
        if gate:
            return gate
        from capra.device import grasp_lane as gl
        from capra.device import upper_body as _ub

        try:
            plan_path = gl.under(str(plan), gl.scratch_dir(self.agent_scratch_root))
        except gl.LaneError as exc:
            return self._grasp_refuse("grasp_post", str(exc))
        q_live = _ub.measured_upper_body(getattr(self, "tap", None))
        if q_live is None:
            return self._grasp_refuse(
                "grasp_post", "no fresh body sample: where the arms ARE is unknown"
            )
        try:
            params, lines = await asyncio.to_thread(gl.post_params, plan_path, q_live, mode)
        except (gl.LaneError, OSError, ValueError) as exc:
            return self._grasp_refuse("grasp_post", str(exc)[:400])
        self._emit("device_result", tool="grasp_post", ok=True, mode=mode)
        outcome = await self.upper_body(**params)
        return "\n".join(lines) + "\n" + str(outcome)

    async def gripper(
        self,
        side: str = "right",
        action: str = "close",
        width_mm: float | None = None,
        summary: str = "",
    ) -> str:
        """Propose ONE jaw motion of one gripper as its own card (both grippers are served; the
        left, its landing on the robot unmeasured — prefer the right until you have
        read a left play). close squeezes at the 0.5 Nm ceiling until the jaws
        stop, then HOLDS; the result says HOLDING <width> or EMPTY (nothing between the jaws — a
        thin seal or a bag's edge reads EMPTY too: check with the head camera). open moves the
        jaws to width_mm (default fully open, ~90 mm); from a hold it may only open further.
        release opens fully from a hold; the person can also RELEASE from the deck at any time
        without a card. width_mm with close is the width you expect the object to stop at: it
        rides the card and the result, it does not decide HOLDING. The jaws keep holding through
        HALT and STOP (they freeze) and go limp on KILL. A task that ends while holding leaves the
        object to the person: say so before you end. summary: a few words for the card. The twin
        lane has no jaws: there is no twin of this verb."""
        gate = self._phase_block()
        if gate:
            return gate

        def refuse(why: str) -> str:
            self._emit(
                "device_result",
                tool="gripper",
                ok=False,
                refused=why[:200],
                side=str(side)[:40],
                action=str(action)[:40],
            )
            return f"REFUSED: {why}"

        # the belts before any card, in order, with the facade's own numbers (GRIPPER_*): the
        # side, the action, a width where none is read, a width the service would refuse — one
        # rule with a chain's gripper stage (_grip_args)
        try:
            width = _grip_args(side, action, width_mm)
        except ValueError as exc:
            return refuse(str(exc))
        # the service must be speaking on its wire before a card goes up: a card the person
        # approves that a silent service never answers teaches nothing. What the drive's snapshot
        # refuses — not homed, a latched FAULT, a close over a hold, no gripper on the drive — is
        # the facade's belt and comes back as 'error: …' in its own words (nav_gripper)
        tap = getattr(self, "tap", None)
        if tap is None:
            return refuse(
                f"this device server taps no sensor wires, so the {side} gripper's reading cannot "
                "be checked — ask the person"
            )
        snap, dist = _grip_telemetry(tap, side, time.time())
        if snap is None or dist is None or dist > HEAD_JAW_TOL_S:
            return refuse(
                f"the {side} gripper service is not running (no reading on its wire within "
                f"{HEAD_JAW_TOL_S:g} s): ask the person to start it"
            )
        # open rides its width, close the width the agent EXPECTS (the service's note, not its
        # verdict: HOLDING is the jaws stopping above the empty width + 4 mm)
        params = {"side": side, "action": action, "summary": str(summary or "")[:160]}
        if width is not None:
            params["width_mm" if action == "open" else "expect_width_mm"] = width
        self._emit(
            "device_result",
            tool="gripper",
            ok=True,
            side=side,
            action=action,
            width_mm=width,
            jaws=str(snap.get("state") or "UNKNOWN")[:40],
        )
        resolved: dict = {}
        result = await self._propose_and_wait(
            "nav_gripper", params, "gripper", wait_s=600.0, resolved=resolved
        )
        if resolved.get("state") in ("done_arrived", "done_stopped"):
            # the card's outcome is the facade's reading of the drive's snapshot; the device's own
            # ear on the service's wire says where the jaws are NOW, in the service's words — the
            # verdict is the telemetry, and a service that fell silent since is news
            snap, dist = _grip_telemetry(tap, side, time.time())
            if snap is not None and dist is not None and dist <= HEAD_JAW_TOL_S:
                result += f"\ntelemetry: {_grip_words(snap)}"
            else:
                result += (
                    f"\ntelemetry: no reading from the {side} gripper within {HEAD_JAW_TOL_S:g} s "
                    "— its service stopped publishing after the card"
                )
        return result

    # --- the twin lane: the agent's experiment room -------------------------------------------

    def _twin_off(self) -> str | None:
        if getattr(self, "twin", None) is None:
            return "REFUSED: this device serves no twin lane (no --twin-drive/--twin-socket)"
        return None

    async def twin_scene(self, objects: list, replace: bool = True) -> str:
        """Place objects in the TWIN — a simulated copy of this robot, standing beside you on the
        same computer under the same controller, with physics. Nothing here moves the
        real robot.

        objects: [{"name": "crate", "center": [x, y, z], "size": [lx, ly, lz], "yaw_deg": 0,
        "fixed": false, "mass_kg": 1.0, "friction": [0.8, 0.005, 0.0001], "frame": "body"}, ...]
        — metres; frame "body" (default) is where the SIMULATED robot stands: x forward, y left,
        z up from the floor; "world" is the sim world. fixed=true makes a table, wall or shelf
        that nothing pushes; free objects (the default) have mass and fall, slide and tip. The
        pool holds 8 fixed and 8 free boxes. replace=True clears the scene first; replace=False
        adds to it. The twin starts with the table and the carton of the box task; twin_reset()
        brings them back. You measure the room with your sensors and build the twin from that —
        the platform does not check the twin against the room; it only guarantees the twin
        never touches reality."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_text

        try:
            r = await self.twin.scene_set(list(objects or []), replace=bool(replace))
        except TwinError as exc:
            return f"REFUSED: {exc}"
        except Exception as exc:  # noqa: BLE001 — a bad spec is the agent's to fix
            return f"REFUSED: {type(exc).__name__}: {exc}"
        self._emit("device_result", tool="twin_scene", ok=True, n=len(r.get("placed", [])))
        return "twin scene now:\n" + scene_text(r.get("scene", {}))

    async def twin_scene_get(self) -> str:
        """What stands in the twin right now: every object in the simulated robot's body frame
        (fixed or free, size, mass), the simulated robot's pose, and the free slots."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_text

        try:
            sc = await self.twin.scene_get()
            st = await self.twin.sim_state()
            ready = await self.twin.ready()
        except TwinError as exc:
            return f"REFUSED: {exc}"
        head = (
            f"twin: {'standing' if st.get('dropped') else 'on the band (not dropped)'}, "
            f"sim time {st.get('sim_time', 0):.0f} s · "
            + ("ready to rehearse" if ready is None else f"not ready — {ready}")
        )
        return head + "\n" + scene_text(sc)

    async def twin_move(
        self,
        name: str,
        center: list | None = None,
        yaw_deg: float | None = None,
        frame: str = "body",
    ) -> str:
        """Move an object of the twin to a new centre and/or yaw (frame body or world). A free
        object is re-placed and released — it falls from there."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_text

        try:
            await self.twin.scene_move(str(name), center, yaw_deg, str(frame))
            sc = await self.twin.scene_get()
        except TwinError as exc:
            return f"REFUSED: {exc}"
        return "twin scene now:\n" + scene_text(sc)

    async def twin_remove(self, name: str) -> str:
        """Take an object out of the twin (its slot goes back to the pool)."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_text

        try:
            await self.twin.scene_remove(str(name))
            sc = await self.twin.scene_get()
        except TwinError as exc:
            return f"REFUSED: {exc}"
        return "twin scene now:\n" + scene_text(sc)

    async def twin_reset(self) -> str:
        """Put the twin's scene back to its starting placement (the table and the upright
        carton of the box task, one step ahead)."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_text

        try:
            r = await self.twin.scene_reset()
        except TwinError as exc:
            return f"REFUSED: {exc}"
        return "twin scene now:\n" + scene_text(r.get("scene", {}))

    async def twin_body(self, name: str = "carton") -> str:
        """Where one object of the twin is now, from the physics: centre (sim world), yaw and
        tilt — the reading to take after a rehearsal to see whether the thing moved."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, quat_tilt_deg

        try:
            b = await self.twin.body(str(name))
        except TwinError as exc:
            return f"REFUSED: {exc}"
        p = b.get("pos") or [0, 0, 0]
        return (
            f"{name}: sim world ({p[0]:.3f}, {p[1]:.3f}, z {p[2]:.3f}), "
            f"yaw {b.get('yaw_deg', 0):+.1f}°, "
            f"tilt {quat_tilt_deg(b.get('quat') or [1, 0, 0, 0])}° "
            f"at sim time {b.get('sim_time', 0):.1f} s"
        )

    async def twin_view(self, view: str = "third", width: int = 640) -> str:
        """Look at the twin: one rendered frame of the simulated robot and the scene you built.
        view: "third" (behind-left chase view), "front", "side", "top", "ego" (from the head, along
        your heading — roughly what the real camera sees), or "head" (the model's own head camera,
        which looks 45° down at the hands). Take one after a rehearsal to see
        where the carton ended up, or before, to check the scene is what you meant."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError

        try:
            png = await self.twin.render(str(view), int(width), int(int(width) * 3 / 4))
            st = await self.twin.sim_state()
        except TwinError as exc:
            return f"REFUSED: {exc}"
        except Exception as exc:  # noqa: BLE001 — a bad view name is the agent's to fix
            return f"REFUSED: {type(exc).__name__}: {exc}"
        self._attach(png, f"twin {view}", fmt="png")
        return (
            f"twin view '{view}' at sim time {st.get('sim_time', 0):.0f} s "
            f"({'standing' if st.get('dropped') else 'on the band'})"
        )

    async def twin_upper_body(
        self,
        trajectory: dict | None = None,
        hold: bool = False,
        summary: str = "",
        motion: str = "",
        scene: list | None = None,
        record_dir: str = "",
    ) -> str:
        """REHEARSE an upper-body motion in the twin before proposing it for real. Same
        arguments and the same checks as upper_body(); the difference is what happens after: no
        card, no person — the SIMULATED robot plays it under the same controller, and you get
        back what the physics says: the landing (measured against commanded, the stall if any)
        and what the objects did (rose, slid, tipped). scene defaults to the twin's own objects
        (fixed ones must not be entered; free ones are what you mean to meet). Row 0 must start
        where the SIMULATED arms are; the refusal tells you the pose. When the twin is not ready
        (not standing, twin drive not armed), the result says what the person has to do. Like a
        real play, the landing also says where the grip SETTLED, in the torso frame, over the last
        0.3 s of the pose the motion holds, or that it did not settle."""
        off = self._twin_off()
        if off:
            return off
        import asyncio
        from pathlib import Path as _P

        from capra.device import upper_body as _ub
        from capra.device.twin import TwinError, scene_delta_text, to_validator_scene

        tw = self.twin
        model = _P(self.robot_model)
        if not model.is_absolute():
            model = _P(__file__).resolve().parents[2] / model
        # where the SIMULATED arms are: a held pose overrides (the twin drive commands it and
        # checks row 0 against it — the same rule as the real drive), else the measured joints
        held = None
        try:
            held = (await tw.drive_status()).get("upper_body_hold")
        except TwinError:
            held = None
        measured = _ub.measured_upper_body(tw.tap) if tw.tap is not None else None
        q_now = [float(v) for v in held] if isinstance(held, list) and len(held) == 17 else measured
        if q_now is None:
            return (
                "REFUSED: no fresh measured pose of the SIMULATED arms — the twin's body wire is "
                "silent; is drive_twin up (twin_scene_get says)?"
            )
        try:
            if scene is None:
                scene = to_validator_scene(await tw.scene_get())
        except TwinError as exc:
            return f"REFUSED: {exc}"
        if motion:
            if trajectory:
                return "REFUSED: give either a trajectory or a saved motion's name, not both"
            try:
                saved = _ub.load_motion(motion, tuple(self.motion_dirs))
                trajectory = _ub.anchor_motion(saved, q_now, model)
            except (_ub.TrajectoryError, ValueError, TypeError) as exc:
                return f"REFUSED: {exc}"
            if not summary:
                summary = f"saved motion {saved.get('name', motion)}"[:160]
        if not trajectory:
            return "REFUSED: give a trajectory or motion=<saved name>"
        try:
            rep = await asyncio.to_thread(_ub.validate, trajectory, model, q_now, scene or None)
            t, Q = _ub.normalize(trajectory, q_now)
        except (_ub.TrajectoryError, ValueError, TypeError) as exc:
            self._emit("device_result", tool="twin_upper_body", ok=False, refused=str(exc)[:200])
            return f"REFUSED: {exc}"
        rows = _ub.as_rows(t, Q)
        not_ready = await tw.ready()
        if not_ready:
            return f"TWIN NOT READY: {not_ready}"
        try:
            res = await tw.rehearse_upper_body(rows, bool(hold), float(rep["duration_s"]))
        except TwinError as exc:
            self._emit("device_result", tool="twin_upper_body", ok=False, refused=str(exc)[:200])
            return f"TWIN REFUSED: {exc}"
        outcome = res.get("result") or {}
        text = (
            f"REHEARSED in the twin: {_outcome_text(outcome)}"
            f" · {rep['duration_s']:.1f} s, {len(rows)} rows, hold={bool(hold)}"
        )
        if rep.get("scene_text"):
            text += "\nscene: " + str(rep["scene_text"])
        traj_cmd = {"t": list(t), "q": Q.tolist()}
        if res.get("samples"):
            try:
                # the twin's own GO (it sampled the rest before it), and only a play that ran to
                # its end ("done"; not "stopped", "halt", "error", "aborted") holds its pose
                done = (res.get("result") or {}).get("status") == "done"
                land = await asyncio.to_thread(
                    _ub.landing_report,
                    traj_cmd,
                    res["samples"],
                    model,
                    list(res["stamps"]),
                    res.get("t_go"),
                    done,
                )
                text += "\n" + land["text"]
            except Exception as exc:  # noqa: BLE001 — a landing that cannot be computed is not a failure
                land = {}
                text += f"\nlanding unknown ({type(exc).__name__})"
        else:
            land = {}
            text += "\nlanding unknown (no twin body samples)"
        text += "\nobjects: " + scene_delta_text(res["scene_before"], res["scene_after"])
        if record_dir:
            # the one scratch rule, reached by fd (a check by name, then a mkdir and an open by
            # name, would leave the race _scratch_dir closes)
            sink, err = self._scratch_dir(record_dir, "record_dir")
            if sink is None:
                text += f"\nrecord not written ({err.removeprefix('ERROR: ')})"
            else:
                try:
                    record = await asyncio.to_thread(
                        _ub.play_record,
                        traj_cmd,
                        res["samples"],
                        list(res["stamps"]),
                        model,
                        res.get("t_go"),
                    )
                    doc = {
                        "name": f"twin: {motion or summary or 'upper_body'}"[:80],
                        "trajectory": traj_cmd,
                        "scene": scene,
                        "landing": land,
                        "record": record,
                        "objects_before": res["scene_before"].get("objects"),
                        "objects_after": res["scene_after"].get("objects"),
                    }
                    name = f"twin_upper_body_{time.strftime('%H%M%S')}.json"
                    with sink.open(name) as fh:
                        fh.write(_json.dumps(doc).encode())
                    text += f"\nrecord: {sink.path / name}"
                except Exception as exc:  # noqa: BLE001 — the play happened; the file is a courtesy
                    text += f"\nrecord not written ({type(exc).__name__})"
                finally:
                    sink.close()
        self._emit("device_result", tool="twin_upper_body", ok=True, text=text[:240])
        return text

    async def twin_nudge(self, turn_deg: float = 0.0, forward_m: float = 0.0) -> str:
        """REHEARSE a small move in the twin: turn by turn_deg (left positive), then step
        forward_m (negative = back). No card — the simulated robot walks it under the same
        controller; you get back how far it actually moved and turned and what the objects did."""
        off = self._twin_off()
        if off:
            return off
        from capra.device.twin import TwinError, scene_delta_text

        tw = self.twin
        not_ready = await tw.ready()
        if not_ready:
            return f"TWIN NOT READY: {not_ready}"
        try:
            res = await tw.rehearse_nudge(float(turn_deg), float(forward_m))
        except TwinError as exc:
            return f"TWIN REFUSED: {exc}"
        outcome = res.get("result") or {}
        return (
            f"REHEARSED in the twin: {_outcome_text(outcome)}"
            f" · moved {res['moved_m']:.2f} m, turned {res['turned_deg']:+.1f}° "
            f"(asked {forward_m:+.2f} m, {turn_deg:+.0f}°)\nobjects: "
            + scene_delta_text(res["scene_before"], res["scene_after"])
        )

    async def halt(self) -> str:
        """The composite stop — tokenless, always allowed, from anyone."""
        r = await self.main.acall("nav_halt", {"why": "device halt()"}, rcv_ms=8000)
        self._emit("device_result", tool="halt", ok=r.get("status") == "ok")
        if r.get("status") != "ok":
            return f"ERROR: {r.get('message')}"
        # absorb OUR OWN halt's stamp so the decoration only ever
        # announces halts the operator did NOT cause — matched on the WHY:
        # a blind absorb would swallow a human HALT landing in the window
        # between our nav_halt and this read
        try:
            st = await self.probe.acall("get_state", {}, rcv_ms=1500)
            lh = st.get("last_halt")
            if isinstance(lh, dict) and lh.get("t") and lh.get("why") == "device halt()":
                self._halt_seen_t = lh["t"]
        except Exception:  # noqa: BLE001
            pass
        return f"halted ({', '.join(r.get('did', []))})"

    async def escalate(self, reason: str) -> str:
        """Skill/operator -> human. Speaks (the attendant is at the robot)
        and lands on the events lane for the watchdog to act on."""
        self._emit("escalation", source="device", reason=str(reason)[:300])
        await self.main.acall("say", {"text": f"Escalation. {str(reason)[:200]}"}, rcv_ms=12000)
        return f"escalated: {str(reason)[:200]}"
