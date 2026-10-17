#!/usr/bin/env python3
"""One look of the head camera from the device server, as the files points.load_look reads.

Reads only: the colour frame (/raw/oak), its stereo depth (/raw/oak_depth), the body sample
(/raw/body) and the installed calibration (/raw/oak_calib), through asena.device.client.Robot.
Commands nothing. Writes, for a prefix P:

    P_rgb.jpg      the raw 1280x800 CAM_A JPEG, byte for byte
    P_frame.json   that frame's own record: seq, run, t_cap, K, dist (the COLOUR lens), calibration,
                   and body_gap_s (the body sample's time minus the frame's capture time), with
                   stale_body_ok true when a gap over the limit was accepted on a person's word
    P_depth.zip    the device's depth npz (depth_mm, K, dist of the DEPTH image, geometry, ...)
    P_body.json    /raw/body (q[29], rpy, quat_wxyz, ...)
    P_calib.json   /raw/oak_calib (T_torso_cam_optical, ...): pass it as --calib
    P_rulers.png   the frame as head_look shows it: whole, with rulers labelled in FULL-FRAME
                   pixels. The picture to pick --point / --box on.

The colour frame and the depth are the SAME frame (run, seq): by default the newest depth frame
and the colour frame of its seq, as the client asks; --seq N [--run R] names the frame a
head_look pinned.

THE BODY SAMPLE MUST BE THE FRAME'S. A plan takes the waist, the IMU's tilt and the arm's start
pose from P_body.json and the picture from the frame. A body sample of another moment puts every
arm target off by what the waist turned in between (0.05 rad at 0.33 m is 16 mm, more than the
12 mm the finger ends are kept short of the desk), and nothing later sees it: the poster's waist
guard compares the live joints with this very sample. The device serves only the NEWEST body
sample, so:

  the newest frame (no --seq)   /raw/body is read before the frame and after it, and the sample
                                nearer the frame's capture time is kept (the frame is a few
                                tenths of a second old when it is served; the read after it adds
                                the transfer of 2 MB).
  a pinned frame (--seq N)      the body sample is of NOW, however old the pin.

Either way, a sample more than MAX_BODY_GAP_S from the frame's capture time is REFUSED and nothing
is written. --stale-body-ok accepts it: that is a person saying the robot has not moved since the
frame was taken (no arm stage, no step, no lean). A look is refused too when the device says the
installed calibration was not solved in this frame's image, and when the depth image's lens is
unknown: neither can be planned on. And it never writes over a look: a prefix that has files is
refused, so a grab cut short cannot leave a new picture beside an old depth and body.

    python grab_look.py /tmp/looks/a1                       # on the Thor (127.0.0.1:5580)
    python grab_look.py data/looks/a1 --base http://192.168.123.166:5580
    python grab_look.py data/looks/a2 --base ... --seq 35512 --stale-body-ok

The file formats are tested against recorded looks with a stand-in client (tests/test_grasp_segment.py), the refusals against the
real device server app fed by hand (tests/device/test_grasp_live_look.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

DEPTH_KEYS = (
    "depth_mm",
    "seq",
    "run",
    "t_cap",
    "K",
    "dist",
    "geometry",
    "baseline_m",
    "fx_mono",
    "aligned_to",
    "age_s",
    "pinned",
    "note",
)
#: the files of one look, after its prefix
LOOK_ENDS = ("_rgb.jpg", "_frame.json", "_depth.zip", "_body.json", "_calib.json", "_rulers.png")
#: a look's body sample and its frame may be this far apart. Recorded looks are 0.34 to 0.57 s
#: apart (a frame is that old when the device serves it); the waist yaws 2-4 degrees over the
#: 3-4 s of a reach, so one second is at most a degree of it
MAX_BODY_GAP_S = 1.0


class LookError(RuntimeError):
    """A read was refused or did not answer, or what was read is not one look: the message is
    the device's own where it has one (which unit is down, how stale the frame is, that no
    calibration is installed), else says what does not belong together."""


def _read(what: str, call):
    """One read through the client, its failures in one type. raw_oak* raise the client's
    DeviceError; raw_body goes through urllib bare, so a stale body sample arrives as an
    HTTPError with the reason in its JSON body, and a device server that is down as a URLError."""
    import urllib.error

    from asena.device.client import DeviceError

    try:
        return call()
    except DeviceError as exc:
        raise LookError(f"{what}: {exc}") from exc
    except urllib.error.HTTPError as exc:
        try:
            why = json.loads(exc.read()).get("message") or str(exc)
        except (ValueError, AttributeError):
            why = str(exc)
        raise LookError(f"{what}: {why}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LookError(f"{what}: the device server does not answer ({exc})") from exc


def _time(v) -> float | None:
    """A time as a finite float, else None (a missing key, the wire's NaN)."""
    try:
        t = float(v)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) else None


def body_gap(body, t_cap) -> float | None:
    """A body sample's time minus a frame's capture time, in seconds (both are the Thor's
    clock); None when either carries no time."""
    t_body = _time(body.get("t")) if isinstance(body, dict) else None
    t_cap = _time(t_cap)
    return None if t_body is None or t_cap is None else t_body - t_cap


def body_gap_fault(gap_s, limit_s: float = MAX_BODY_GAP_S) -> str | None:
    """Why a look's body sample cannot stand for its frame, or None when it can. gap_s is the
    body sample's time minus the frame's capture time (grab()'s and points.load_look()'s
    "body_gap_s"). None, a gap nobody could compute, is a fault too: what cannot be compared
    cannot be said to be one moment."""
    gap = _time(gap_s)
    if gap is None:
        return (
            "the frame's capture time or the body sample's time is missing, so nothing says the "
            "body sample is the frame's"
        )
    if abs(gap) > limit_s:
        return (
            f"the body sample is {gap:+.1f} s from the frame (limit {limit_s:g} s): the waist, "
            "the tilt and the arm's start pose would be another moment's than the picture's"
        )
    return None


def existing(prefix) -> list[str]:
    """The files of a look that are already there under `prefix` (their names)."""
    prefix = Path(prefix)
    return [f"{prefix.name}{end}" for end in LOOK_ENDS if Path(str(prefix) + end).exists()]


def write_rulers(jpeg: bytes, path, title: str = "") -> str | None:
    """The frame as head_look shows it — whole, 768x480, the rulers labelled in FULL-FRAME
    pixels, the numbers --point and --box take — written to `path` as a PNG by the device's own
    renderer (asena.device.head_view.render). Returns None, or why it could not be drawn: a look
    is whole without it."""
    try:
        from asena.device import head_view as hv

        Path(path).write_bytes(hv.render(jpeg, hv.window(), title=title))
    except Exception as exc:  # noqa: BLE001 — a picture for the eye, never the look itself
        return f"{type(exc).__name__}: {exc}"
    return None


def grab(robot, prefix, seq: int | None = None, run: str | None = None, *, stale_body_ok=False):
    """Fetch one look through `robot` (an asena.device.client.Robot) into <prefix>_*. Returns
    {seq, run, age_s, body_gap_s (the kept body sample's time minus the frame's capture time),
    calibration ("ok"), files, warnings}.

    Raises LookError, and writes NOTHING, when the camera unit is down, the frame is gone or has
    no depth, the body wire is silent, no calibration is installed, the server does not answer
    (each in the device's words); when the installed calibration was not solved in this frame's
    image; when the depth image's lens is unknown; and when the body sample is more than
    MAX_BODY_GAP_S from the frame's capture time, or that cannot be told (body_gap_fault).
    stale_body_ok=True accepts the last: the caller vouches that the robot has not moved since
    the frame was taken, and `warnings` says what was accepted.

    A look is never written over: a file of one under `prefix` is a LookError before anything
    is read. A second grab that stopped half way would leave the new picture beside the old
    depth and body, their time stamps still agreeing, and the plans made on the old look in
    <prefix>_plan/ beside a new one."""
    prefix = Path(prefix)
    there = existing(prefix)
    if there:
        raise LookError(
            f"a look named {prefix.name} exists ({', '.join(there)} in {prefix.parent}): name a "
            "new one (a look is never written over)"
        )
    try:  # an early sample too: the frame the device is about to serve is already in the past
        before = _read("the body sample", robot.raw_body)
    except LookError:
        before = None  # the read after the frame says what is wrong with the body wire
    depth = _read("the depth frame", lambda: robot.raw_oak_depth(seq=seq, run=run))
    frame = _read(
        "the colour frame", lambda: robot.raw_oak(seq=int(depth["seq"]), run=str(depth["run"]))
    )
    body = _read("the body sample", robot.raw_body)
    calib = _read("the calibration", robot.raw_oak_calib)
    if str(depth.get("geometry")) == "unknown":
        raise LookError(
            "the depth frame: its lens is unknown (the oak_stereo unit sent no usable K and "
            "dist with it), so no colour pixel maps into it and nothing can be planned on it"
        )
    verdict = frame.get("calibration")
    if verdict != "ok":
        raise LookError(
            "the calibration: "
            + (
                str(verdict)
                if verdict
                else "the device did not say whether the installed calibration was solved in "
                "this frame's image"
            )
        )
    t_cap = _time(frame.get("t_cap"))
    if t_cap is None:
        t_cap = _time(depth.get("t_cap"))  # the same frame (run, seq)
    gap = body_gap(body, t_cap)
    early = body_gap(before, t_cap)
    if early is not None and (gap is None or abs(early) < abs(gap)):
        body, gap = before, early
    warnings = []
    fault = body_gap_fault(gap)
    if fault and not stale_body_ok:
        if seq is None:
            advice = (
                "the reads were slow or the camera's frames are late. Try again with the robot "
                "standing still; --stale-body-ok accepts it when the robot has not moved "
                "meanwhile"
            )
        else:
            advice = (
                "the device serves only the NEWEST body sample, so a frame named by --seq gets "
                "the body of now. Grab the newest frame instead (no --seq) and pick the pixel "
                "on its picture; or, when the robot has not moved since that frame was taken "
                "(no arm stage, no step, no lean), repeat with --stale-body-ok"
            )
        raise LookError(f"the body sample: {fault}. Nothing was written: {advice}")
    if fault:
        warnings.append(
            f"{fault} — accepted on --stale-body-ok: the look pairs the picture with the body "
            "as it is NOW"
        )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    files = {
        "rgb": str(prefix) + "_rgb.jpg",
        "frame": str(prefix) + "_frame.json",
        "depth": str(prefix) + "_depth.zip",
        "body": str(prefix) + "_body.json",
        "calib": str(prefix) + "_calib.json",
    }
    Path(files["rgb"]).write_bytes(frame["jpeg"])
    meta = {k: v for k, v in frame.items() if k != "jpeg"}
    for k in ("K", "dist"):  # the COLOUR frame's lens: the depth image may have its own
        meta[k] = None if meta.get(k) is None else np.asarray(meta[k]).tolist()
    meta["body_gap_s"] = gap
    meta["stale_body_ok"] = bool(fault)
    Path(files["frame"]).write_text(json.dumps(meta))
    with open(files["depth"], "wb") as f:  # a file object: np.savez would append ".npz" to a name
        np.savez(f, **{k: np.asarray(depth[k]) for k in DEPTH_KEYS if k in depth})
    Path(files["body"]).write_text(json.dumps(body))
    Path(files["calib"]).write_text(json.dumps(calib))
    rulers = str(prefix) + "_rulers.png"
    title = f"{prefix.name}: frame {depth['seq']}, the rulers are --point's and --box's pixels"
    why = write_rulers(frame["jpeg"], rulers, title)
    if why is None:
        files["rulers"] = rulers
    else:
        warnings.append(f"no ruler picture ({why}): pick the pixel on {files['rgb']} itself")
    return {
        "seq": int(depth["seq"]),
        "run": str(depth["run"]),
        "age_s": frame.get("age_s"),
        "body_gap_s": gap,
        "calibration": verdict,
        "files": files,
        "warnings": warnings,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="one head-camera look from the device -> files")
    ap.add_argument("prefix", help="path prefix for _rgb.jpg, _frame.json, _depth.zip, ...")
    ap.add_argument("--base", default="http://127.0.0.1:5580", help="the device server")
    ap.add_argument(
        "--seq", type=int, default=None, help="the frame a look pinned (default: newest)"
    )
    ap.add_argument("--run", default=None)
    ap.add_argument(
        "--stale-body-ok",
        action="store_true",
        help=f"accept a body sample more than {MAX_BODY_GAP_S:g} s from the frame: the robot has "
        "not moved since the frame was taken",
    )
    a = ap.parse_args(argv)
    from asena.device.client import Robot

    try:
        info = grab(
            Robot(a.base, timeout_s=20.0), a.prefix, a.seq, a.run, stale_body_ok=a.stale_body_ok
        )
    except LookError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    for w in info["warnings"]:
        print(f"*** {w}", file=sys.stderr)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
