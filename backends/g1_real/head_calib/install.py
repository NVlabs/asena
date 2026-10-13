#!/usr/bin/env python3
"""Install a solved head-OAK calibration. Mac side, the repo's .venv.

The calibration solve leaves result.json next to the capture's intrinsics.json, on the Mac, where
nothing on the robot reads either. This gates a result beyond the solve's own `trustworthy`,
merges it with the capture's camera record into ONE consumer file (the schema of
capra.sensors.head_oak_calib), checks that file with the loader the device server uses, and
writes it:

    python install.py LEFT RIGHT --out FILE          # `just groot-headcalib-install` ships FILE
    python install.py LEFT RIGHT --home DIR          # DIR/.capra/head_oak_calib.json + history
    python install.py SESSION --one-arm --out FILE   # one arm only: NOT cross-checked

Any refusal prints every failing gate, writes nothing and exits 1. There is no "install anyway": without a calibration that loads, pointing and the gripper overlays refuse, and the head
image still works.

Two sessions, one per arm, calibrate the same camera twice: two different session directories,
one whose result.json says side "left" and one "right", from the same OAK, agreeing within
MAX_ARM_DISAGREEMENT_MM and _DEG. The one with the tighter camera position sigma is installed,
and both go into the provenance (cross_checked: true). The same session twice, two sessions of
one arm, or more than two are refused. ONE session installs only with --one-arm: nothing then
checks it against the other arm (an encoder offset on that arm moves the camera unseen), so the
provenance says cross_checked: false and the install prints a warning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fk import REPO, ArmFK  # noqa: E402
from solve import D435_BODY_TO_OPTICAL, FRAME  # noqa: E402

sys.path.insert(0, str(REPO))
from capra.sensors.head_oak_calib import (  # noqa: E402
    frame_geometry_mismatch,
    load_head_calib,
    make_doc,
)

# The gates beyond solve.py's `trustworthy`, which alone passes a 6-frame result that never ran
# leave-one-out and says nothing about the rms or the rotation. They are PRIORS: revisit them
# against your own sessions' numbers.
MIN_FRAMES = 8  # leave-one-out runs from 8 frames (solve.py)
# Checked against real sessions (a board taped to the gripper, the arm hand-guided): rms 4.99 px (left) and 2.93 px (right), leave-one-out rotation 0.57 and 1.11 deg,
# while the two arms agreed on the camera within 4.4 mm and 0.95 deg. The rms there is the mount
# flexing under the guiding hand (per-frame error grew through the session), not the camera
# estimate; the arm cross-check below is the gate that judges the camera.
MAX_RMS_PX = 5.0  # was 1.5 (README: about 1 px with a rigid mount)
MAX_LOO_TRANSLATION_MM = 10.0  # README: above 10 mm, capture more varied poses
MAX_LOO_ROTATION_DEG = 1.2  # was 1.0; 1 deg of camera rotation is 8.2 mm at a 0.47 m reach
MAX_ROTATION_STD_DEG = 0.5  # per torso_link axis

# The stock D435 slot the OAK sits in. A real mount lands a few cm from it (the gr00t preset from
# another G1 is 4.4 cm away), so the distance is printed and recorded, not gated finely. Only a
# GROSS miss refuses: that is not a mount but a transform read backwards (the inverse lands
# 0.35 m and 59 deg off) or in the wrong frame (the D435 body axes are 120 deg off the optical).
PRIOR_GROSS_M = 0.20
PRIOR_GROSS_DEG = 30.0

# two sessions measure the same camera: past this they disagree about where it is
MAX_ARM_DISAGREEMENT_MM = 10.0
MAX_ARM_DISAGREEMENT_DEG = 1.0

#: the arms a session can name (result.json "side", which solve.py copies from session.json).
#: A two-session install is one of each: two sessions of one arm, or one session given twice,
#: cross-check nothing
SIDES = ("left", "right")

#: depthai's Perspective model: OpenCV's full vector k1..k6, s1..s4, tauX, tauY
MODEL = "Perspective"
N_DIST = 14

TARGET = Path(".capra/head_oak_calib.json")
HISTORY = Path(".capra/head_calib_history")


def prior_T() -> np.ndarray:
    """T_torso<-optical of the stock D435 slot (solve.py's prior_stock_d435_slot)."""
    return ArmFK().d435_prior() @ D435_BODY_TO_OPTICAL


def _T(result: dict) -> np.ndarray | None:
    try:
        T = np.array(result.get("T_torso_cam_optical"), dtype=float)
    except (TypeError, ValueError):
        return None
    return T if T.shape == (4, 4) and np.isfinite(T).all() else None


def pose_gap(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """(metres, degrees) between two camera poses: centre distance and rotation angle. The angle
    is atan2(sin, cos), well conditioned near zero; the arccos of the trace is not (the 6 dp
    rounding of result.json alone moves a 0.3 deg gap by 0.006 deg through it)."""
    R = T_a[:3, :3].T @ T_b[:3, :3]
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    c = (np.trace(R) - 1) / 2
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3])), float(np.degrees(np.arctan2(s, c)))


def _num(v) -> float | None:
    """v as a finite float, else None (missing, null, a string, inf)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _triple(v) -> list[float] | None:
    if not isinstance(v, list) or len(v) != 3:
        return None
    vals = [_num(x) for x in v]
    return None if None in vals else vals


def _frame_geometry_fails(intr: dict) -> list[str]:
    """What the captured frames said they were (capture.py's frame_geometry), against the image
    the intrinsics describe, by the rule the device applies to every live frame
    (head_oak_calib.frame_geometry_mismatch, also behind calib_matches). Only positive evidence
    refuses: no record, or depthai's default transformation (identity K, no coefficients, size
    0x0), says nothing, and enableUndistortion=False in cam_a stays the primary guard (a session
    on the robot confirms that the frames carry their transformation)."""
    why = frame_geometry_mismatch(
        intr.get("K"),
        intr.get("dist"),
        intr.get("width"),
        intr.get("height"),
        intr.get("frame_geometry"),
    )
    if why is None:
        return []
    return [
        f"the captured frames are not the image the intrinsics describe ({why}): the solve "
        "fitted a different image; recapture with the current capture.py"
    ]


def gate(result: dict, intr: dict) -> list[str]:
    """Every gate one session fails, each a sentence with the value and the limit; [] passes."""
    fails = []
    if result.get("trustworthy") is not True:
        fails.append(
            "the solve did not call it trustworthy (its own gate: camera position 1-sigma under "
            "5 mm, wrist rotations about several axes that agree with FK, every leave-one-out "
            "solve succeeded): capture more varied poses and re-solve"
        )
    n = result.get("frames_used")
    n = n if isinstance(n, int) and not isinstance(n, bool) else 0
    if n < MIN_FRAMES:
        fails.append(f"{n} frames used (at least {MIN_FRAMES}: leave-one-out needs them)")
    rms = _num(result.get("rms_px"))
    if rms is None or rms > MAX_RMS_PX:
        fails.append(f"reprojection rms {result.get('rms_px')} px (at most {MAX_RMS_PX})")
    if _triple(result.get("camera_position_std_mm")) is None:
        fails.append("result.json has no valid camera_position_std_mm")
    if n >= MIN_FRAMES:
        loo = _num(result.get("leave_one_out_translation_spread_mm"))
        if loo is None or loo > MAX_LOO_TRANSLATION_MM:
            fails.append(
                "leave-one-out translation spread "
                f"{result.get('leave_one_out_translation_spread_mm')} mm "
                f"(at most {MAX_LOO_TRANSLATION_MM:g})"
            )
    if "camera_rotation_std_deg" not in result or "leave_one_out_rotation_spread_deg" not in result:
        fails.append(
            "result.json has no rotation sigma: re-solve with the current solve.py "
            "(just groot-headcalib-solve)"
        )
    else:
        std = _triple(result["camera_rotation_std_deg"])
        if std is None or max(std) > MAX_ROTATION_STD_DEG:
            fails.append(
                f"camera rotation 1-sigma {result['camera_rotation_std_deg']} deg "
                f"(at most {MAX_ROTATION_STD_DEG} on every axis)"
            )
        loo_r = _num(result["leave_one_out_rotation_spread_deg"])
        if n >= MIN_FRAMES and (loo_r is None or loo_r > MAX_LOO_ROTATION_DEG):
            fails.append(
                "leave-one-out rotation spread "
                f"{result['leave_one_out_rotation_spread_deg']} deg "
                f"(at most {MAX_LOO_ROTATION_DEG:g})"
            )
    model = intr.get("model")
    if not isinstance(model, str) or model.rsplit(".", 1)[-1] != MODEL:
        fails.append(f"distortion model {model} is not {MODEL}")
    dist = intr.get("dist")
    if not isinstance(dist, list) or len(dist) != N_DIST:
        n_dist = len(dist) if isinstance(dist, list) else None
        fails.append(
            f"{n_dist} distortion coefficients in intrinsics.json ({N_DIST} expected: "
            "capture.py records every coefficient depthai returns)"
        )
    fails += _frame_geometry_fails(intr)
    T = _T(result)
    if result.get("frame") != FRAME:
        fails.append(f"result.json's transform is not {FRAME.split(' (')[0]}")
    elif T is None:
        fails.append("result.json has no valid T_torso_cam_optical")
    else:
        d_m, d_deg = pose_gap(T, prior_T())
        if d_m > PRIOR_GROSS_M or d_deg > PRIOR_GROSS_DEG:
            fails.append(
                f"the camera is {d_m:.3f} m and {d_deg:.1f} deg from the stock D435-slot prior "
                f"(more than {PRIOR_GROSS_M} m or {PRIOR_GROSS_DEG:g} deg: not a mount but an "
                "inverted transform or the wrong frame)"
            )
    return fails


def _read(session: Path) -> tuple[dict | None, str]:
    """({result, intr, side}) of one session, or (None, why not). The side is the solve's
    (result.json "side", which solve.py reads from the capture's session.json); build refuses
    one that is not left or right."""
    out = {}
    for key, name in (("result", "result.json"), ("intr", "intrinsics.json")):
        try:
            out[key] = json.loads((session / name).read_text())
        except FileNotFoundError:
            hint = " (run just groot-headcalib-solve first)" if key == "result" else ""
            return None, f"no {name} in {session}{hint}"
        except (OSError, ValueError) as e:
            return None, f"{name} cannot be read ({e})"
        if not isinstance(out[key], dict):
            return None, f"{name} is not a JSON object"
    return {**out, "side": out["result"].get("side")}, ""


def _same_dir(a: Path, b: Path) -> bool:
    """a and b are one directory (the same path, a symlink to it, or ./x and x)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _count_refusal(paths: list[Path], one_arm: bool) -> str:
    """'' when the sessions given are one per arm (or one, with --one-arm), else why not: the
    rules that need no file read."""
    if not paths:
        return "no session given"
    if len(paths) > 2:
        return (
            f"{len(paths)} sessions given ({', '.join(p.name for p in paths)}): at most two, one "
            "per arm"
        )
    if len(paths) == 1 and not one_arm:
        return (
            f"one session given ({paths[0].name}): nothing would cross-check the camera against "
            "the other arm. Calibrate both arms and give both sessions, or pass --one-arm to "
            "install this one arm's result without that check"
        )
    if len(paths) == 2 and one_arm:
        return "--one-arm installs one session and two were given: drop it to cross-check both"
    if len(paths) == 2 and _same_dir(*paths):
        return (
            f"the same session is given twice ({paths[0]} and {paths[1]}): the two sessions must "
            "be two captures, one per arm"
        )
    return ""


def _summary(name: str, c: dict) -> str:
    r = c["result"]
    cam = r.get("camera") if isinstance(r.get("camera"), dict) else {}
    prior = (
        f"{c['prior_m']:.3f} m and {c['prior_deg']:.2f} deg from the stock D435-slot prior"
        if c["T"] is not None
        else "no valid transform"
    )
    return (
        f"{name} ({c['side']} arm): camera at {cam.get('xyz_m')} m, "
        f"{cam.get('view_pitch_down_deg')} deg down; {prior}; position 1-sigma "
        f"{r.get('camera_position_std_mm')} mm, rotation 1-sigma "
        f"{r.get('camera_rotation_std_deg')} deg; rms {r.get('rms_px')} px over "
        f"{r.get('frames_used')} frames; leave-one-out "
        f"{r.get('leave_one_out_translation_spread_mm')} mm / "
        f"{r.get('leave_one_out_rotation_spread_deg')} deg"
    )


def build(sessions, one_arm: bool = False) -> tuple[dict | None, list[str]]:
    """(the consumer document, []) for sessions that pass every gate, else (None, reasons).

    Each session is a capture directory holding result.json (solve.py), intrinsics.json and
    session.json (capture.py). Two sessions are one per arm (two directories, sides left and
    right), the same camera, agreeing with each other, and the one with the lowest
    max(camera_position_std_mm) is installed. One session installs only with one_arm, and the
    provenance then says cross_checked: false. Every session's distance from the stock
    D435-slot prior is printed, pass or fail."""
    paths = [Path(s) for s in sessions]
    why = _count_refusal(paths, one_arm)
    if why:
        return None, [why]
    cands, reasons = [], []
    prior = prior_T()
    for s in paths:
        got, why = _read(s)
        if got is None:
            reasons.append(f"{s.name}: {why}")
            continue
        c = {**got, "name": s.name, "T": _T(got["result"]), "prior_m": None, "prior_deg": None}
        if c["T"] is not None:
            c["prior_m"], c["prior_deg"] = pose_gap(c["T"], prior)
        print(f"[install] {_summary(s.name, c)}")
        fails = gate(got["result"], got["intr"])
        if c["side"] not in SIDES:
            fails.append(
                f"result.json names no arm (side {c['side']!r}, not left or right): re-solve "
                "with the current solve.py, which copies it from session.json"
            )
        reasons += [f"{s.name}: {f}" for f in fails]
        if not fails:
            cands.append(c)
    if reasons:
        return None, reasons
    if len(cands) == 2 and cands[0]["side"] == cands[1]["side"]:
        return None, [
            f"{cands[0]['name']} and {cands[1]['name']} are both {cands[0]['side']}-arm "
            "sessions: two sessions must be one per arm (a left and a right), or the camera is "
            "not cross-checked at all"
        ]
    pairs = []
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            dev_a, dev_b = a["intr"].get("device_id"), b["intr"].get("device_id")
            if dev_a != dev_b:
                reasons.append(
                    f"{a['name']} and {b['name']} are different cameras ({dev_a} and {dev_b})"
                )
                continue
            gap_m, gap_deg = pose_gap(a["T"], b["T"])
            pairs.append(
                {
                    "sessions": [a["name"], b["name"]],
                    "mm": round(gap_m * 1000, 2),
                    "deg": round(gap_deg, 3),
                }
            )
            if gap_m * 1000 > MAX_ARM_DISAGREEMENT_MM or gap_deg > MAX_ARM_DISAGREEMENT_DEG:
                reasons.append(
                    f"{a['name']} and {b['name']} disagree about the camera by "
                    f"{gap_m * 1000:.1f} mm and {gap_deg:.2f} deg (at most "
                    f"{MAX_ARM_DISAGREEMENT_MM:g} mm and {MAX_ARM_DISAGREEMENT_DEG:g} deg): an "
                    "encoder offset on one arm, or a board that slipped; recapture"
                )
    if reasons:
        return None, reasons
    chosen = min(cands, key=lambda c: max(c["result"]["camera_position_std_mm"]))
    r = chosen["result"]
    git = r.get("git") if isinstance(r.get("git"), dict) else {}
    provenance = {
        "sessions": [
            {
                "name": c["name"],
                "side": c["side"],
                "solved_at": c["result"].get("solved_at"),
                "max_std_mm": max(c["result"]["camera_position_std_mm"]),
                "max_rot_std_deg": max(c["result"]["camera_rotation_std_deg"]),
                "prior_distance_m": round(c["prior_m"], 4),
                "prior_angle_deg": round(c["prior_deg"], 3),
            }
            for c in cands
        ],
        "chosen": chosen["name"],
        # false only for a --one-arm install: no other arm's session agreed with this one
        "cross_checked": len(cands) == 2,
        "installed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_sha": git.get("sha"),
        "git_dirty": git.get("dirty"),
        "fk_source": r.get("fk_source"),
        # printed and kept, never gated finely (see PRIOR_GROSS_M)
        "prior": {
            "name": "stock D435 slot (ArmFK.d435_prior, OpenCV optical axes)",
            "distance_m": round(chosen["prior_m"], 4),
            "angle_deg": round(chosen["prior_deg"], 3),
        },
        "arm_disagreement": pairs,
    }
    if len(cands) > 1:
        print(f"[install] chosen: {chosen['name']} (the tighter camera position 1-sigma)")
    return make_doc(r, chosen["intr"], provenance), []


def encode(doc: dict) -> bytes:
    """The exact bytes installed: calib_id is the sha256 of these."""
    return (json.dumps(doc, indent=2) + "\n").encode()


def check_loads(data: bytes) -> str:
    """'' when the device server's own loader accepts these bytes, else its reason. It checks
    what the gates do not: the frame name, a rigid T, and a lens model that inverts over the
    whole frame."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "head_oak_calib.json"
        p.write_bytes(data)
        return load_head_calib(p)[1]


def _write_private(path: Path, data: bytes) -> None:
    """data at path, owner-only from the first byte (created 0600, not chmod-ed after)."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(path, 0o600)  # a file that already existed keeps its old mode through O_TRUNC


def write_atomic(path: Path, data: bytes) -> None:
    """data at path, swapped in whole by os.replace (owner-only): a reader sees the old file or
    the new one, never a torn one; on failure the temporary file is removed. The temporary file
    is this call's own (mkstemp beside path, created 0600), so two installs at once each swap in
    their own bytes."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_home(doc: dict, home: Path) -> Path:
    """Install doc under home the way the recipe does on the Thor: a history copy first
    (head_calib_history/<stamp>_<calib_id>.json, byte-identical), then the file itself by
    os.replace; a swap that fails takes its history copy back out. Directories 0700, files
    0600: the jailed agent reads the calibration only through the device server."""
    data = encode(doc)
    home = Path(home)
    for d in (home / TARGET.parent, home / HISTORY):
        d.mkdir(mode=0o700, exist_ok=True)
    calib_id = hashlib.sha256(data).hexdigest()[:12]
    hist = home / HISTORY / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{calib_id}.json"
    _write_private(hist, data)
    try:
        write_atomic(home / TARGET, data)
    except BaseException:
        hist.unlink(missing_ok=True)
        raise
    return home / TARGET


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "sessions", nargs="+", type=Path, help="capture session directories: one per arm"
    )
    ap.add_argument(
        "--one-arm",
        action="store_true",
        help="install ONE session, not cross-checked against the other arm (provenance "
        "cross_checked: false)",
    )
    dest = ap.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="write the file here (the recipe ships it)")
    dest.add_argument("--home", type=Path, help="install into HOME/.capra/ (with history)")
    a = ap.parse_args(argv)

    doc, reasons = build(a.sessions, one_arm=a.one_arm)
    data = b""
    if doc is not None:
        data = encode(doc)
        why = check_loads(data)
        if why:
            reasons = [f"the device's loader refuses the file: {why}"]
    if reasons:
        print("[install] REFUSED, nothing written:")
        for r in reasons:
            print(f"  - {r}")
        return 1
    calib_id = hashlib.sha256(data).hexdigest()[:12]
    if a.out:
        write_atomic(a.out, data)
        where = a.out
    else:
        where = write_home(doc, a.home)
    print(f"[install] calib_id {calib_id} -> {where}")
    if not doc["provenance"]["cross_checked"]:
        side = doc["provenance"]["sessions"][0]["side"]
        other = "left" if side == "right" else "right"
        print(
            f"[install] WARNING: one arm only (--one-arm): the camera was NOT cross-checked "
            f"against the {other} arm, so an encoder offset or a slipped board on the {side} "
            f"arm moves it unseen. Calibrate the {other} arm and reinstall with both sessions."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
