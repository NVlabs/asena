"""The grasp lane as the device's own tools: look, plan, post.

Why here and not a skill in the agent's workspace: the agent runs jailed as its own user, whose
only egress is the device server on loopback, and who cannot traverse /home/unitree — where the
planner's SAM and GraspGenX interpreters and their weights live. The device server runs as the
robot's user beside those, so it runs the planner for the agent, writes the look and the plan
into the agent's scratch (the agent reads the picture and picks the pixel), and puts the chain on
the person's cards through its own `upper_body` tool. The planner, the poster and the corrections
files are the same ones an operator runs by hand from the Mac; nothing is re-implemented here —
this module only runs them and reads their answers.

Every function is plain and testable: subprocess argv builders, the parsing of the planner's
lines, the stance hint, the poster's rebuild on the live joints. The Toolbox methods in tools.py
are thin.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GRASP_DIR = REPO / "backends/g1_real/grasp"
#: the corrections files of record, one per hand (the planner picks the one whose "side" matches)
CORRECTIONS = (
    GRASP_DIR / "grasp_corrections_right.json",
    GRASP_DIR / "grasp_corrections_left.json",
)
#: the stance a grasp succeeded from on the robot: the object straight in front of the grasping
#: shoulder (torso y about ∓0.10) and about this far ahead of the torso origin
SHOULDER_Y = {"right": -0.10, "left": 0.10}
REACH_X = 0.47
SIDES = ("right", "left", "auto")
MODES = ("chain", "reach")
LOOK_TIMEOUT_S = 60.0
PLAN_TIMEOUT_S = 420.0
#: the planner's lines worth the agent's context (its stdout is long)
LINE_KEYS = ("[2/7", "[3/7", "[5/7", "#1 ", "note:", "NO CHAIN", "REFUSED", "[7/7", "the LEFT")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
#: the standing check (knees bent < 0.35 rad, the waist pitched a little forward)
STANDING_KNEE_RAD = 0.35


class LaneError(Exception):
    """A refusal in the lane's own words (the tool prefixes REFUSED:)."""


def scratch_dir(root: str | Path) -> Path:
    return Path(root) / "grasp"


def safe_name(value, what: str) -> str:
    s = str(value or "")
    if not NAME_RE.fullmatch(s):
        raise LaneError(f"{what} must be letters, digits, '_', '-' or '.', at most 64 of them")
    return s


def under(path: Path, root: Path) -> Path:
    """`path` resolved, refused unless it lies under `root` (the agent names files; the device
    reads them as the robot's user)."""
    p = Path(path).expanduser().resolve()
    r = Path(root).resolve()
    if r != p and r not in p.parents:
        raise LaneError(f"{p} is not under the grasp scratch {r}")
    return p


def look_argv(python: str, prefix: Path, base: str) -> list[str]:
    return [python, str(GRASP_DIR / "grab_look.py"), str(prefix), "--base", base]


def standing(body: dict) -> tuple[bool, str]:
    """Is the robot standing (the torso frame a grasp is planned in moves when it stands up)?"""
    q = body.get("q") if isinstance(body, dict) else None
    if not isinstance(q, list | tuple) or len(q) != 29:
        return False, "no 29-joint body sample"
    knees = (float(q[3]), float(q[9]))
    waist = float(q[14])
    ok = max(knees) < STANDING_KNEE_RAD
    return ok, (
        f"knees {knees[0]:.2f}/{knees[1]:.2f} rad, waist pitch {waist:.3f} rad: "
        + ("standing" if ok else "NOT standing (knees bent) — plan only after it stands")
    )


def take_look(
    python: str, root: str | Path, name: str, base: str = "http://127.0.0.1:5580"
) -> dict:
    """Run grab_look.py into <root>/grasp/<name>_<HHMMSS>_* and read the body it paired."""
    name = safe_name(name, "name")
    out = scratch_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_{time.strftime('%H%M%S')}"
    prefix = out / stem
    r = subprocess.run(
        look_argv(python, prefix, base), capture_output=True, text=True, timeout=LOOK_TIMEOUT_S
    )
    rgb = prefix.with_name(stem + "_rgb.jpg")
    body_path = prefix.with_name(stem + "_body.json")
    if r.returncode != 0 or not rgb.exists() or not body_path.exists():
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        raise LaneError("the look failed: " + (" | ".join(tail) or f"exit {r.returncode}"))
    body = json.loads(body_path.read_text())
    stand_ok, stand_text = standing(body)
    frame = {}
    fp = prefix.with_name(stem + "_frame.json")
    if fp.exists():
        try:
            frame = json.loads(fp.read_text())
        except ValueError:
            frame = {}
    return {
        "look": stem,
        "dir": str(out),
        "rgb": str(rgb),
        "standing": stand_ok,
        "standing_text": stand_text,
        "rpy": body.get("rpy"),
        "body_gap_s": frame.get("body_gap_s"),
    }


def plan_argv(
    python: str,
    looks_dir: Path,
    look: str,
    point_uv: tuple[float, float],
    name: str,
    side: str,
    edge: str,
    corrections=CORRECTIONS,
) -> list[str]:
    argv = [
        python,
        str(GRASP_DIR / "grasp_plan.py"),
        look,
        "--looks",
        str(looks_dir),
        "--point",
        f"{point_uv[0]:.0f},{point_uv[1]:.0f}",
        "--name",
        name,
        "--generator",
        "both",
        "--side",
        side,
    ]
    for c in corrections:
        argv += ["--corrections", str(c)]
    if edge:
        argv.append(f"--edge={edge}")
    return argv


def check_point(point_uv) -> tuple[float, float]:
    try:
        u, v = (float(x) for x in point_uv)
    except (TypeError, ValueError) as exc:
        raise LaneError("point_uv must be [u, v], two numbers: a pixel ON the object") from exc
    if not (math.isfinite(u) and math.isfinite(v)) or not (0 <= u < 4096 and 0 <= v < 4096):
        raise LaneError("point_uv must be a pixel inside the look's image")
    return u, v


def check_edge(edge) -> str:
    if not edge:
        return ""
    try:
        ke, be = (float(x) for x in str(edge).split(","))
    except ValueError as exc:
        raise LaneError(
            "edge must be 'KE,BE': the counter's near edge x = KE*y + BE (torso)"
        ) from exc
    if not (math.isfinite(ke) and math.isfinite(be)) or not (0.2 <= be <= 1.0 and abs(ke) < 1.0):
        raise LaneError("edge must be a plausible near edge: |KE| < 1 and 0.2 <= BE <= 1.0 m")
    return f"{ke},{be}"


def summarize(stdout: str, limit: int = 420) -> list[str]:
    """The planner's lines the agent needs, in order, each cut to `limit` characters."""
    out = []
    for line in stdout.splitlines():
        s = line.strip()
        if any(k in s for k in LINE_KEYS):
            out.append(s[:limit])
    return out


def object_centre(cloud_npz: Path) -> np.ndarray | None:
    try:
        with np.load(cloud_npz, allow_pickle=False) as z:
            pts = np.asarray(z["points"], float)
    except (OSError, ValueError, KeyError):
        return None
    return pts.mean(axis=0) if len(pts) else None


def stance_hint(centre, side: str) -> str:
    """Where to stand for this object: the step (forward, left) that puts it REACH_X ahead of the
    grasping shoulder — the agent proposes it as nudge(dx, dy, 0), then looks again."""
    if centre is None:
        return ""
    x, y = float(centre[0]), float(centre[1])
    sides = ("right", "left") if side == "auto" else (side,)
    parts = []
    for s in sides:
        dx, dy = x - REACH_X, y - SHOULDER_Y[s]
        parts.append(
            f"for the {s.upper()} hand a step of {dx:+.2f} m forward and {dy:+.2f} m to the "
            f"left (nudge dx={dx:+.2f}, dy={dy:+.2f}) would put it in front of that shoulder"
        )
    return (
        f"the object's centre is {x:.2f} m ahead and {y:+.2f} m to the left of the torso origin; "
        + "; ".join(parts)
        + ". Take a new look after any step."
    )


def run_planner(
    python: str,
    root: str | Path,
    look: str,
    point_uv,
    name: str,
    side: str = "auto",
    edge: str = "",
    timeout_s: float = PLAN_TIMEOUT_S,
) -> dict:
    """grasp_plan.py on the look, both hands' corrections given; the answer condensed."""
    look = safe_name(look, "look")
    name = safe_name(name, "name")
    if side not in SIDES:
        raise LaneError("side must be right, left or auto")
    u, v = check_point(point_uv)
    edge = check_edge(edge)
    looks_dir = scratch_dir(root)
    if not (looks_dir / f"{look}_rgb.jpg").exists():
        raise LaneError(f"no look {look!r} under {looks_dir}: grasp_look first")
    argv = plan_argv(python, looks_dir, look, (u, v), name, side, edge)
    t0 = time.monotonic()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, cwd=str(REPO))
    except subprocess.TimeoutExpired as exc:
        raise LaneError(f"the planner took more than {timeout_s:.0f} s and was stopped") from exc
    text = (r.stdout or "") + "\n" + (r.stderr or "")
    work = looks_dir / f"{look}_plan"
    plan = work / f"{name}_plan.json"
    out = {
        "ok": r.returncode == 0 and plan.exists(),
        "seconds": round(time.monotonic() - t0, 1),
        "summary": summarize(text),
        "plan": str(plan) if plan.exists() else None,
        "preview": str(work / f"{name}_plan_preview.jpg")
        if (work / f"{name}_plan_preview.jpg").exists()
        else None,
        "mask_picture": str(work / f"{name}_sam.jpg")
        if (work / f"{name}_sam.jpg").exists()
        else None,
        "nochain_picture": str(work / f"{name}_nochain.jpg")
        if (work / f"{name}_nochain.jpg").exists()
        else None,
        "stance": "",
    }
    if not out["ok"]:
        out["stance"] = stance_hint(object_centre(work / f"{name}_cloud.npz"), side)
        if not out["summary"]:
            tail = text.strip().splitlines()[-4:]
            out["summary"] = [s[:420] for s in tail] or [f"the planner exited {r.returncode}"]
    return out


def post_params(
    plan_path: Path, q_live: list[float], mode: str = "chain"
) -> tuple[dict, list[str]]:
    """The poster's rebuild of a plan on the live joints (grasp_post.build) with its waist rule;
    returns upper_body's params and the poster's lines, or raises LaneError in its words."""
    if mode not in MODES:
        raise LaneError("mode must be chain or reach")
    if str(GRASP_DIR) not in sys.path:
        sys.path.insert(0, str(GRASP_DIR))
    import grasp_post as gpost  # noqa: PLC0415 — the poster lives beside the planner

    from capra.device import upper_body as ub

    try:
        plan = json.loads(Path(plan_path).read_text())
    except (OSError, ValueError) as exc:
        raise LaneError(f"the plan could not be read: {exc}") from exc
    fault = gpost.look_fault(plan)
    if fault:
        raise LaneError(fault)
    if len(q_live) != 17:
        raise LaneError("the live joints are not the 17 upper-body joints")
    dev = np.abs(np.asarray(q_live, float) - np.asarray(plan["q0"], float))
    waist = float(dev[:3].max())
    lines = [
        f"live joints differ from the plan's start by at most {dev.max():.3f} rad "
        f"(waist {waist:.3f})"
    ]
    if waist > gpost.WAIST_REFUSE_RAD:
        raise LaneError(
            f"the waist has moved {waist:.3f} rad since the look (more than "
            f"{gpost.WAIST_REFUSE_RAD}): the targets were measured in a torso frame that has "
            "turned — take a new look and plan again"
        )
    if waist > gpost.WAIST_WARN_RAD:
        lines.append(
            f"*** the waist has moved {waist:.3f} rad since the look, about {waist * 300:.0f} mm "
            "at 0.3 m: a new look would be safer"
        )
    try:
        params, built = gpost.build(plan, list(map(float, q_live)), mode)
    except ub.TrajectoryError as exc:
        raise LaneError(f"the device would refuse it: {exc}") from exc
    except ValueError as exc:
        raise LaneError(f"the planner's own checks on the live joints: {exc}") from exc
    return params, lines + list(built)
