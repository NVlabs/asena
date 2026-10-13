#!/usr/bin/env python3
"""One look + one prompt -> a stage chain ready to post: PRE-GRASP, SLIDE IN, close, LIFT, CARRY.

    uv run --no-sync --with mujoco python backends/g1_real/grasp/grasp_plan.py t3 \\
        --point 717,530 --height 0.02 --name bar [--out plan.json]

    1 look     rgb + stereo depth + body + calibration (points.load_look); `t3` is a prefix under
               --looks (default data/grasp/looks), or a path prefix; --live grabs
               one from the device server first (grab_look.py; it reads only). A look whose
               body sample is more than a second from its frame is refused: the waist, the tilt
               and the start pose would be another moment's than the picture's
               (--stale-body-ok: the robot has not moved between the two)
    2 mask     SAM, prompted by --point u,v / --box x0,y0,x1,y1 / --text "..." (SAM 3), run in
               the SAM interpreter as a subprocess (segment.py); or --mask <png> ready made
    3 cloud    the desk plane, the object in torso_link and its cloud (points.py), the desk's
               near edge (grasp_candidates.find_desk_edge), the things standing next to it. A
               mask that is the desk, the floor or the background is refused here (mask_fault)
    4 grasps   GraspGenX through its own interpreter or its server (grasp_candidates.
               propose_graspgenx: a file protocol), screened with the REAL fingers against the
               desk; or, when GraspGenX cannot run, the GEOMETRIC generator — and it says which
    5 chains   every candidate on the platform's model (grasp_stages.ChainPlanner): multi-start
               IK, the pre-grasp backed off along the approach or sideways, every stage through
               upper_body.trajectory_between + validate; the rooms read with the real fingers'
               reach, where the hand is expected to be; the object held through LIFT and CARRY;
               ranked by room and score
    6 correct  the two corrections (grasp_corrections.json): hand offsets and
               torso shift, as the chosen chain carries them
    7 plan     the plan JSON (it carries the object and its cloud), the stages rebuilt as the poster rebuilds them
               and put through every check again (grasp_stages.verify), and the preview image

WHERE THE OTHER INTERPRETERS ARE (environment; each default is tried in the order given):

    CAPRA_SAM_PYTHON   runs segment.py.        ~/.capra/venvs/sam/bin/python (the Mac),
                                               $CAPRA_PY, $CAPRA_HOME/.venv/bin/python (Thor)
    CAPRA_SAM_MODEL    the SAM weights' name in CAPRA_WEIGHTS, or a path   (default sam2.1_b.pt)
    CAPRA_SAM_DEVICE   cuda:0 | mps | cpu                       (default: the best there is)
    CAPRA_WEIGHTS      the weights directory segment.py reads   (default ~/.capra/weights)
    CAPRA_GGX_PYTHON, CAPRA_GGX_ASSETS, CAPRA_GGX_SERVER, CAPRA_GGX_GRIPPER, CAPRA_GGX_TIMEOUT
                       GraspGenX: grasp_candidates.graspgenx_settings() has each default
    CAPRA_GRASP_REAL_MODEL  the MuJoCo model the rooms are read on (the real gripper's geometry;
                       default data/grasp/g1_with_yam_real.xml when that
                       file exists, else, or with the value
                       "platform", the platform's model. Either gets, in memory, one box for
                       the real fingers over their whole travel (our own numbers): never the
                       platform's jaws as they are, which end 17 mm short of the fingers)

This process needs numpy, OpenCV and mujoco (the repo's venv plus `--with mujoco`); torch stays
in the two other interpreters. It commands nothing: posting the chain is a person's step
(grasp_post.py).

WHAT IT WRITES, into --work (default <look>_plan/): <name>_mask.png, <name>_sam.jpg,
<name>_cloud.npz (`points`, `scene`), <name>_ggx/ (the protocol's files: ggx_request.json,
ggx_cloud.npz, ggx_grasps.npz), <name>_candidates.json (every candidate and what became of it),
<name>_plan.json (or --out) and its _preview.jpg beside it. Exit 0 with a plan; 1 when no
candidate gives a valid chain (the candidates file says why each failed, <name>_nochain.jpg shows
the three that came nearest; when not one candidate was built, the line says why instead); 2 for
a bad argument, an unreadable look, a look whose body sample is not its frame's, or a refused
prompt — a mask that is not one thing included.

RANKING. A chain's room is the least of: its arm's room to the robot's own body, twice its room
to the desk and the neighbours, and the carry's room (the held
object's included). merit = min(room, 30 mm) / 30 + the candidate's score, and of two equal
merits the higher score. Room first, because the hand lands 1-2 cm from its command; --pick N
takes the N-th instead of the best.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import grasp_candidates as gc  # noqa: E402
import yam_graspgenx as yg  # noqa: E402

SCHEMA = "capra.grasp_plan/1"
DEFAULT_LOOKS = "data/grasp/looks"
DEFAULT_REAL_MODEL = "data/grasp/g1_with_yam_real.xml"
CORRECTIONS = HERE / "grasp_corrections.json"
ROOM_CAP_MM = 30.0
GRIPPER_WIDTH_MM = (3.0, 91.0)  # capra/device/tools.py: the jaws' travel the service accepts
STEPS = ("look", "mask", "cloud", "grasps", "chains", "correct", "plan")
STAGE_KEYS = ("PRE-GRASP", "GRASP", "LIFT")
#: a mask over this share of the frame is not one thing on a desk. Measured on a recorded look
#: (1280x800): the bar's mask is 0.7 % of the frame and the paper cup's 1.2 %; a point on the
#: desk returned 33 % of it, a point on the carpet 28 %
MAX_MASK_SHARE = 0.10
#: ...and neither is a mask whose fitted thing is longer than this (a strip of the desk's rim, a
#: shadow): nothing this gripper is sent for on a desk is
MAX_THING_M = 0.40


class Refused(Exception):
    """The run cannot go on; str(err) is the line for the person, .code the exit status."""

    def __init__(self, text: str, code: int = 2):
        super().__init__(text)
        self.code = code


def say(step: str, text: str) -> None:
    print(f"[{STEPS.index(step) + 1}/{len(STEPS)} {step}] {text}", flush=True)


def numbers(text, n: int, what: str) -> list[float]:
    """ "717,530" or "717 530" -> [717.0, 530.0]; ValueError when it is not n numbers."""
    try:
        vals = [float(v) for v in str(text).replace(",", " ").split()]
    except ValueError:
        vals = []
    if len(vals) != n:
        raise ValueError(f"{what} takes {n} numbers (u,v — commas or spaces), got {text!r}")
    return vals


def merit(room_mm: float, score: float) -> float:
    """What the chains are ranked by: min(room, ROOM_CAP_MM) / ROOM_CAP_MM + score."""
    return min(max(float(room_mm), 0.0), ROOM_CAP_MM) / ROOM_CAP_MM + float(score)


def close_width_mm(cand: dict) -> float:
    """The width a close is expected to stop at: what the jaws close down to (the generator's
    own number, else the object's extent between the pads) less 2 mm of squeeze, inside the
    jaws' travel."""
    w = cand.get("expect_width_m") or cand.get("width_m") or 0.0
    lo, hi = GRIPPER_WIDTH_MM
    return float(min(hi, max(lo, round(w * 1000.0 - 2.0))))


def card_summary(name: str, label: str, limit: int = 95) -> str:
    """The chain's line for the person's cards: "GRASP the <name>: <which grasp>", at most
    `limit` characters."""
    return f"GRASP the {name}: {label.replace(' from square to the edge', '')}"[:limit]


def size_text(info: dict) -> str:
    """ "113 x 37 x 20 mm": the fitted thing's length, width and height (classify()'s dict)."""
    return " x ".join(f"{info[k] * 1000:.0f}" for k in ("length_m", "width_m", "height_m")) + " mm"


def mask_fault(mask, info: dict | None = None) -> str | None:
    """Why a mask is not ONE thing the gripper could be sent for, or None when it may be one:
    it covers more than MAX_MASK_SHARE of the frame, or the thing fitted to it
    (grasp_candidates.classify()'s dict; None when nothing could be fitted) is longer than
    MAX_THING_M. A prompt that lands on the desk, the floor or a wall gives such a mask, and no
    generator can say so: they answer "no candidates". The text is the facts; the caller adds
    what to do."""
    px, share = int(np.count_nonzero(mask)), float(np.mean(mask))
    longest = None if info is None else max(info[k] for k in ("length_m", "width_m", "height_m"))
    if share <= MAX_MASK_SHARE and (longest is None or longest <= MAX_THING_M):
        return None
    text = f"the mask is {px} px, {share:.0%} of the frame"
    if info is not None:
        text += f", and the thing it gives measures {size_text(info)}"
    return text


def no_candidates_text(name: str, info: dict, ctx: dict, picture: str) -> str:
    """NO CHAIN's reason when not ONE candidate was built: what each generator answered, whether
    any side of the thing fits the jaws, and where to see what the mask took. (The candidates
    file is empty then: there is nothing in it to point at.)"""
    said = []
    fun = ctx.get("funnel")
    if fun is not None:
        said.append(
            f"GraspGenX gave {fun['proposals']} proposals and the screen kept {fun['kept']}"
        )
    elif ctx.get("ggx_off"):
        said.append(f"GraspGenX did not run ({ctx['ggx_off']})")
    geo = ctx.get("geo")
    if geo is not None:
        built = (
            f"built {geo['built']}, none of which holds the object clear of the desk and the "
            "neighbours"
            if geo["built"]
            else "offered none"
        )
        why = "; ".join(geo["why"])
        said.append(f"the geometric generator {built}" + (f" ({why})" if why else ""))
    jaws = gc.PAD_GAP_M * 1000
    fits = min(info[k] for k in ("length_m", "width_m", "height_m")) * 1000 <= jaws
    return (
        f"not one grasp candidate was built for the {name} ({size_text(info)}), so nothing was "
        f"tried on the arm: {'; '.join(said) or 'no generator ran'}. "
        + ("" if fits else f"No side of it fits the {jaws:.0f} mm jaws. ")
        + f"Is the mask the object? {picture} shows what it took; another pixel or a box "
        "(--box) changes it"
    )


def choose_corrections(paths, side: str, hand: bool = True, shift: bool = True):
    """The corrections file measured on the hand that plans: each file names its
    "side" (right unless it says); of the files given, the first for `side` is used; with none for
    it the plan goes uncorrected and says so. Returns (doc, path, note_or_None)."""
    paths = [str(p) for p in (paths or [str(CORRECTIONS)])]
    docs = [(p, load_corrections(p, hand=hand, shift=shift)) for p in paths]
    for p, d in docs:
        if d.get("side", "right") == side:
            return d, p, None
    p = paths[0]
    measured_on = docs[0][1].get("side", "right")
    return (
        load_corrections(p, hand=False, shift=False),
        p,
        f"the {side.upper()} hand: no hand offsets and no torso shift — none of the corrections "
        f"files given was measured on it ({Path(p).name} is the {measured_on} hand's): "
        "read the landing of its first reach before a close",
    )


def load_corrections(path, hand: bool = True, shift: bool = True) -> dict:
    """grasp_corrections.json (or another file of its shape) with either part switched off."""
    doc = json.loads(Path(path).expanduser().read_text())
    if not hand:
        doc.setdefault("hand_offsets", {})["enabled"] = False
    if not shift:
        doc.setdefault("torso_shift", {})["enabled"] = False
    return doc


def _plain(v):
    """numpy -> lists and numbers, recursively (for json.dumps)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


# ──────────── SAM in its own interpreter ────────────


def sam_settings(env=None) -> dict:
    """The SAM interpreter, model and device from the environment (the module's docstring)."""
    env = os.environ if env is None else env
    home = Path(env.get("HOME", str(Path.home())))
    capra_home = Path(env.get("CAPRA_HOME") or "/home/unitree/capra")
    tries = (
        home / ".capra/venvs/sam/bin/python",
        *([Path(env["CAPRA_PY"]).expanduser()] if env.get("CAPRA_PY") else []),
        capra_home / ".venv/bin/python",  # the Thor's runtime venv carries SAM
    )
    if env.get("CAPRA_SAM_PYTHON"):
        python = Path(env["CAPRA_SAM_PYTHON"]).expanduser()
    else:
        python = next((p for p in tries if p.exists()), None)
    return {
        "python": python,
        "model": env.get("CAPRA_SAM_MODEL") or "sam2.1_b.pt",
        "device": env.get("CAPRA_SAM_DEVICE") or None,
    }


def sam_command(image, mask_path, overlay, settings: dict, *, points, negs, box, text) -> list[str]:
    """segment.py's command line for one prompt."""
    cmd = [str(settings["python"]), str(HERE / "segment.py"), "--image", str(image)]
    for p in points or []:
        cmd += ["--point", f"{p[0]:g}", f"{p[1]:g}"]
    for p in negs or []:
        cmd += ["--neg", f"{p[0]:g}", f"{p[1]:g}"]
    if box:
        cmd += ["--box", *[f"{v:g}" for v in box]]
    if text:
        cmd += ["--text", text]
    cmd += ["--model", str(settings["model"]), "--out", str(mask_path), "--overlay", str(overlay)]
    if settings.get("device"):
        cmd += ["--device", str(settings["device"])]
    return cmd


def run_sam(image: Path, work: Path, name: str, settings: dict, **prompt):
    """segment.py in the SAM interpreter: (mask (H, W) bool, the JSON it printed, seconds).
    Refused, in segment.py's own words, when it refuses the prompt or cannot start."""
    import cv2

    if settings["python"] is None or not Path(settings["python"]).exists():
        raise Refused(
            "no SAM interpreter: set CAPRA_SAM_PYTHON (looked for ~/.capra/venvs/sam/bin/python, "
            "$CAPRA_PY and $CAPRA_HOME/.venv/bin/python), or give a ready --mask"
        )
    mask_path, overlay = work / f"{name}_mask.png", work / f"{name}_sam.jpg"
    cmd = sam_command(image, mask_path, overlay, settings, **prompt)
    t0 = time.time()
    mask_path.unlink(missing_ok=True)
    # ultralytics probes the network at import and pip-installs what it misses, unless told not
    # to: neither is wanted on the Thor (its venv runs six stack units), and the weights are local
    env = {**os.environ}
    env.setdefault("YOLO_OFFLINE", "true")
    env.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"SAM did not run ({cmd[0]}): {exc}") from exc
    if run.returncode != 0 or not mask_path.exists():
        tail = " | ".join((run.stderr or run.stdout).strip().splitlines()[-2:])
        raise Refused(f"segment.py exited {run.returncode}: {tail[:500]}")
    info = {}
    for line in reversed(run.stdout.strip().splitlines()):
        if line.startswith("{"):
            info = json.loads(line)
            break
    return cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0, info, time.time() - t0


# ──────────── the scene for the platform's validator ────────────


#: the device takes SCENE_MAX_OBJECTS (16) boxes: the desk and these
NEIGHBOUR_BOX_CAP = 15


def partition_clusters(
    clusters: list, cap: int = NEIGHBOUR_BOX_CAP, min_pts: int = 16, min_part: int = 8
) -> list:
    """Split the neighbour clusters into tighter point sets, up to `cap` of them (the
    planner's scene): one box round a whole cluster spans the empty space between its surfaces (a
    coffee machine's cluster boxed 82 % of the can beside it). Greedy: cut, at a quartile of one axis, the set whose split removes the most padded
    bounding-box volume; stop when no cut helps, a part would hold fewer than `min_part` points,
    or the cap is reached. Every point stays in some part — nothing seen is dropped."""
    parts = [np.asarray(c, float) for c in clusters if len(c)]
    while len(parts) < cap:
        best = None
        for index, pts in enumerate(parts):
            if len(pts) < min_pts:
                continue
            before = float(np.prod(np.ptp(pts, axis=0) + 0.005))
            for axis in range(3):
                for q in (0.25, 0.5, 0.75):
                    cut = np.quantile(pts[:, axis], q)
                    left, right = pts[pts[:, axis] <= cut], pts[pts[:, axis] > cut]
                    if min(len(left), len(right)) < min_part:
                        continue
                    after = sum(float(np.prod(np.ptp(x, axis=0) + 0.005)) for x in (left, right))
                    if best is None or before - after > best[0]:
                        best = (before - after, index, left, right)
        if best is None or best[0] <= 0:
            break
        _, index, left, right = best
        parts[index : index + 1] = [left, right]
    return parts


def neighbour_boxes(
    clusters: list, q17, desk: gc.Desk, pad_m: float = 0.01, cap: int = NEIGHBOUR_BOX_CAP
):
    """The things standing on the desk as scene boxes (the levelled body frame, turned
    like the desk): each cluster, split into tight parts (partition_clusters), as its
    extent grown by pad_m. The camera saw their near side only, so a box ends where the seen
    surface ends."""
    from capra.device import upper_body as ub

    tf = ub.torso_frame(list(q17))
    P, R = np.array(tf["pos"]), np.array(tf["R"])
    a_b = R @ desk.a
    yaw = math.atan2(a_b[1], a_b[0])
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    out = []
    for k, pts in enumerate(partition_clusters(clusters, cap)[:cap]):
        B = P + pts @ R.T
        uvz = np.stack([B @ u, B @ v, B[:, 2]], axis=1)
        lo = np.percentile(uvz, 1, axis=0) - pad_m
        hi = np.percentile(uvz, 99, axis=0) + pad_m
        c = (lo + hi) / 2
        centre = u * c[0] + v * c[1] + np.array([0.0, 0.0, c[2]])
        out.append(
            {
                "name": f"neighbour{k + 1}",
                "center": [round(float(x), 4) for x in centre],
                "size": [round(float(max(0.01, s)), 4) for s in hi - lo],
                "yaw_deg": round(math.degrees(yaw), 2),
            }
        )
    return out


# ──────────── the preview ────────────

_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_STAGE_INK = (
    ("PRE-GRASP", (0, 200, 255), "1 PRE-GRASP"),
    ("GRASP", (60, 255, 60), "2 SLIDE IN, 3 CLOSE"),
    ("LIFT", (255, 255, 0), "4 LIFT"),
)


def _corners(lo, hi) -> np.ndarray:
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )


def gripper_wireframe() -> list[tuple[np.ndarray, int]]:
    """The open real gripper for drawing, in the wrist frame: (8 corners, line thickness) for
    each finger (thick) and for one box round the carriers and the base (thin)."""
    prims = yg.wrist_primitives(1.0)
    out = []
    body = [p for p in prims if p["kind"] == "box" and not p["link"].startswith("finger_")]
    for p in prims:
        if p["link"].startswith("finger_"):
            out.append((_corners(p["center"] - p["half"], p["center"] + p["half"]), 2))
    lo = np.min([p["center"] - p["half"] for p in body], axis=0)
    hi = np.max([p["center"] + p["half"] for p in body], axis=0)
    out.append((_corners(lo, hi), 1))
    return out


def _picture(look, T, desk: gc.Desk, mask, poses, lines, zoom: float = 1.5):
    """The look with the mask's outline (magenta), the desk's near edge (orange) and the open
    REAL gripper at each of `poses` = [(grip point, R (columns: fingers, jaw, third), colour,
    label)], cropped round them, enlarged, under a header of `lines`."""
    import cv2
    import points as pt

    K, dist = look["K"], look["dist"]
    out = look["image_bgr"].copy()
    H, W = out.shape[:2]

    def px(p):
        uv = pt.project(np.asarray(p, dtype=np.float64).reshape(-1, 3), K, dist, T)
        return np.round(np.nan_to_num(uv, nan=-1e4)).astype(np.int32)

    if mask is not None:
        cs, _ = cv2.findContours(
            np.ascontiguousarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(out, cs, -1, (255, 0, 255), 2, cv2.LINE_AA)
    ys = np.linspace(desk.E[1] - 0.24, desk.E[1] + 0.24, 25)
    line = px(np.array([desk.edge_point(float(y)) for y in ys]))
    cv2.polylines(out, [line.reshape(-1, 1, 2)], False, (0, 140, 255), 2, cv2.LINE_AA)
    seen, labels = [line[8:17]], []
    for g, Rd, col, lab in poses:
        g, Rd = np.asarray(g, float), np.asarray(Rd, float)
        pw = g - Rd @ np.array([gc.GRIP_M, 0.0, 0.0])
        for corners, thick in gripper_wireframe():
            uv = px(pw + corners @ Rd.T)
            seen.append(uv)
            for i, j in _EDGES:
                a, b = (int(v) for v in uv[i]), (int(v) for v in uv[j])
                cv2.line(out, tuple(a), tuple(b), col, thick, cv2.LINE_AA)
        c = px(g)[0]
        cv2.circle(out, (int(c[0]), int(c[1])), 5, col, -1)
        labels.append((lab, c, col))
    if mask is not None:
        vs, us = np.nonzero(mask)
        seen.append(np.array([[us.min(), vs.min()], [us.max(), vs.max()]]))
    allp = np.clip(np.vstack(seen), [0, 0], [W - 1, H - 1])
    x0, y0 = np.clip(allp.min(axis=0) - 70, 0, [W - 1, H - 1])
    x1, y1 = np.clip(allp.max(axis=0) + 70, 0, [W - 1, H - 1])
    if x1 - x0 < 560:
        mid = (x0 + x1) // 2
        x0, x1 = max(0, mid - 280), min(W - 1, mid + 280)
    font = cv2.FONT_HERSHEY_SIMPLEX
    used = []
    for lab, c, col in labels:
        pos = np.array([c[0] + 14, c[1] - 12])
        pos[0] = int(np.clip(pos[0], x0 + 4, max(x0 + 4, x1 - 250)))
        pos[1] = int(np.clip(pos[1], y0 + 20, y1 - 8))
        while any(abs(pos[1] - u[1]) < 22 and abs(pos[0] - u[0]) < 230 for u in used):
            pos[1] += 24
        used.append(pos.copy())
        for th, cc in ((4, (0, 0, 0)), (2, col)):
            cv2.putText(out, lab, (int(pos[0]), int(pos[1])), font, 0.6, cc, th, cv2.LINE_AA)
    crop = np.ascontiguousarray(out[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1])
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    rows = []
    for text in lines:  # wrapped to the picture's width, word by word
        row = ""
        for word in text.split():
            trial = f"{row} {word}".strip()
            if row and cv2.getTextSize(trial, font, 0.5, 1)[0][0] > crop.shape[1] - 16:
                rows.append(row)
                row = word
            else:
                row = trial
        rows.append(row)
    head = np.zeros((8 + 20 * len(rows), crop.shape[1], 3), np.uint8)
    for k, text in enumerate(rows):
        cv2.putText(head, text, (8, 20 + 20 * k), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, crop]) if rows else crop


def draw_preview(look, T, plan, obj, desk: gc.Desk, mask=None, lines=(), zoom: float = 1.5):
    """The chosen chain on the look's own frame: the open REAL gripper where it should END the
    pre-grasp (orange), the grasp (green) and the lift (blue-green) — at the SCENE positions,
    that is where it will sit against the desk and the object (the torso shift moves the numbers
    the arm is given, not this picture) —, the mask's outline (magenta), the desk's near edge
    (orange line). `lines`: the text rows of the header."""
    Rd = np.array(plan["R_des"])
    scene = plan.get("desired_scene") or plan["desired"]
    poses = [(scene[key], Rd, col, lab) for key, col, lab in _STAGE_INK]
    return _picture(look, T, desk, mask, poses, lines, zoom)


def draw_misses(look, T, cands: list[dict], desk: gc.Desk, mask=None, lines=(), zoom: float = 1.5):
    """When no chain was found: the grasp poses that came nearest (red), on the same picture, so
    a person sees where the gripper would have had to be."""
    poses = []
    for k, c in enumerate(cands):
        R, _p = gc.wrist_frame(c["grip"], c["fingers"], c["jaw"])
        poses.append((c["grip"], R, (40, 40, 255), f"no chain {k + 1}"))
    return _picture(look, T, desk, mask, poses, lines, zoom)


# ──────────── the steps ────────────


def step_look(a) -> dict:
    """1: the look's files, the calibration, the start pose, the work directory."""
    import grab_look
    import points as pt

    from capra.device import upper_body as ub

    looks = Path(a.looks) if Path(a.looks).is_absolute() else REPO / a.looks
    prefix = Path(a.look).expanduser()
    bare = not prefix.is_absolute() and len(prefix.parts) == 1
    if bare and not Path(str(prefix) + "_rgb.jpg").exists():
        prefix = looks / a.look  # a name: under --looks (a path, or a look right here, is itself)
    if a.live:
        from capra.device.client import Robot

        there = grab_look.existing(prefix)
        if there:
            raise Refused(
                f"--live would overwrite a look that exists ({', '.join(there)} in "
                f"{prefix.parent}): name a new one"
            )
        try:
            info = grab_look.grab(
                Robot(a.live, timeout_s=20.0), prefix, a.seq, a.run, stale_body_ok=a.stale_body_ok
            )
        except grab_look.LookError as exc:
            raise Refused(str(exc)) from exc
        for w in info["warnings"]:
            print(f"*** {w}", file=sys.stderr)
    try:
        look = pt.load_look(prefix)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:  # a grab cut short too
        raise Refused(f"cannot read the look {prefix}: {exc}") from exc
    # the body sample must be the frame's: the waist, the tilt and q0 come from it, and nothing
    # downstream can tell (the poster's waist guard compares the live joints with this sample)
    gap = look["body_gap_s"]
    stale = grab_look.body_gap_fault(gap)
    if stale and not a.stale_body_ok:
        raise Refused(
            f"the look {prefix.name}: {stale}. Take a new look (grab_look.py, or --live without "
            "--seq) and pick the pixel on its picture; or, when the robot has not moved between "
            "the frame and the body sample, repeat with --stale-body-ok"
        )
    calib = a.calib
    if calib is None:
        tries = [
            Path(str(prefix) + "_calib.json"),
            prefix.parent / "viz_calib.json",
            prefix.parent.parent / "viz_calib.json",
        ]
        calib = next((p for p in tries if p.exists()), None)
        if calib is None:
            raise Refused(
                "no calibration: give --calib (looked for " + ", ".join(map(str, tries)) + ")"
            )
    try:
        T = pt.load_calib(calib)
    except (OSError, ValueError, KeyError) as exc:
        raise Refused(f"cannot read the calibration {calib}: {exc}") from exc
    work = Path(a.work) if a.work else Path(str(prefix) + "_plan")
    work.mkdir(parents=True, exist_ok=True)
    img, depth = look["image_bgr"], look["depth_m"]
    paired = "at an unknown time from the frame" if gap is None else f"{gap:+.2f} s from the frame"
    if stale:
        paired += " — OVER THE LIMIT, accepted on --stale-body-ok"
    say(
        "look",
        f"{prefix.name}: {img.shape[1]}x{img.shape[0]}, depth on {(depth > 0).mean():.0%} of it "
        f"(geometry {look['geometry']}), waist {np.round(look['waist'], 3).tolist()} rad (the "
        f"body sample {paired}), calibration {Path(calib).name}; working in {work}",
    )
    return {
        "prefix": prefix,
        "look": look,
        "T": T,
        "q0": [float(look["body"]["q"][i]) for i in ub.UB_FROM_BODY],
        "work": work,
        "body_gap_s": gap,
        "stale_body": stale,
    }


def step_mask(a, ctx: dict, prompt: dict) -> None:
    """2: the object's mask, from SAM or given."""
    import cv2

    shape = ctx["look"]["depth_m"].shape
    if a.mask:
        mask = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != shape:
            raise Refused(f"--mask {a.mask} is not a {shape[1]}x{shape[0]} image")
        mask = mask > 0
        cv2.imwrite(str(ctx["work"] / f"{a.name}_mask.png"), mask.astype(np.uint8) * 255)
        ctx["sam"] = {"source": str(a.mask)}
        ctx["mask_picture"] = str(a.mask)
        say("mask", f"given ({a.mask}): {int(mask.sum())} px")
    else:
        s = sam_settings()
        if a.sam_model:
            s["model"] = a.sam_model
        rgb = Path(str(ctx["prefix"]) + "_rgb.jpg")
        mask, info, dt = run_sam(rgb, ctx["work"], a.name, s, **prompt)
        ctx["sam"] = info
        ctx["mask_picture"] = str(ctx["work"] / f"{a.name}_sam.jpg")
        asked = [
            f"point {prompt['points']}" if prompt["points"] else "",
            f"box {prompt['box']}" if prompt["box"] else "",
            f"text {prompt['text']!r}" if prompt["text"] else "",
        ]
        say(
            "mask",
            f"SAM {info.get('model', s['model'])} on {info.get('device', '?')} for "
            f"{', '.join(filter(None, asked))}: score {info.get('score', float('nan')):.2f}, "
            f"{int(mask.sum())} px, bbox {info.get('bbox')} ({s['python']}, {dt:.1f} s)",
        )
    if not mask.any():
        raise Refused("the mask is empty")
    ctx["mask"] = mask


#: a cluster whose points lie mostly inside the object's own footprint (grown by this) and below
#: its top is the OBJECT, not a neighbour: the stereo's returns on a shiny round can land a few
#: centimetres beside its colour mask (a can of chips: 1030 points, 4 cm off,
#: "a thing standing beside it" that every pinch of the can then "hit")
HALO_MARGIN_M = 0.04


def own_halo(clusters: list, obj: dict, margin_m: float = HALO_MARGIN_M) -> tuple[list, int]:
    """(the clusters that are not the object's own halo, how many were)."""
    base = np.asarray(obj["base_centre"], dtype=np.float64)
    r = max(float(obj["extents"][0]), float(obj["extents"][1])) / 2.0 + margin_m
    top = float(obj["height_m"]) + 0.03
    keep, dropped = [], 0
    for c in clusters:
        c = np.asarray(c, dtype=np.float64)
        if not len(c):
            continue
        d = np.hypot(c[:, 0] - base[0], c[:, 1] - base[1])
        inside = (d <= r) & ((c[:, 2] - base[2]) <= top)
        if inside.mean() > 0.5:
            dropped += 1
        else:
            keep.append(c)
    return keep, dropped


def step_cloud(a, ctx: dict) -> None:
    """3: the desk plane, the object, its cloud, the desk's near edge, the neighbours."""
    import points as pt

    look, T, mask = ctx["look"], ctx["T"], ctx["mask"]
    cam = (look["depth_m"], look["K"], look["dist"], T)
    lens = {"K_depth": look.get("K_depth"), "dist_depth": look.get("dist_depth")}
    not_one = (
        "the prompt took the desk, the floor or the background, not one thing to grasp. Give "
        "another pixel ON the object, or a box around it (--box x0,y0,x1,y1); "
        f"{ctx.get('mask_picture', 'the mask')} shows what was taken"
    )
    try:
        radius = {"radius_m": float(a.desk_radius)} if a.desk_radius else {}
        plane = pt.desk_plane(*cam, look["waist"], look["rpy"], near=mask, **radius, **lens)
        obj = pt.mask_to_points(mask, *cam, plane, height_m=a.height, **lens)
    except ValueError as exc:  # PlaneError too
        fault = mask_fault(mask)
        raise Refused(f"{fault}: {not_one} ({exc})" if fault else str(exc)) from exc
    info = gc.classify(obj)
    fault = mask_fault(mask, info)
    if fault:  # before any generator: they would only answer "no candidates"
        raise Refused(f"{fault}: {not_one}")
    cloud = pt.object_cloud(obj, 2048, look["image_bgr"])
    scene = pt.scene_cloud(
        *cam,
        exclude=mask,
        centre=obj["centroid"],
        plane=plane,
        snap_m=0.015,
        image_bgr=look["image_bgr"],
        under=obj,
        **lens,
    )
    pt.save_cloud(ctx["work"] / f"{a.name}_cloud.npz", cloud, scene=scene)
    notes = list(obj["notes"])
    if plane.get("warn"):
        notes.append(plane["warn"])
    if a.edge:
        edge = {"edge_fit": tuple(a.edge), "source": "given"}
    else:
        try:
            edge = gc.find_desk_edge(
                look["image_bgr"], *cam, plane, obj["base_centre"], mask, **lens
            )
        except gc.EdgeError as exc:
            raise Refused(f"{exc} (--edge KE,BE states it instead)") from exc
        if edge["source"] != "image":
            notes.append(
                "the desk's edge is the stereo's own (the image showed no clear step along it): "
                "it can be 2 cm off, and so can the fingers' distance to the desk's face"
            )
    facts = {k: edge[k] for k in ("n_inliers", "rms_mm", "span_y") if k in edge}
    desk = gc.Desk(
        plane["n"],
        plane["c"],
        edge["edge_fit"],
        obj["base_centre"],
        source=edge["source"],
        info=facts,
    )
    oh = gc.overhang(obj, desk)
    if not info["tall"] and oh["E0"] is not None and oh["over_m"] > 0:
        desk = desk.at(oh["E0"])  # the grasp spot: where the object's centre line crosses the edge
    clusters = [] if a.no_neighbours else gc.neighbour_clusters(scene["pc"], desk)
    clusters, halo = own_halo(clusters, obj)
    if halo:
        notes.append(f"{halo} cluster(s) of the object's own returns beside its mask dropped")
    ctx.update(
        plane=plane, obj=obj, cloud=cloud, desk=desk, info=info, overhang=oh, clusters=clusters,
        neighbours=np.vstack(clusters) if clusters else np.zeros((0, 3)), notes=notes,
    )  # fmt: skip
    size = size_text(info)
    if oh["over_m"] > 0 and not info["tall"]:
        where = f"its near end {oh['over_m'] * 100:.1f} cm past the desk's edge"
    else:
        inside = float(desk.depth(obj["base_centre"])) * 100
        where = f"its middle {inside:.1f} cm in from the desk's edge"
    local = (
        "" if plane["local_mm"] is None else f", stereo surface {plane['local_mm']:+.0f} mm from it"
    )
    fit = f" ({edge['n_inliers']} scans, rms {edge['rms_mm']:.1f} mm)" if "rms_mm" in edge else ""
    say(
        "cloud",
        f"desk plane: {plane['source']} ({plane['n_near']} points{local}); {a.name}: {size} by "
        f"{obj['method']} (height {obj['height_source']}), {where}; cloud of {len(cloud['pc'])} "
        f"points ({'a synthetic prism' if cloud['synthetic'] else 'its depth points'}); desk edge "
        f"x = {desk.ke:+.3f} y + {desk.be:.3f} from the {edge['source']}{fit}; "
        f"{len(clusters)} thing(s) standing beside it",
    )


def _geometric(a, ctx: dict, reason: str) -> list[dict]:
    obj, desk = ctx["obj"], ctx["desk"]
    got, why = gc.geometric_candidates(
        obj, desk, short_m=a.short, diameter_m=ctx.get("diameter"), view=ctx["view"]
    )
    gc.measure(got, ctx["cloud"]["pc"], desk, ctx["neighbours"], obj, a.end_margin)
    off_desk = gc.DESK_CLEAR_M - 1e-6
    ok = [
        c
        for c in got
        if c["clear"] and c["free"] and c["on_body"] and c["desk_clear_m"] >= off_desk
    ]
    ctx["notes"].extend(why)
    ctx["geo"] = {"built": len(got), "usable": len(ok), "why": list(why)}
    kinds: dict[str, int] = {}
    for c in ok:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    listed = ", ".join(f"{n} {k}" for k, n in kinds.items()) or "none"
    ctx["how"].append(
        f"GEOMETRIC generator ({reason}): {len(got)} built, {len(ok)} hold the object's body "
        f"clear of the neighbours and the desk ({listed})"
    )
    return ok


def step_grasps(a, ctx: dict) -> None:
    """4: the candidates, from GraspGenX or the geometric generator; says which."""
    obj, desk, cloud, T = ctx["obj"], ctx["desk"], ctx["cloud"], ctx["T"]
    info = ctx["info"]
    ctx["view"] = np.asarray(obj["centroid"]) - T[:3, 3]
    ctx["how"], ctx["funnel"], ctx["ggx_off"], ctx["geo"] = [], None, None, None
    if info["tall"]:
        look = ctx["look"]
        mid = gc.upright_base(obj) + desk.n * (info["height_m"] / 2)
        ctx["diameter"] = gc.silhouette_width(ctx["mask"], mid, look["K"], look["dist"], T, desk.n)
    cands: list[dict] = []
    if a.generator in ("auto", "graspgenx", "both"):
        try:
            prop = gc.propose_graspgenx(cloud["pc"], ctx["work"] / f"{a.name}_ggx")
        except gc.GraspGenXUnavailable as exc:
            if a.generator == "graspgenx":
                raise Refused(f"GraspGenX was asked for and is not available: {exc}") from exc
            ctx["ggx_off"] = str(exc)
            ctx["how"].append(f"GraspGenX NOT AVAILABLE ({exc})")
        else:
            got, fun = gc.screen(
                prop["grasps"], prop["scores"], prop["tags"], cloud["pc"], desk, ctx["neighbours"],
                threshold=a.threshold, short_m=a.short, max_candidates=a.max_candidates,
                obj=obj, end_margin_m=a.end_margin,
            )  # fmt: skip
            cands += got
            ctx["funnel"] = fun
            m = prop["meta"]
            ctx["how"].append(
                f"GraspGenX ({m['mode']}, {m.get('device', 'its server')}, {m['seconds']:.1f} s): "
                f"{fun['proposals']} proposals, {fun['scored']} score >= {a.threshold:g}, "
                f"{fun['straddle']} straddle the object, {fun['free']} clear of the neighbours, "
                f"{fun['off_desk']} with the real fingers off the desk and the pads on its body, "
                f"{fun['kept']} distinct kept"
            )
    if a.generator in ("geometric", "both"):
        cands += _geometric(a, ctx, "asked for")
    elif a.generator == "auto" and ctx["ggx_off"]:
        cands += _geometric(a, ctx, "the FALLBACK: GraspGenX did not run")
    ctx["cands"] = cands
    wide = ctx.get("diameter")
    jaws = (
        f"; it is {wide * 1000:.0f} mm across where the {gc.PAD_GAP_M * 1000:.0f} mm jaws pass"
        if wide
        else ""
    )
    say("grasps", "; ".join(ctx["how"]) + jaws)


def _tally(results: list[tuple[dict, dict]]) -> str:
    """Why the candidates without a chain failed, most frequent first, in a few words."""
    why: dict[str, int] = {}
    for _c, r in results:
        if r["status"] == "ok":
            continue
        reasons = r.get("why") or {}
        top = max(reasons, key=reasons.get) if reasons else r["status"]
        key = f"{r['status']} ({top})"
        why[key] = why.get(key, 0) + 1
    return "; ".join(f"{n} x {k}" for k, n in sorted(why.items(), key=lambda kv: -kv[1])[:4])


def _row(c: dict, res: dict) -> dict:
    """One candidate for <name>_candidates.json: what it is and what became of it."""
    row = _plain({k: v for k, v in c.items() if k != "plan"})
    row["status"] = res["status"]
    row["seconds"] = round(res.get("seconds", 0.0), 2)
    for k in ("why", "approach", "n_poses", "n_chains", "short_mm", "short_deg", "short_judge"):
        if k in res:
            row[k] = res[k]
    if res["status"] == "ok":
        p = res["plan"]
        row.update(
            room=p["room"],
            room_mm=p["score"],
            self_min_mm=p["self_min"],
            pre_grasp=p["pre_grasp"],
            lift=p["lift"],
            carry_mm=p.get("carry_score"),
            carry_fail=p.get("carry_fail"),
        )
    return row


def step_chains(a, ctx: dict) -> None:
    """5: every candidate on the platform's model; the ranked chains."""
    import grasp_stages as gs

    desk, q0 = ctx["desk"], ctx["q0"]
    corr, ctx["corr_path"], note = choose_corrections(
        a.corrections, a.side, hand=not a.no_hand_offsets, shift=not a.no_torso_shift
    )
    if note:
        ctx["notes"].append(note)
    scene = gs.desk_scene(desk, q0) + neighbour_boxes(ctx["clusters"], q0, desk)
    kw = {
        "waist_free": bool(getattr(a, "waist", False)),
        "side": a.side,
        "n_seeds": a.seeds,
        "obj": ctx["obj"],
        "object_points": ctx["cloud"]["pc"],
    }
    # the model the rooms are read on. One that was ASKED for must load; the Mac's local file is
    # used when it is there; otherwise the platform's model. Each gets the real fingers' travel
    # box (never the platform's jaws as they are: they end 17 mm short of the fingers)
    asked = a.clearance_model or os.environ.get("CAPRA_GRASP_REAL_MODEL")
    local = REPO / DEFAULT_REAL_MODEL
    if asked == "platform":  # as on a machine without the file: for an A/B, or the Thor's view
        asked = real = None
    else:
        real = asked or (str(local) if local.exists() else None)
    try:
        planner = gs.ChainPlanner(q0, desk, scene, corr, clearance_model=real, **kw)
    except Exception as exc:  # noqa: BLE001 — a model that does not load
        if asked or real is None:
            raise Refused(
                f"the clearance model {real or 'of the platform'} did not load: {exc}"
            ) from exc
        ctx["notes"].append(
            f"the local real-gripper model {real} did not load ({exc}): the rooms are read on "
            "the platform's model with the real fingers' travel box added"
        )
        real = None
        planner = gs.ChainPlanner(q0, desk, scene, corr, **kw)

    def run(group: list[dict]) -> list[tuple[dict, dict]]:
        out = []
        for i, c in enumerate(group):
            r = planner.plan(c)
            out.append((c, r))
            if a.verbose:
                if r["status"] == "ok":
                    extra = f"room {r['plan']['score']} mm, pre-grasp {r['plan']['pre_grasp']}"
                else:
                    extra = str(r.get("why"))[:110]
                print(
                    f"      {i + 1:2d}/{len(group)} {c['score']:.2f} {c['label'][:58]:58s} "
                    f"{r['status']:11s} {extra} [{r['seconds']:.1f} s]",
                    flush=True,
                )
        return out

    t0 = time.time()
    results = run(ctx["cands"])
    none_ok = not any(r["status"] == "ok" for _c, r in results)
    if a.generator == "auto" and not ctx["ggx_off"] and none_ok:
        more = _geometric(a, ctx, "the FALLBACK: none of GraspGenX's candidates gave a valid chain")
        say("grasps", ctx["how"][-1])
        ctx["cands"] += more
        results += run(more)
    ok = [(c, r["plan"]) for c, r in results if r["status"] == "ok"]

    def order(cp):  # merit to two decimals; equal merits: the higher score first
        return (-round(cp[0]["merit"], 2), -cp[0]["score"])

    for c, p in ok:
        c["merit"] = merit(p["score"], c["score"])
    ok.sort(key=order)
    want = max(a.carry_top, a.pick)
    final = []
    for c, p in ok:
        if len(final) >= want:
            break
        if planner.carry(p) is not None:
            p["room_mm"] = min(p["score"], p["carry_score"])
            c["merit"] = merit(p["room_mm"], c["score"])
            final.append((c, p))
    final.sort(key=order)
    table = {
        "look": str(ctx["prefix"]),
        "name": a.name,
        "generator": ctx["how"],
        "funnel": ctx["funnel"],
        "desk": desk.json(),
        "scene": scene,
        "candidates": [_row(c, r) for c, r in results],
    }
    ctx["table"] = ctx["work"] / f"{a.name}_candidates.json"
    ctx["table"].write_text(json.dumps(table, default=float))
    n_reach = sum(1 for _c, r in results if r["status"] != "unreachable")
    on = "the real gripper's model" if real else planner.clearance
    line = (
        f"{len(results)} candidates in {time.time() - t0:.0f} s: {n_reach} reachable (a clean IK "
        f"pose at the grasp), {len(ok)} valid through PRE-GRASP / SLIDE IN / LIFT, {len(final)} of "
        f"the best {min(len(ok), want)} with a CARRY; rooms read on {on}"
    )
    if len(ok) < len(results):
        line += f"; the others: {_tally(results)}"
    say("chains", line)
    ctx.update(corr=corr, real=real, scene=scene, planner=planner, ok=ok, final=final)
    if not final:
        if ok:
            first = ok[0][1].get("carry_fail")
            why = f"{len(ok)} candidates reach and lift, none has a valid CARRY ({first})"
        elif not results:
            why = no_candidates_text(a.name, ctx["info"], ctx, ctx.get("mask_picture", "the mask"))
        else:
            why = f"no candidate gives a valid chain ({ctx['table']} has each one's reason)"
            short = [(r["short_mm"] + r["short_deg"], c, r) for c, r in results if "short_mm" in r]
            if short and n_reach == 0:
                _, c, r = min(short, key=lambda t: t[0])
                why += (
                    f". OUT OF REACH from where the robot stands: the nearest miss is "
                    f"'{c['label']}', the grip point {r['short_mm']:.0f} mm and the gripper "
                    f"{r['short_deg']:.0f} deg from the pose, the arm then "
                    f"{'clear' if r['short_judge'] == 'ok' else 'in ' + r['short_judge']}; grip "
                    f"point wanted at {np.round(c['grip'], 3).tolist()} (torso frame)"
                )
        ranked = sorted(
            results,
            key=lambda cr: (
                cr[1]["status"] == "unreachable",
                cr[1].get("short_mm", 0.0) + cr[1].get("short_deg", 0.0),
                -cr[0]["score"],
            ),
        )
        if ranked:
            import cv2

            shot = ctx["work"] / f"{a.name}_nochain.jpg"
            lines = (
                f"{a.name} ({ctx['prefix'].name}): NO CHAIN. In red, the grasp poses that came "
                "nearest:",
                *(f"{k + 1}: {c['label']} - {r['status']}" for k, (c, r) in enumerate(ranked[:3])),
            )
            image = draw_misses(
                ctx["look"], ctx["T"], [c for c, _r in ranked[:3]], desk, ctx["mask"], lines
            )
            cv2.imwrite(str(shot), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            why += f"; picture {shot}"
        raise Refused(f"NO CHAIN: {why}", code=1)
    for k, (c, p) in enumerate(final):
        desk_mm = min(v["desk"] for v in p["room"].values())
        print(
            f"      #{k + 1} merit {c['merit']:.2f} (room {p['room_mm']} mm, score "
            f"{c['score']:.2f}) | {c['label']} | pre-grasp {p['pre_grasp']} | lift {p['lift']} | "
            f"rooms mm: own body "
            f"{p['self_min']}, desk {desk_mm}, carry {p['carry_score']}",
            flush=True,
        )
    for c, p in final[:1]:
        if p.get("carry_warning"):
            print(f"      *** CARRY: {p['carry_warning']}", flush=True)
    if a.pick > len(final):
        raise Refused(f"--pick {a.pick}, and only {len(final)} chains are ranked")
    ctx["cand"], ctx["plan"] = final[a.pick - 1]


def step_correct(a, ctx: dict) -> None:
    """6: what the two corrections did to the chosen chain."""
    plan, corr = ctx["plan"], ctx["corr"]
    hand, shift = corr.get("hand_offsets") or {}, corr.get("torso_shift") or {}

    def delta(a_, b_, k):
        return 1000.0 * (np.array(plan[a_][k]) - np.array(plan[b_][k]))

    moved = ", ".join(
        f"{k} {np.linalg.norm(delta('desired', 'desired_scene', k)):.0f} mm" for k in STAGE_KEYS
    )
    asked = ", ".join(
        f"{k} {np.round(delta('commanded', 'desired', k)).astype(int).tolist()}" for k in STAGE_KEYS
    )
    say(
        "correct",
        f"torso shift {'ON' if shift.get('enabled', True) else 'OFF'}: where the grip should read "
        f"moved {moved} (toward the desk and to the robot's left); hand offsets "
        f"{'ON' if hand.get('enabled', True) else 'OFF'}: commanded minus desired {asked} mm "
        f"(torso frame); {Path(ctx['corr_path']).name}, measured {corr.get('measured', '?')}",
    )


def step_plan(a, ctx: dict) -> Path:
    """7: the plan JSON, its check as the poster rebuilds it, the preview."""
    import cv2
    import grasp_stages as gs
    import points as pt

    from capra.device import upper_body as ub

    cand, plan, desk, obj = ctx["cand"], ctx["plan"], ctx["desk"], ctx["obj"]
    corr, notes = ctx["corr"], ctx["notes"]
    hand = corr.get("hand_offsets") or {}
    width = close_width_mm(cand)
    spare = (gc.PAD_GAP_M - (cand.get("expect_width_m") or cand.get("width_m") or 0.0)) / 2
    if spare < 0.010:
        notes.append(
            f"the open jaws leave {spare * 1000:.0f} mm either side of the {a.name}; the hand "
            "lands 1-2 cm from its command"
        )
    gap = ctx.get("body_gap_s")
    if ctx.get("stale_body"):
        notes.append(
            f"the look's body sample is {'an unknown time' if gap is None else f'{gap:+.1f} s'} "
            "from its frame, accepted on --stale-body-ok: the waist, the tilt and the start pose "
            "are that sample's, and the poster's waist guard compares with it, not with the "
            "frame's moment"
        )
    if float(cand["fingers"] @ desk.n) < -0.7 and float(desk.depth(cand["grip"])) > 0:
        tip = cand["grip"] + cand["fingers"] * (gc.TIP_REAL_M - gc.GRIP_M)
        notes.append(
            f"a pinch from above: the finger ends stop {float(desk.height(tip)) * 1000:.0f} mm "
            "over the desk. Measured on the robot, the hand's height at the grasp was 3-28 mm "
            "from its command before the hand offsets, and those were measured at the edge pinch "
            "only: "
            "read the landing of the pre-grasp before SLIDE IN"
        )
    plan.update(
        schema=SCHEMA,
        obs=ctx["prefix"].name,
        look=str(ctx["prefix"]),
        # the body sample (q0, the waist, the tilt) against the frame the object was seen in
        body_gap_s=gap,
        stale_body_ok=bool(ctx.get("stale_body")),
        waist_planned=bool(getattr(a, "waist", False)),
        name=a.name,
        side=a.side,
        q0=ctx["q0"],
        scene=ctx["scene"],
        E0=desk.E.tolist(),
        a=desk.a.tolist(),
        e=desk.e.tolist(),
        n_t=desk.n.tolist(),
        c_t=desk.c.tolist(),
        edge_fit=[desk.ke, desk.be],
        overhang_m=float(ctx["overhang"]["over_m"]),
        short_m=float(a.short),
        near_end=np.asarray(obj["near_end"]).tolist(),
        bar_axis=np.asarray(obj["axes"][0]).tolist(),
        w=ctx["planner"].w.tolist(),
        R_err=np.eye(3).tolist(),
        comp=1.0 if hand.get("enabled", True) else 0.0,
        shift=0.0,
        close={"name": "close", "gripper": a.side, "width_mm": width},
        # the device cuts a card's line at 160 characters and puts the scene's distances AFTER
        # the summary: a short one leaves them on the card
        summary=card_summary(a.name, cand["label"]),
        description=(
            f"GRASP the {a.name} and bring it back: pre-grasp ({plan['pre_grasp']}), slide the "
            f"open jaws over it, close, lift ({plan['lift']}), "
            + (
                "carry up to a hold in front, clear of the desk, held 4.5 s"
                if plan.get("carry_end") == "hold"
                else "carry back to the arm's side"
                if plan.get("carry_held_clear", True)
                else "carry back the way it came (the arm clear; the object likely meets the desk)"
            )
        ),
        candidate=_plain({k: v for k, v in cand.items() if k != "plan"}),
        generator=ctx["how"],
        object=pt.summary(obj),
        desk=desk.json(),
        corrections=corr,
        clearance_model=ctx["planner"].clearance,
        cloud_npz=str((ctx["work"] / f"{a.name}_cloud.npz").resolve()),
        # the object's points (torso frame of the look, 0.1 mm): the poster repeats the planner's
        # tests of the gripper's way against them, on whatever machine it runs
        object_cloud=np.round(np.asarray(ctx["cloud"]["pc"], dtype=float), 4).tolist(),
        notes=notes,
        ranked=[
            {"label": c["label"], "merit": c["merit"], "score": c["score"], "room_mm": p["room_mm"]}
            for c, p in ctx["final"]
        ],
        made=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    # the chain as the poster will rebuild it, through every check the planner made
    try:
        checked = gs.verify(_plain(plan), clearance_model=ctx["real"])
    except ub.TrajectoryError as exc:
        raise Refused(
            f"NO CHAIN: the chosen chain does not survive the poster's rebuild: {exc}", 1
        ) from exc
    if checked["problems"] or checked["skipped"]:
        raise Refused(
            "NO CHAIN: the chosen chain, rebuilt as the poster rebuilds it, fails the planner's "
            "own checks: " + "; ".join(checked["problems"] + checked["skipped"]),
            1,
        )
    rebuilt = checked["stages"]
    out = Path(a.out) if a.out else ctx["work"] / f"{a.name}_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_plain(plan), default=float))
    desk_mm = min(v["desk"] for v in plan["room"].values())
    lines = (
        f"{a.name} ({ctx['prefix'].name}): {cand['label']}",
        f"score {cand['score']:.2f} ({cand['source']}) | pre-grasp {plan['pre_grasp']} | "
        f"close ~{width:.0f} mm",
        f"rooms mm: own body {plan['self_min']}, desk {desk_mm}, carry {plan['carry_score']} | "
        "drawn where the gripper ENDS each stage against the scene",
        f"look {ctx['prefix'].name}: the body sample "
        + ("at an unknown time from the frame" if gap is None else f"{gap:+.2f} s from the frame")
        + (" - OVER THE LIMIT, accepted on --stale-body-ok" if ctx.get("stale_body") else ""),
    )
    preview = out.with_name(out.stem + "_preview.jpg")
    image = draw_preview(ctx["look"], ctx["T"], plan, obj, desk, ctx["mask"], lines)
    cv2.imwrite(str(preview), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    stages = ", ".join(f"{k} {v['report']['duration_s']:.1f} s" for k, v in rebuilt.items())
    say(
        "plan",
        f"{cand['label']} (score {cand['score']:.2f}, {cand['source']}); close expects "
        f"{width:.0f} mm; rebuilt as the poster rebuilds it on the look's joints and put through "
        f"every check again ({stages}); wrote {out} and {preview}",
    )
    for n in notes:
        print(f"      note: {n}", flush=True)
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser(
        description="one look + a prompt -> a validated grasp chain (plan JSON + preview)",
        epilog="Environment: CAPRA_SAM_PYTHON, CAPRA_SAM_MODEL, CAPRA_SAM_DEVICE, CAPRA_WEIGHTS, "
        "CAPRA_GGX_PYTHON, CAPRA_GGX_ASSETS, CAPRA_GGX_SERVER, CAPRA_GRASP_REAL_MODEL "
        "(the module's docstring says what each is).",
    )
    add = ap.add_argument
    add("look", help="a look's prefix: a name under --looks, or a path prefix")
    add("--looks", default=DEFAULT_LOOKS, help=f"the looks directory (default {DEFAULT_LOOKS})")
    add("--calib", help="calibration JSON (default <look>_calib.json, else viz_calib.json nearby)")
    add("--live", nargs="?", const="http://127.0.0.1:5580", metavar="URL",
        help="grab the look from the device server first (reads only)")  # fmt: skip
    add("--seq", type=int, help="--live: the frame a head_look pinned (its body sample is of "
        "NOW: refused past a second, see --stale-body-ok)")  # fmt: skip
    add("--run", help="--live: the camera run that frame belongs to (with --seq)")
    add("--stale-body-ok", action="store_true",
        help="plan on a look whose body sample is more than a second from its frame: the robot "
        "has not moved between the two (no arm stage, no step, no lean)")  # fmt: skip
    add("--point", action="append", metavar="U,V", help="a pixel ON the object (repeatable)")
    add("--neg", action="append", metavar="U,V", help="a pixel NOT on it (repeatable)")
    add("--box", metavar="X0,Y0,X1,Y1", help="a box around the object, pixels")
    add("--text", help="a phrase (SAM 3 only)")
    add("--mask", help="a ready mask image (non-zero = object) instead of SAM")
    add("--sam-model", help="SAM weights (default CAPRA_SAM_MODEL, else sam2.1_b.pt)")
    add(
        "--height",
        type=float,
        help="the object's known height, m (the stereo cannot measure a flat one)",
    )
    add("--name", default="object", help="the object's name: on the cards and in the file names")
    add("--out", help="the plan JSON (default <work>/<name>_plan.json)")
    add("--work", help="working directory (default <look>_plan/)")
    add("--generator", default="auto", choices=["auto", "graspgenx", "geometric", "both"],
        help="auto: GraspGenX when it runs — the geometric fallback when it does not, or when "
        "none of its candidates gives a chain")  # fmt: skip
    add("--threshold", type=float, default=0.7, help="the GraspGenX score to keep")
    add("--max-candidates", type=int, default=40, help="how many screened candidates get an arm")
    add("--carry-top", type=int, default=4, help="how many of the best chains get a CARRY")
    add("--pick", type=int, default=1, help="take the N-th ranked chain instead of the best")
    add(
        "--short", type=float, default=gc.SHORT_M, help="real finger ends this short of the desk, m"
    )
    add("--end-margin", type=float, default=gc.END_MARGIN_M,
        help="of a long object the pads must reach this far in from its end, m (a wrapper's "
        "sealed end is not the object); 0 turns it off")  # fmt: skip
    add(
        "--edge",
        metavar="KE,BE",
        help="the desk's near edge x = KE*y + BE (torso), instead of finding it",
    )
    add("--desk-radius", type=float, metavar="M",
        help="read the desk's height from the stereo within this radius of the object, m (default "
        "0.25; a dark counter gave 76 points in 25 cm and needed 0.55)")  # fmt: skip
    add("--no-neighbours", action="store_true", help="what stands on the desk is no obstacle")
    add("--corrections", action="append",
        help="a corrections JSON (default grasp_corrections.json); give it once per "
        "hand — each file names its \"side\" (right unless it says) and the hand that plans takes "
        "the file measured on it")  # fmt: skip
    add("--no-hand-offsets", action="store_true", help="command the grip point where it is wanted")
    add("--no-torso-shift", action="store_true", help="take the scene where the look saw it")
    add("--clearance-model",
        help="the MuJoCo model the rooms are read on (default CAPRA_GRASP_REAL_MODEL, else the "
        "local real-gripper model when it exists, else 'platform': the platform's model with "
        "the real fingers' travel box added)")  # fmt: skip
    add(
        "--waist",
        action="store_true",
        help="plan the waist with the arm (grasp_stages.WAIST_RANGE_RAD about the look's)",
    )
    add("--seeds", type=int, default=120, help="IK starts per grasp pose")
    add("--side", default="right", choices=["right", "left", "auto"],
        help="the grasping hand; auto plans the right and, when it has NO CHAIN, the left "
        "(the left plans without the right hand's corrections)")  # fmt: skip
    add("--verbose", action="store_true", help="a line per candidate")
    a = ap.parse_args(argv)
    try:
        prompt = {
            "points": [numbers(p, 2, "--point") for p in a.point or []],
            "negs": [numbers(p, 2, "--neg") for p in a.neg or []],
            "box": numbers(a.box, 4, "--box") if a.box else None,
            "text": a.text,
        }
        a.edge = numbers(a.edge, 2, "--edge") if a.edge else None
    except ValueError as exc:
        ap.error(str(exc))
    if not (prompt["points"] or prompt["box"] or prompt["text"] or a.mask):
        ap.error("give a prompt: --point u,v, --box x0,y0,x1,y1, --text '...', or a ready --mask")
    return a, prompt


def main(argv=None) -> int:
    a, prompt = parse(argv)
    t0 = time.time()
    auto = a.side == "auto"
    if auto:
        a.side = "right"
    try:
        ctx = step_look(a)
        step_mask(a, ctx, prompt)
        step_cloud(a, ctx)
        step_grasps(a, ctx)
        try:
            step_chains(a, ctx)
        except Refused as exc:
            if not auto or not str(exc).startswith("NO CHAIN"):
                raise
            say("chains", "the right hand has no chain; the LEFT hand on the same candidates")
            a.side = "left"
            step_chains(a, ctx)
        step_correct(a, ctx)
        step_plan(a, ctx)
    except Refused as exc:
        text = str(exc)
        print(text if text.startswith("NO CHAIN") else f"REFUSED: {text}", file=sys.stderr)
        return exc.code
    print(f"      done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
