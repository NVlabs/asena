# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""face_geometry — from one look to the numbers a table-top or wall-mounted object needs (coding-agent,
the contact toolkit). Read-only reference: copy what you need into your own skill and adapt it.

A contact task in five numbers: where the object's near FACE is (a vertical plane), where the
TARGET is on it (a box's centre, a lever), where to STAND so the target sits in front of you at
arm's length, which WAYPOINTS get you there, and the target in your BODY frame once you stand there
(the hand targets and the scene boxes for solve_hands / validate / upper_body). Every input comes
from `observe(save_dir=...)`: `points.npz` (xyz_map: the scan in the map frame — x forward at
boot, y RIGHT, z DOWN; pose: [x, y, heading_deg]; floor_z_down: the floor's z) and the panorama
(a thin thing the lidar barely returns — a lever, a box edge — is found in the image and put on
the fitted face here).

Frames (refs/frames.md): the MAP frame is y-right, z-down, heading clockwise; the BODY frame of
hand targets and scene boxes is x forward, y LEFT, z up from the floor. `body_to_map` /
`map_to_body` are the only conversions, and they are here.

    python face_geometry.py --selftest
    python face_geometry.py points.npz --near X Y --mode box  [--band 0.7 1.1] [--depth 0.25]
    python face_geometry.py points.npz --near X Y --mode door [--target-px U V
                                        --pano-size 2880 1440 --tilt PITCH ROLL] [--side right]
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

#: one hand works on the shoulder line: the target at y = -SHOULDER_Y for the right hand,
#: +SHOULDER_Y for the left; two hands (a hug) work centred
SHOULDER_Y = 0.20
#: your toes end this far ahead of your centre (the model, standing): a table edge
#: closer than this is a collision before the hands ever reach the box — stand with the edge at
#: TOE_M + 0.05 or more
TOE_M = 0.14
#: how far behind the object's near face you stand (centre to face) for a two-arm hug: your toes
#: clear the table edge and the wrists, 0.10 m behind the face, land at x ≈ 0.34 (JAWS_ACROSS
#: solves with the wrists 0.30 m in front, 0.85–1.00 m above the floor: README.md)
REACH_M = 0.24
#: with the jaw axes across the body (JAWS_ACROSS), each gripper's outer jaw face sits this far
#: from the wrist axis along the jaw (refs/robot/gripper_yam.json: the fin-ray at 0.059 m, 0.014
#: thick): "faces on the box" puts the wrists at ±(width/2 + FACE_OFF_M)
FACE_OFF_M = 0.073
#: the widest the two wrists solve at the grip distance (x ≈ 0.34, wrists 0.89–0.99 m above the
#: floor): the spread stage never asks for more than this half-gap (a 0.40 m box asked for 0.32 and
#: was refused; measured with an earlier hand model: re-measure it for the YAM grippers)
SPREAD_MAX_HALF_M = 0.30
LEVER_HEIGHT_M = 1.02  # a typical lever; measure yours from the pixel and the plane
PANEL_THICKNESS_M = 0.04
DOOR_HEIGHT_M = 2.05
#: two grippers, fingers forward, their jaw axes across the body so each outer jaw face meets a side
#: of the box — the hug orientation for solve_hands (the jaw is an axis, either sign). In
#: the model it solves with the wrists 0.30 m ahead at 0.85–1.00 m above the floor, not at 0.80
JAWS_ACROSS = {
    "left": {"jaw": [0, 1, 0], "fingers": [1, 0, 0]},
    "right": {"jaw": [0, 1, 0], "fingers": [1, 0, 0]},
}
#: the raise, done ONE STEP BACK from the table (the hanging hands reach 0.19 m ahead): arms out
#: sideways first (fingers down), then up beside the body with the jaws across; propose
#: it with hold=True and take the last step with the pose held. Heights above the soles (
#: the same body poses were written 0.92 and 1.02 before the floor fix)
FINGERS_DOWN = {"left": {"fingers": [0, 0, -1]}, "right": {"fingers": [0, 0, -1]}}
OUT_TARGETS = {"left": [0.06, 0.36, 0.8118], "right": [0.06, -0.36, 0.8118]}
RAISE_TARGETS = {"left": [0.15, 0.30, 0.9118], "right": [0.15, -0.30, 0.9118]}


def body_to_map(bx: float, by: float, heading_deg: float) -> tuple[float, float]:
    """A body-frame offset (x forward, y LEFT) -> map-frame offset (x, y RIGHT), for a robot
    facing `heading_deg` (map heading, clockwise positive)."""
    h = math.radians(heading_deg)
    return bx * math.cos(h) + by * math.sin(h), bx * math.sin(h) - by * math.cos(h)


def map_to_body(dx: float, dy: float, heading_deg: float) -> tuple[float, float]:
    """A map-frame offset from the robot -> body frame (x forward, y LEFT)."""
    h = math.radians(heading_deg)
    return dx * math.cos(h) + dy * math.sin(h), dx * math.sin(h) - dy * math.cos(h)


def fit_face(
    xyz_map: np.ndarray,
    floor_z_down: float,
    near_xy,
    robot_xy,
    radius_m: float = 1.0,
    h_lo: float = 0.3,
    h_hi: float = 1.9,
) -> dict:
    """A VERTICAL plane through the points within `radius_m` (in xy) of `near_xy` and between h_lo
    and h_hi above the floor — a wall, a door, the near face of a box on a table (set the band to
    the box's height so the table edge and the wall behind stay out). Returns {"point": [x, y] on
    the plane nearest near_xy, "normal": [nx, ny] unit, pointing toward `robot_xy` (your side),
    "along": [ax, ay] unit along the face, "s_min"/"s_max": the extent of the points along it
    (from `point`), "h_min"/"h_max": their height band, "n": points used, "rms_m": scatter across
    the plane}. Raises ValueError when fewer than 40 points qualify — look again, or move the
    search point."""
    P = np.asarray(xyz_map, dtype=float).reshape(-1, 3)
    h = float(floor_z_down) - P[:, 2]  # z is DOWN in the map frame
    nx, ny = float(near_xy[0]), float(near_xy[1])
    sel = (np.hypot(P[:, 0] - nx, P[:, 1] - ny) < radius_m) & (h > h_lo) & (h < h_hi)
    Q = P[sel]
    if Q.shape[0] < 40:
        raise ValueError(f"only {Q.shape[0]} points near ({nx:.2f}, {ny:.2f}) in the band")
    xy = Q[:, :2]
    c = xy.mean(axis=0)
    # PCA in the plane of the floor: the long axis is along the face, the short one its normal
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    along = vt[0] / np.linalg.norm(vt[0])
    normal = np.array([-along[1], along[0]])
    to_robot = np.asarray(robot_xy, dtype=float) - c
    if float(normal @ to_robot) < 0:
        normal = -normal
    off = (xy - c) @ normal
    d = float((np.array([nx, ny]) - c) @ normal)
    point = np.array([nx, ny]) - d * normal  # the point on the plane nearest the search point
    s = (xy - point) @ along
    return {
        "point": [round(float(point[0]), 3), round(float(point[1]), 3)],
        "normal": [round(float(normal[0]), 4), round(float(normal[1]), 4)],
        "along": [round(float(along[0]), 4), round(float(along[1]), 4)],
        "s_min": round(float(s.min()), 3),
        "s_max": round(float(s.max()), 3),
        "h_min": round(float(h[sel].min()), 3),
        "h_max": round(float(h[sel].max()), 3),
        "n": int(Q.shape[0]),
        "rms_m": round(float(np.sqrt(np.mean(off**2))), 4),
    }


def point_from_pixel(
    u: float,
    v: float,
    pose,
    plane: dict,
    floor_z_down: float,
    pano_size=(2880, 1440),
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
) -> dict:
    """The map position and height of what you see at pano pixel (u, v) — a lever, a box's edge —
    assuming it lies on the fitted face. Uses the platform's camera model
    (`asena.twin.camera.CameraModel`: the lens 1.47 m up and 0.06 m ahead, yaw offset 180.4°);
    pass the tilt you measured THIS session or the ray is a few degrees off — at 1.5 m that is
    several centimetres. Returns {"xy": [x, y] map, "height_m": above the floor, "range_m": lens
    to target}."""
    from asena.twin.camera import CameraModel

    cam = CameraModel(width=int(pano_size[0]), height=int(pano_size[1]))
    if pitch_deg is not None or roll_deg is not None:
        cam = cam.tilted(float(pitch_deg or 0.0), float(roll_deg or 0.0))
    x0, y0, hdg = float(pose[0]), float(pose[1]), float(pose[2])
    d_body = cam.body_dirs_from_uv(np.array([u]), np.array([v]))[0]  # x fwd, y left, z up
    dxm, dym = body_to_map(d_body[0], d_body[1], hdg)
    d_map = np.array([dxm, dym, -d_body[2]])  # map z is down
    cx, cy = body_to_map(float(cam.position[0]), float(cam.position[1]), hdg)
    c_map = np.array([x0 + cx, y0 + cy, float(floor_z_down) - float(cam.position[2])])
    n = np.array(plane["normal"], dtype=float)
    p = np.array(plane["point"], dtype=float)
    denom = float(n @ d_map[:2])
    if abs(denom) < 1e-6:
        raise ValueError("the pixel's ray runs parallel to the plane")
    t = float(n @ (p - c_map[:2])) / denom
    if t <= 0:
        raise ValueError("the plane is behind the camera along that pixel's ray")
    hit = c_map + t * d_map
    return {
        "xy": [round(float(hit[0]), 3), round(float(hit[1]), 3)],
        "height_m": round(float(floor_z_down) - float(hit[2]), 3),
        "range_m": round(t, 3),
    }


def standing_spot(
    plane: dict,
    target_xy,
    side: str = "center",
    reach_m: float = REACH_M,
    shoulder_y: float = SHOULDER_Y,
) -> dict:
    """Where to stand: facing the face squarely, `reach_m` back from the target, offset along the
    face so the target sits straight ahead ("center", two hands), at body y = -shoulder_y
    ("right", the right hand) or +shoulder_y ("left"). Returns {"x", "y", "heading_deg"} in the
    map frame."""
    f = -np.array(plane["normal"], dtype=float)  # facing INTO the face
    heading = math.degrees(math.atan2(f[1], f[0]))
    lx, ly = body_to_map(0.0, 1.0, heading)  # body LEFT in the map
    left = np.array([lx, ly])
    sgn = {"right": 1.0, "left": -1.0, "center": 0.0}[side]  # the right hand wants it to its right
    pos = np.asarray(target_xy, dtype=float) - f * reach_m + sgn * shoulder_y * left
    return {
        "x": round(float(pos[0]), 3),
        "y": round(float(pos[1]), 3),
        "heading_deg": round(heading, 1),
    }


def walk_to_spot(pose, spot: dict, plane: dict, approach_m: float = 1.0) -> list[list[float]]:
    """Waypoints for `walk`: from where you stand, to a point `approach_m` straight out from the
    spot, then the spot — so the last leg runs INTO the face and you arrive facing it. Points
    closer than 0.3 m to their predecessor are dropped (walk's minimum step)."""
    f = -np.array(plane["normal"], dtype=float)
    end = np.array([spot["x"], spot["y"]])
    pre = end - f * approach_m
    pts = [np.array([float(pose[0]), float(pose[1])]), pre, end]
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) >= 0.3:
            out.append(p)
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in out]


def target_in_body(pose, target_xy, height_m: float) -> list[float]:
    """A map point at a height, in YOUR body frame from where you stand now — the anchor of a hand
    target or a scene box."""
    bx, by = map_to_body(
        float(target_xy[0]) - float(pose[0]), float(target_xy[1]) - float(pose[1]), float(pose[2])
    )
    return [round(bx, 3), round(by, 3), round(float(height_m), 3)]


def _face_in_body(pose, plane: dict, max_len_m: float) -> tuple[float, float, float, float]:
    """The fitted face's centre (body x, y), its length along the face and the yaw of a box whose
    y axis runs along it (a box is the same box turned 180°, so yaw is kept in (-90, 90])."""
    hdg = float(pose[2])
    along = np.array(plane["along"], dtype=float)
    point = np.array(plane["point"], dtype=float)
    s_mid = 0.5 * (plane["s_min"] + plane["s_max"])
    length = min(max_len_m, max(0.05, plane["s_max"] - plane["s_min"]))
    centre = point + s_mid * along
    cx, cy = map_to_body(float(centre[0] - pose[0]), float(centre[1] - pose[1]), hdg)
    ax, ay = map_to_body(float(along[0]), float(along[1]), hdg)
    yaw = math.degrees(math.atan2(ay, ax)) - 90.0
    yaw = (yaw + 90.0) % 180.0 - 90.0
    return cx, cy, length, yaw


def box_scene_in_body(
    pose, plane: dict, depth_m: float = 0.25, table: bool = True, max_len_m: float = 0.8
) -> list[dict]:
    """A box on a table as `scene` boxes, from the fit of its NEAR face (fit_face with the band set
    to the box's height): the box (touch=true — you mean to hold it; its width is the face's
    extent along, its height the face's band, its depth `depth_m` behind the face, which one look
    cannot measure) and, when `table`, the slab under it from the floor to the box's bottom,
    starting at the box's face (never touched — fit the table's own edge in the low band if it
    sticks out further, and stand with your toes clear of it: TOE_M). Returns [box, table]; the
    box's centre in the body frame is what hug_targets wants."""
    cx, cy, width, yaw = _face_in_body(pose, plane, max_len_m)
    h_lo, h_hi = float(plane["h_min"]), float(plane["h_max"])
    height = max(0.05, h_hi - h_lo)
    hdg = float(pose[2])
    # the face's normal points at you; the box extends AWAY from you behind the face
    nx, ny = map_to_body(float(plane["normal"][0]), float(plane["normal"][1]), hdg)
    bx, by = cx - nx * depth_m / 2, cy - ny * depth_m / 2
    out = [
        {
            "name": "box",
            "center": [round(bx, 3), round(by, 3), round(h_lo + height / 2, 3)],
            "size": [round(depth_m, 3), round(width, 3), round(height, 3)],
            "yaw_deg": round(yaw, 1),
            "touch": True,
        }
    ]
    if table and h_lo > 0.15:
        tx, ty = cx - nx * 0.30, cy - ny * 0.30
        out.append(
            {
                "name": "table",
                "center": [round(tx, 3), round(ty, 3), round(h_lo / 2, 3)],
                "size": [0.60, 0.80, round(h_lo, 3)],
                "yaw_deg": round(yaw, 1),
            }
        )
    return out


def hug_targets(
    box: dict,
    grip_in_m: float = 0.10,
    grip_below_top_m: float = 0.07,
    spread_m: float = 0.12,
    squeeze_m: float = 0.04,
    lift_m: float = 0.15,
) -> dict:
    """The four wrist-target pairs of a two-arm hug of `box` (a box_scene_in_body entry, or any
    {"center", "size"} in the body frame), for solve_hands(..., orient=JAWS_ACROSS) FROM the held
    raise pose (OUT_TARGETS then RAISE_TARGETS, one step back — see README.md): "spread"
    (grippers wider than the box, a little high), "close" (the outer jaw faces at the box's
    sides), "squeeze" (`squeeze_m` INSIDE each face — the box stops the jaws short of it, so the
    over-command IS
    the squeeze), "lift" (the squeeze raised `lift_m`). The wrists sit `grip_in_m` behind the box's
    near face and `grip_below_top_m` under its top; whether the grip and the lift are in reach is
    solve_hands' answer, and a box on the floor or a low stool stays below the band either
    way."""
    cx, cy, cz = (float(v) for v in box["center"])
    d, w, h = (float(v) for v in box["size"])
    gx = cx - d / 2 + grip_in_m
    gz = cz + h / 2 - grip_below_top_m
    # the spread hands must still be reachable: at the grip distance the wrists solve out to about
    # ±SPREAD_MAX_HALF_M (README.md), so a wide box gets a narrower opening, never less than a
    # finger's width outside its faces
    half_spread = min(w / 2 + spread_m, max(SPREAD_MAX_HALF_M, w / 2 + FACE_OFF_M + 0.02))

    def pair(half_gap: float, z: float) -> dict:
        return {
            "left": [round(gx, 3), round(cy + half_gap, 3), round(z, 3)],
            "right": [round(gx, 3), round(cy - half_gap, 3), round(z, 3)],
        }

    return {
        "spread": pair(half_spread, gz + 0.05),
        "close": pair(w / 2 + FACE_OFF_M, gz),
        "squeeze": pair(w / 2 + FACE_OFF_M - squeeze_m, gz),
        "lift": pair(w / 2 + FACE_OFF_M - squeeze_m, gz + lift_m),
        "grip_x": round(gx, 3),
        "grip_z": round(gz, 3),
    }


def door_scene_in_body(
    pose,
    plane: dict,
    lever_xy,
    lever_height_m: float,
    panel_height_m: float = DOOR_HEIGHT_M,
    max_len_m: float = 3.5,
) -> list[dict]:
    """A door as `scene` boxes, in your body frame from where you stand now: the fitted panel (its
    measured extent along the face, capped) and the lever (touch=true — meeting it is the point).
    Add the jamb or a wall box yourself when you have seen them."""
    cx, cy, length, yaw = _face_in_body(pose, plane, max_len_m)
    lever = target_in_body(pose, lever_xy, lever_height_m)
    return [
        {
            "name": "door_panel",
            "center": [round(cx, 3), round(cy, 3), round(panel_height_m / 2, 3)],
            "size": [PANEL_THICKNESS_M, round(length, 3), panel_height_m],
            "yaw_deg": round(yaw, 1),
        },
        {
            "name": "lever",
            "center": [round(lever[0] - 0.03, 3), lever[1], lever[2]],
            "size": [0.03, 0.12, 0.02],
            "yaw_deg": round(yaw, 1),
            "touch": True,
        },
    ]


def _selftest() -> int:
    hdg = 30.0
    pose = (3.0, -1.0, hdg)
    fx, fy = body_to_map(1.0, 0.0, hdg)
    f = np.array([fx, fy])
    lx, ly = body_to_map(0.0, 1.0, hdg)
    left = np.array([lx, ly])
    floor_z_down = 1.20
    rng = np.random.default_rng(1)
    # --- a box 0.30 wide, 0.32 tall on a 0.75 m table, its near face 1.5 m ahead
    bc = np.array(pose[:2]) + 1.5 * f
    sb = rng.uniform(-0.15, 0.15, 800)
    hb = rng.uniform(0.75, 1.07, 800)
    pb = bc[None, :] + sb[:, None] * left[None, :] + rng.normal(0, 0.006, (800, 2))
    xyz_b = np.column_stack([pb, floor_z_down - hb])
    face = fit_face(xyz_b, floor_z_down, bc, pose[:2], radius_m=0.5, h_lo=0.7, h_hi=1.1)
    assert abs(float(np.array(face["normal"]) @ f) + 1) < 0.01, face  # the normal points at you
    spot = standing_spot(face, face["point"], side="center")
    at = (spot["x"], spot["y"], spot["heading_deg"])
    assert abs(spot["heading_deg"] - hdg) < 1.0, spot
    sc = box_scene_in_body(at, face, depth_m=0.25)
    box, tbl = sc[0], sc[1]
    assert abs(box["center"][0] - (REACH_M + 0.125)) < 0.03 and abs(box["center"][1]) < 0.03, sc
    assert abs(box["size"][1] - 0.30) < 0.03 and abs(box["size"][2] - 0.32) < 0.03, sc
    assert tbl["name"] == "table" and abs(tbl["size"][2] - 0.75) < 0.03, sc
    assert tbl["center"][0] - 0.30 > TOE_M, sc  # the table's near edge is beyond the toes
    hug = hug_targets(box)
    assert hug["squeeze"]["left"][1] > 0 > hug["squeeze"]["right"][1]
    assert abs(hug["grip_x"] - (REACH_M + 0.10)) < 0.03 and abs(hug["grip_z"] - 1.00) < 0.03, hug
    # a wide box (0.40 m): the opening is clamped to SPREAD_MAX_HALF_M. Past ~0.41 m even the
    # smallest opening (faces + FACE_OFF_M + 2 cm) exceeds the cap: out of reach with the grippers
    wide = hug_targets({"center": box["center"], "size": [0.25, 0.40, 0.32]})
    half = wide["spread"]["left"][1] - box["center"][1]
    assert half <= SPREAD_MAX_HALF_M + 1e-9, half  # a wide box: a narrower opening
    assert wide["spread"]["left"][1] > wide["close"]["left"][1]  # ...still outside the faces
    assert abs((hug["spread"]["left"][1] - hug["close"]["left"][1]) - (0.12 - FACE_OFF_M)) < 1e-6
    wps = walk_to_spot(pose, spot, face)  # the pre-spot 0.26 m away is dropped: two points
    assert wps[0] == [3.0, -1.0] and wps[-1] == [spot["x"], spot["y"]] and len(wps) == 2, wps
    far = walk_to_spot((0.0, 0.0, 0.0), spot, face)
    assert len(far) == 3, far
    # --- a door panel 2 m ahead, a lever 0.25 m right of its centre, 1.02 m up, seen in the pano
    centre = np.array(pose[:2]) + 2.0 * f
    s = rng.uniform(-0.45, 0.45, 1500)
    h = rng.uniform(0.05, 1.7, 1500)
    pts = centre[None, :] + s[:, None] * left[None, :] + rng.normal(0, 0.008, (1500, 2))
    xyz = np.column_stack([pts, floor_z_down - h])
    plane = fit_face(xyz, floor_z_down, centre, pose[:2])
    assert plane["rms_m"] < 0.02, plane
    from asena.twin.camera import CameraModel

    lever_map = centre - 0.25 * left
    cam = CameraModel().tilted(-7.2, 0.3)
    bx, by = map_to_body(float(lever_map[0] - pose[0]), float(lever_map[1] - pose[1]), hdg)
    u, v, _ = cam.uv_from_points(np.array([[bx, by, 1.02]]))
    got = point_from_pixel(
        float(u[0]), float(v[0]), pose, plane, floor_z_down, pitch_deg=-7.2, roll_deg=0.3
    )
    assert np.hypot(*(np.array(got["xy"]) - lever_map)) < 0.03, (got, lever_map)
    assert abs(got["height_m"] - 1.02) < 0.03, got
    dspot = standing_spot(plane, got["xy"], side="right", reach_m=0.33)
    dat = (dspot["x"], dspot["y"], dspot["heading_deg"])
    tgt = target_in_body(dat, got["xy"], got["height_m"])
    assert abs(tgt[0] - 0.33) < 0.03 and abs(tgt[1] + SHOULDER_Y) < 0.03, (dspot, tgt)
    dscene = door_scene_in_body(dat, plane, got["xy"], got["height_m"])
    assert abs(dscene[0]["center"][0] - 0.33) < 0.05 and abs(dscene[0]["yaw_deg"]) < 3, dscene
    print(
        "selftest ok:",
        json.dumps(
            {
                "box": {"face": face, "spot": spot, "scene": sc, "hug": hug, "walk": wps},
                "door": {"plane": plane, "lever": got, "spot": dspot, "target": tgt},
            }
        ),
    )
    return 0


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("npz", nargs="?", help="observe's points.npz")
    ap.add_argument("--near", nargs=2, type=float, metavar=("X", "Y"), help="map xy near the face")
    ap.add_argument("--mode", default="box", choices=("box", "door", "face"))
    ap.add_argument(
        "--band",
        nargs=2,
        type=float,
        default=(0.3, 1.9),
        metavar=("H_LO", "H_HI"),
        help="height band of the face above the floor (a box: its bottom and top)",
    )
    ap.add_argument("--depth", type=float, default=0.25, help="box depth behind its near face")
    ap.add_argument(
        "--target-px", nargs=2, type=float, metavar=("U", "V"), help="target pixel in the pano"
    )
    ap.add_argument("--pano-size", nargs=2, type=int, default=(2880, 1440))
    ap.add_argument(
        "--tilt", nargs=2, type=float, metavar=("PITCH", "ROLL"), help="camera tilt this session"
    )
    ap.add_argument(
        "--target-height", type=float, default=LEVER_HEIGHT_M, help="if no pixel is given"
    )
    ap.add_argument(
        "--side",
        default=None,
        choices=("left", "right", "center"),
        help="which hand works it (default: center for a box, right for a door)",
    )
    ap.add_argument("--reach", type=float, default=None, help="centre-to-face standing distance")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not a.npz or not a.near:
        ap.error("points.npz and --near X Y are required (or --selftest)")
    d = np.load(a.npz)
    pose = [float(v) for v in d["pose"]]
    floor = float(d["floor_z_down"])
    plane = fit_face(d["xyz_map"], floor, a.near, pose[:2], h_lo=a.band[0], h_hi=a.band[1])
    out = {"pose": pose, "plane": plane}
    side = a.side or ("center" if a.mode == "box" else "right")
    reach = a.reach if a.reach is not None else (REACH_M if a.mode == "box" else 0.33)
    if a.target_px:
        pitch, roll = a.tilt if a.tilt else (None, None)
        target = point_from_pixel(
            a.target_px[0], a.target_px[1], pose, plane, floor, a.pano_size, pitch, roll
        )
    else:
        target = {"xy": plane["point"], "height_m": a.target_height, "range_m": None}
    out["target"] = target
    spot = standing_spot(plane, target["xy"], side, reach)
    out["spot"] = spot
    out["walk"] = walk_to_spot(pose, spot, plane)
    at_spot = (spot["x"], spot["y"], spot["heading_deg"])
    out["target_in_body_at_spot"] = target_in_body(at_spot, target["xy"], target["height_m"])
    if a.mode == "box":
        out["scene_at_spot"] = box_scene_in_body(at_spot, plane, depth_m=a.depth)
        out["hug_targets"] = hug_targets(out["scene_at_spot"][0])
        out["orient"] = JAWS_ACROSS
    elif a.mode == "door":
        out["scene_at_spot"] = door_scene_in_body(at_spot, plane, target["xy"], target["height_m"])
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
