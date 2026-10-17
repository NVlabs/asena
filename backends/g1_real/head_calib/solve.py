#!/usr/bin/env python3
"""Solve the head-OAK -> torso_link extrinsic from a hand-guided capture (Mac side).

Eye-to-hand: the OAK is rigid on the head (torso_link); a ChArUco board is
clamped to one gripper and moved through many poses. Per frame we have
T_cam<-board (ChArUco PnP) and T_torso<-wrist (URDF FK from the recorded arm
angles). Unknown: X = T_cam<-torso and Y = T_board<-wrist, with
    T_cam<-board_i = X . T_torso<-wrist_i . Y^-1
OpenCV's robot-world/hand-eye solver (cTw . wTb = cTg . gTb) takes this with
world := board, "gripper" := torso, "base" := wrist:
    cTw = T_cam<-board, gTb = T_torso<-wrist, cTg = X, wTb = Y.
Shah and Li seed a joint reprojection refinement over every ChArUco corner.

The camera model is the capture's own: K and EVERY distortion coefficient intrinsics.json holds
(14 for depthai's Perspective model), passed to OpenCV as they are. result.json carries the
camera pose's 1-sigma in position AND rotation, the leave-one-out spreads of both, and where the
result came from (solved_at, git, fk_source, side): install.py gates on them.

    python solve.py SESSION_DIR            # writes SESSION_DIR/result.json + overlays/
"""

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import detect, load_board  # noqa: E402
from fk import DEFAULT_URDF, REPO, ArmFK, arm_q  # noqa: E402

MIN_CORNERS = 10
MAX_PNP_RMS_PX = 2.0

# result.json's name for T_torso_cam_optical: p_torso = T @ [p_cam; 1]. The installed file keeps
# it (asena.sensors.head_oak_calib.FRAME), and its loader refuses any other.
FRAME = "T_torso_link<-oak_cam_a_optical (OpenCV optical axes: x right, y down, z forward)"

# Priors for the report (not used by the solve). OpenCV optical frame: x right, y down, z forward.
D435_BODY_TO_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
# gr00t camera_presets/head_3cam_20260529_joint_pnp.json CAM_A composed on the stock d435 slot
# (someone else's G1 / OAK memory): optical centre in torso, 46.8 deg down.
GROOT_0529_T_TORSO_OPTICAL_XYZ = (0.0958, -0.0016, 0.4193)


def to_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def vec_to_T(v) -> np.ndarray:
    return to_T(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6])


def T_to_vec(T) -> np.ndarray:
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def load_session(session: Path):
    intr = json.loads((session / "intrinsics.json").read_text())
    K = np.array(intr["K"], float)
    dist = np.array(intr["dist"], float)
    poses = [
        json.loads(line)
        for line in (session / "poses.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return K, dist, poses


def pnp(obj, img, K, dist):
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    return to_T(cv2.Rodrigues(rvec)[0], tvec), rms


def seed(T_cam_board, T_torso_wrist, method):
    R_cb = [T[:3, :3] for T in T_cam_board]
    t_cb = [T[:3, 3] for T in T_cam_board]
    R_tw = [T[:3, :3] for T in T_torso_wrist]
    t_tw = [T[:3, 3] for T in T_torso_wrist]
    R_wb, t_wb, R_cg, t_cg = cv2.calibrateRobotWorldHandEye(R_cb, t_cb, R_tw, t_tw, method=method)
    return to_T(R_cg, t_cg), to_T(R_wb, t_wb)  # X = T_cam<-torso, Y = T_board<-wrist


def residuals(params, frames, K, dist):
    X = vec_to_T(params[:6])
    Y = vec_to_T(params[6:12])
    out = []
    for f in frames:
        T_cb = X @ f["T_torso_wrist"] @ inv(Y)
        rvec = cv2.Rodrigues(T_cb[:3, :3])[0]
        proj, _ = cv2.projectPoints(f["obj"], rvec, T_cb[:3, 3], K, dist)
        out.append((proj.reshape(-1, 2) - f["img"].reshape(-1, 2)).ravel())
    return np.concatenate(out)


def solve(frames, K, dist):
    T_cb = [f["T_cam_board"] for f in frames]
    T_tw = [f["T_torso_wrist"] for f in frames]
    best = None
    seeds = {}
    for name, method in (
        ("shah", cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH),
        ("li", cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI),
    ):
        try:
            X, Y = seed(T_cb, T_tw, method)
            r = residuals(np.concatenate([T_to_vec(X), T_to_vec(Y)]), frames, K, dist)
        except (cv2.error, ValueError, np.linalg.LinAlgError) as e:
            seeds[name] = f"failed: {str(e).splitlines()[0][:120]}"
            continue
        seeds[name] = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))
        if best is None or seeds[name] < best[0]:
            best = (seeds[name], X, Y, name)
    if best is None:
        raise ValueError(f"both hand-eye seeds failed: {seeds}")
    x0 = np.concatenate([T_to_vec(best[1]), T_to_vec(best[2])])
    res = least_squares(residuals, x0, args=(frames, K, dist), loss="huber", f_scale=1.0)
    if not res.success:
        raise ValueError(f"refinement did not converge: {res.message}")
    X, Y = vec_to_T(res.x[:6]), vec_to_T(res.x[6:12])
    r = res.fun.reshape(-1, 2)
    per_frame, i = [], 0
    for f in frames:
        n = len(f["obj"])
        per_frame.append(float(np.sqrt(np.mean(np.sum(r[i : i + n] ** 2, axis=1)))))
        i += n
    # Observability: 1-sigma of the camera pose in torso, from the refinement Jacobian: the
    # position (mm) and the rotation (deg), each per torso_link axis. The rotation is the small
    # rotation about torso axes that takes the solved R_torso<-cam to a perturbed one,
    # rotvec(R(x + dv) R(x)^T): the form point_to_3d propagates through the lever arm
    # (oak_geometry.cov_torso), where 1 deg is 8 mm at the 0.47 m reach.
    J = res.jac
    sigma2 = float(np.sum(res.fun**2) / max(1, len(res.fun) - len(res.x)))
    try:
        cov = np.linalg.inv(J.T @ J) * sigma2

        def cam_pos(v):
            return inv(vec_to_T(v[:6]))[:3, 3]

        def cam_rot(v):  # R_torso<-cam
            return vec_to_T(v[:6])[:3, :3].T

        R0 = cam_rot(res.x)
        G, G_rot = np.zeros((3, 12)), np.zeros((3, 12))
        for k in range(6):
            dv = np.zeros(12)
            dv[k] = 1e-6
            G[:, k] = (cam_pos(res.x + dv) - cam_pos(res.x - dv)) / 2e-6
            G_rot[:, k] = (
                Rotation.from_matrix(cam_rot(res.x + dv) @ R0.T).as_rotvec()
                - Rotation.from_matrix(cam_rot(res.x - dv) @ R0.T).as_rotvec()
            ) / 2e-6
        cam_std_mm = (np.sqrt(np.clip(np.diag(G @ cov @ G.T), 0, None)) * 1000).tolist()
        cam_rot_std_deg = np.degrees(np.sqrt(np.clip(np.diag(G_rot @ cov @ G_rot.T), 0, None)))
        cam_rot_std_deg = cam_rot_std_deg.tolist()
        cond = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        cam_std_mm, cam_rot_std_deg, cond = [float("inf")] * 3, [float("inf")] * 3, float("inf")
    return {
        "X": X,
        "Y": Y,
        "seed_method": best[3],
        "seed_rms_px": seeds,
        "rms_px": float(np.sqrt(np.mean(np.sum(r**2, axis=1)))),
        "per_frame_rms_px": per_frame,
        "camera_position_std_mm": cam_std_mm,
        "camera_rotation_std_deg": cam_rot_std_deg,
        "jacobian_condition": cond,
    }


def rot_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rotation_spread_deg(Rs) -> float:
    """The largest angle (deg) between any of the rotations and their mean: the rotation twin of
    the leave-one-out translation spread (the largest distance from the mean position)."""
    mean = Rotation.from_matrix(np.asarray(Rs)).mean().as_matrix()
    return max(rot_deg(mean.T @ R) for R in Rs)


def git_state() -> dict:
    """{sha, dirty} of the checkout this solve runs from (tracked files only); both None
    outside a git checkout. result.json is data on the Mac, and nothing else ties it to code."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        return {
            "sha": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "dirty": None}


def provenance(session: Path) -> dict:
    """Where a result comes from: when it was solved, from which commit, with which
    arm chain (the URDF, or the vendored extract where the URDF is absent) and which arm carried
    the board (session.json, written by capture.py; None when it is missing)."""
    try:
        side = json.loads((session / "session.json").read_text()).get("side")
    except (OSError, ValueError, AttributeError):
        side = None
    return {
        "solved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": git_state(),
        "fk_source": "urdf" if DEFAULT_URDF.exists() else "vendored",
        "side": side,
    }


def axxb_check(frames) -> dict:
    """Solver-free consistency: inv(T_cb_i) T_cb_j = Y inv(T_tw_i) T_tw_j Y^-1, so for every pair
    the board's rotation seen by the camera must equal the wrist's rotation from FK. A large
    mismatch means a wrong side, joint order or sign, or a board that slipped, before any solve."""
    diffs, spans = [], []
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            A = inv(frames[i]["T_cam_board"]) @ frames[j]["T_cam_board"]
            B = inv(frames[i]["T_torso_wrist"]) @ frames[j]["T_torso_wrist"]
            diffs.append(abs(rot_deg(A[:3, :3]) - rot_deg(B[:3, :3])))
            spans.append(rot_deg(B[:3, :3]))
    # Hand-eye needs relative rotations about at least two independent axes; with one
    # axis the camera position along it is unobservable however low the RMS is.
    axes = []
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            B = inv(frames[i]["T_torso_wrist"]) @ frames[j]["T_torso_wrist"]
            rv = Rotation.from_matrix(B[:3, :3]).as_rotvec()
            if np.linalg.norm(rv) > np.radians(5):
                axes.append(rv / np.linalg.norm(rv))
    axis_spread = 0.0
    if len(axes) >= 2:
        sv = np.linalg.svd(np.array(axes), compute_uv=False)
        axis_spread = float(sv[1] / sv[0])
    return {
        "median_rot_mismatch_deg": round(float(np.median(diffs)), 3),
        "max_rot_mismatch_deg": round(float(np.max(diffs)), 3),
        "max_wrist_rotation_between_poses_deg": round(float(np.max(spans)), 1),
        "rotation_axis_spread": round(axis_spread, 3),
    }


def describe(T_torso_cam_optical: np.ndarray) -> dict:
    z = T_torso_cam_optical[:3, 2]  # optical axis in torso
    return {
        "xyz_m": [round(float(v), 4) for v in T_torso_cam_optical[:3, 3]],
        "view_pitch_down_deg": round(float(math.degrees(math.asin(-z[2]))), 2),
        "view_yaw_deg": round(float(math.degrees(math.atan2(z[1], z[0]))), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("session", type=Path)
    ap.add_argument("--board", type=Path, help="board.json (default: SESSION/board.json)")
    ap.add_argument("--no-overlays", action="store_true")
    a = ap.parse_args()

    K, dist, poses = load_session(a.session)
    board, spec = load_board(a.board or a.session / "board.json")
    fk = ArmFK()
    frames, skipped = [], []
    for p in poses:
        img = cv2.imread(str(a.session / p["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            skipped.append((p["image"], "unreadable"))
            continue
        obj, pts = detect(board, spec, img)
        if obj is None or len(obj) < MIN_CORNERS:
            skipped.append((p["image"], f"{0 if obj is None else len(obj)} corners"))
            continue
        T_cb, rms = pnp(obj, pts, K, dist)
        if T_cb is None or rms > MAX_PNP_RMS_PX:
            skipped.append((p["image"], f"PnP rms {rms}"))
            continue
        frames.append(
            {
                "image": p["image"],
                "obj": obj,
                "img": pts,
                "T_cam_board": T_cb,
                "T_torso_wrist": fk.wrist(p["side"], arm_q(p["q"], p["side"])),
            }
        )
    print(f"[calib] {len(frames)} usable frames, {len(skipped)} skipped")
    for name, why in skipped:
        print(f"         skip {name}: {why}")
    if len(frames) < 6:
        print("[calib] need at least 6 usable frames (15-25 recommended, varied wrist orientation)")
        return 1

    result, out = build_result(frames, K, dist, spec, a.session)
    (a.session / "result.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "camera",
                    "trustworthy",
                    "rms_px",
                    "camera_position_std_mm",
                    "camera_rotation_std_deg",
                    "frames_used",
                    "leave_one_out_translation_spread_mm",
                    "leave_one_out_rotation_spread_deg",
                    "leave_one_out_failed",
                    "board_origin_from_wrist_m",
                    "prior_stock_d435_slot",
                )
            },
            indent=2,
        )
    )
    if not result["trustworthy"]:
        print(
            "[calib] *** NOT trustworthy yet (see warnings above): "
            "capture more poses with varied wrist axes"
        )

    if not a.no_overlays:
        od = a.session / "overlays"
        od.mkdir(exist_ok=True)
        for f in frames:
            img = cv2.imread(str(a.session / f["image"]))
            T_cw = out["X"] @ f["T_torso_wrist"]
            rvec = cv2.Rodrigues(T_cw[:3, :3])[0]
            cv2.drawFrameAxes(img, K, dist, rvec, T_cw[:3, 3], 0.08, 3)  # predicted wrist frame
            T_cb = out["X"] @ f["T_torso_wrist"] @ inv(out["Y"])
            proj, _ = cv2.projectPoints(
                f["obj"], cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, dist
            )
            for (u, v), (x, y) in zip(proj.reshape(-1, 2), f["img"].reshape(-1, 2)):
                cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), 1)  # detected
                cv2.drawMarker(
                    img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 8, 1
                )  # predicted
            cv2.imwrite(str(od / Path(f["image"]).name), img)
        print(
            f"[calib] overlays in {od} (green = detected corners, red = predicted from FK + result)"
        )
    return 0


def build_result(frames, K, dist, spec, session: Path):
    """(result.json's dict, the solve's output) for the usable frames: the consistency check,
    the solve, leave-one-out, the priors for the report and the provenance."""
    check = axxb_check(frames)
    print(
        "[calib] consistency (no solve): median rotation mismatch "
        f"{check['median_rot_mismatch_deg']} deg, max {check['max_rot_mismatch_deg']} deg; "
        f"widest wrist rotation {check['max_wrist_rotation_between_poses_deg']} deg"
    )
    if check["median_rot_mismatch_deg"] > 2.0:
        print(
            "[calib] *** camera and FK rotations disagree: wrong --side, joint order/sign, "
            "or the board moved on the gripper"
        )
    if check["max_wrist_rotation_between_poses_deg"] < 30.0:
        print(
            "[calib] *** too little wrist rotation between poses: the solve is poorly "
            "conditioned; capture more varied poses"
        )
    if check["rotation_axis_spread"] < 0.2:
        print(
            "[calib] *** wrist rotations are nearly about ONE axis "
            f"(spread {check['rotation_axis_spread']}): the camera position is not observable "
            "along it. Tilt AND turn the board (about different axes)."
        )

    out = solve(frames, K, dist)
    std = out["camera_position_std_mm"]
    print(
        f"[calib] camera position 1-sigma (mm): {[round(v, 2) for v in std]}, "
        f"rotation 1-sigma (deg): {[round(v, 3) for v in out['camera_rotation_std_deg']]}, "
        f"Jacobian condition {out['jacobian_condition']:.3g}"
    )
    trustworthy = (
        max(std) < 5.0
        and check["rotation_axis_spread"] >= 0.2
        and check["median_rot_mismatch_deg"] <= 2.0
    )
    T_torso_cam = inv(out["X"])
    prior = ArmFK().d435_prior() @ D435_BODY_TO_OPTICAL
    loo, loo_R, loo_failed = [], [], 0
    if len(frames) >= 8:
        for i in range(len(frames)):
            try:
                sub = solve(frames[:i] + frames[i + 1 :], K, dist)
                T_sub = inv(sub["X"])
                loo.append(T_sub[:3, 3])
                loo_R.append(T_sub[:3, :3])
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                loo_failed += 1
        loo = np.array(loo)
        if loo_failed:
            trustworthy = False
    result = {
        "frame": FRAME,
        "T_torso_cam_optical": T_torso_cam.round(6).tolist(),
        "camera": describe(T_torso_cam),
        "T_wrist_board": inv(out["Y"]).round(6).tolist(),
        "board_origin_from_wrist_m": round(float(np.linalg.norm(inv(out["Y"])[:3, 3])), 4),
        "rms_px": round(out["rms_px"], 3),
        "trustworthy": bool(trustworthy),
        "camera_position_std_mm": [round(v, 3) for v in out["camera_position_std_mm"]],
        "jacobian_condition": out["jacobian_condition"],
        "leave_one_out_failed": loo_failed,
        "consistency": check,
        "seed": {"method": out["seed_method"], "rms_px": out["seed_rms_px"]},
        "frames_used": len(frames),
        "per_frame_rms_px": {
            f["image"]: round(r, 3) for f, r in zip(frames, out["per_frame_rms_px"])
        },
        "leave_one_out_translation_spread_mm": (
            round(float(np.max(np.linalg.norm(loo - loo.mean(0), axis=1)) * 1000), 2)
            if len(loo)
            else None
        ),
        "prior_stock_d435_slot": describe(prior),
        "prior_groot_0529_xyz_m": list(GROOT_0529_T_TORSO_OPTICAL_XYZ),
        "board": spec,
        # the rotation half of the camera's uncertainty (the leave-one-out spread is
        # None below 8 frames, like the translation one) and the provenance install.py records
        "camera_rotation_std_deg": [round(v, 4) for v in out["camera_rotation_std_deg"]],
        "leave_one_out_rotation_spread_deg": (
            round(rotation_spread_deg(loo_R), 3) if len(loo_R) else None
        ),
        **provenance(session),
    }
    return result, out


if __name__ == "__main__":
    sys.exit(main())
