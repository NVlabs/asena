"""Head-OAK eye-to-hand calibration tooling: FK sanity, a synthetic end-to-end
solve that must recover a known camera pose (under a zero lens and under the
OAK's 14-coefficient one), the rotation sigma and provenance result.json
carries, and board identification."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402

from asena.sensors.oak import OAK_DIST  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/head_calib"))
import board as boardmod  # noqa: E402
import fk  # noqa: E402
import solve  # noqa: E402

K = np.array([[567.18, 0, 639.5], [0, 567.06, 388.3], [0, 0, 1]])
DIST = np.zeros(8)
W, H = 1280, 800
SPEC = {
    "type": "charuco",
    "dictionary": "DICT_5X5_100",
    "squares_x": 8,
    "squares_y": 8,
    "square_m": 0.04,
    "marker_m": 0.03,
    "legacy": False,
}
# The OAK lens: OAK_DIST is the first 8 of what depthai returned (oak_caps printed [:8]), so the
# prism and tilt terms are unknown; zero-padded to 14 it is the real radial model. MILD14 adds
# prism and tilt that stay invertible over the frame (tests/test_oak_geometry.py's set), so
# every one of the 14 coefficients reaches the solve.
OAK14 = np.r_[OAK_DIST, np.zeros(6)]
MILD14 = OAK14.copy()
MILD14[8:12] = [2e-4, -5e-5, -1.5e-4, 3e-5]
MILD14[12:14] = [0.01, -0.008]


def test_arm_chains_and_priors():
    arm = fk.ArmFK()
    for side in ("left", "right"):
        assert len(arm.chain(side)) == 7
    l0, r0 = arm.wrist("left", np.zeros(7)), arm.wrist("right", np.zeros(7))
    assert l0[1, 3] == pytest.approx(-r0[1, 3], abs=2e-3) and l0[0, 3] == pytest.approx(
        r0[0, 3], abs=2e-3
    )
    p = arm.d435_prior()
    assert p[:3, 3] == pytest.approx([0.0576235, 0.01753, 0.42987])
    assert np.degrees(np.arcsin(-(p[:3, :3] @ [1, 0, 0])[2])) == pytest.approx(47.6, abs=0.1)
    assert fk.arm_q(np.arange(29.0), "left").tolist() == list(range(15, 22))


def _synthetic_frames(rng, X_true, Y_true, spec, n=30, noise_px=0.3, dist=DIST):
    arm = fk.ArmFK()
    board = boardmod.charuco_board(spec)
    corners = board.getChessboardCorners().astype(np.float64)
    nominal = np.array(
        [-1.1, -0.2, 0.3, 0.2, 0.0, 0.0, 0.0]
    )  # right hand raised in front of the face
    frames = []
    while len(frames) < n:
        q = nominal + rng.uniform(-0.45, 0.45, 7) * np.array([1, 1, 1, 1, 1.5, 1.5, 1.5])
        T_tw = arm.wrist("right", q)
        T_cb = X_true @ T_tw @ solve.inv(Y_true)
        pc = (T_cb[:3, :3] @ corners.T).T + T_cb[:3, 3]
        if np.any(pc[:, 2] < 0.15):
            continue
        img, _ = cv2.projectPoints(corners, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, dist)
        img = img.reshape(-1, 2)
        inside = (img[:, 0] > 5) & (img[:, 0] < W - 5) & (img[:, 1] > 5) & (img[:, 1] < H - 5)
        if inside.sum() < 12:
            continue
        obj = corners[inside].astype(np.float32)
        pts = (
            (img[inside] + rng.normal(0, noise_px, (inside.sum(), 2)))
            .reshape(-1, 1, 2)
            .astype(np.float32)
        )
        T_pnp, rms = solve.pnp(obj, pts, K, dist)
        frames.append(
            {
                "image": f"f{len(frames)}.png",
                "obj": obj,
                "img": pts,
                "T_cam_board": T_pnp,
                "T_torso_wrist": T_tw,
            }
        )
    return frames


def test_synthetic_eye_to_hand_recovers_the_camera():
    rng = np.random.default_rng(7)
    arm = fk.ArmFK()
    T_torso_cam_true = arm.d435_prior() @ solve.D435_BODY_TO_OPTICAL
    T_torso_cam_true[:3, 3] += [0.03, -0.02, -0.01]  # the OAK is not exactly at the D435 origin
    X_true = solve.inv(T_torso_cam_true)  # T_cam<-torso
    T_wrist_board = solve.to_T(fk.rpy_matrix(0.3, -1.2, 0.5), [0.16, -0.05, 0.02])
    Y_true = solve.inv(T_wrist_board)  # T_board<-wrist
    spec = {
        "type": "charuco",
        "dictionary": "DICT_5X5_100",
        "squares_x": 8,
        "squares_y": 8,
        "square_m": 0.04,
        "marker_m": 0.03,
        "legacy": False,
    }
    frames = _synthetic_frames(rng, X_true, Y_true, spec)
    out = solve.solve(frames, K, DIST)
    T_est = solve.inv(out["X"])
    assert np.linalg.norm(T_est[:3, 3] - T_torso_cam_true[:3, 3]) < 0.003
    dR = T_est[:3, :3].T @ T_torso_cam_true[:3, :3]
    assert np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) < 0.2
    assert out["rms_px"] < 0.6
    assert np.linalg.norm(solve.inv(out["Y"])[:3, 3] - T_wrist_board[:3, 3]) < 0.004


def test_identify_finds_an_unknown_charuco_board(tmp_path):
    spec = {
        "type": "charuco",
        "dictionary": "DICT_4X4_50",
        "squares_x": 7,
        "squares_y": 5,
        "square_m": 0.05,
        "marker_m": 0.037,
        "legacy": False,
    }
    b = boardmod.charuco_board(spec)
    flat = b.generateImage((700, 500), marginSize=20)
    src = np.float32([[0, 0], [700, 0], [700, 500], [0, 500]])
    dst = np.float32([[180, 120], [980, 180], [940, 700], [150, 640]])
    view = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (W, H), borderValue=255)
    path = tmp_path / "board.png"
    cv2.imwrite(str(path), view)
    found = boardmod.identify([path], square_mm=50)
    assert found["type"] == "charuco" and found["dictionary"] == "DICT_4X4_50"
    assert (found["squares_x"], found["squares_y"]) == (7, 5) and found["legacy"] is False
    assert found["marker_m"] == pytest.approx(0.037, abs=0.004)


def test_vendored_chain_matches_the_urdf():
    if not fk.DEFAULT_URDF.exists():
        pytest.skip("G1 URDF not installed (just install-g1)")
    a, b = fk.ArmFK(fk.DEFAULT_URDF), fk.ArmFK(urdf=Path("/nonexistent.urdf"))
    rng = np.random.default_rng(1)
    for side in ("left", "right"):
        for q in rng.uniform(-2, 2, (50, 7)):
            assert np.allclose(a.wrist(side, q), b.wrist(side, q), atol=1e-12)
    assert np.allclose(a.d435_prior(), b.d435_prior())


def test_consistency_check_flags_the_wrong_arm():
    rng = np.random.default_rng(3)
    arm = fk.ArmFK()
    X = solve.inv(arm.d435_prior() @ solve.D435_BODY_TO_OPTICAL)
    Y = solve.inv(solve.to_T(fk.rpy_matrix(0.2, -1.0, 0.4), [0.15, -0.04, 0.02]))
    spec = {
        "type": "charuco",
        "dictionary": "DICT_5X5_100",
        "squares_x": 8,
        "squares_y": 8,
        "square_m": 0.04,
        "marker_m": 0.03,
        "legacy": False,
    }
    frames = _synthetic_frames(rng, X, Y, spec, n=12)
    good = solve.axxb_check(frames)
    assert (
        good["median_rot_mismatch_deg"] < 0.5 and good["max_wrist_rotation_between_poses_deg"] > 30
    )
    for f in frames:  # pretend the operator ran --side left while guiding the right arm
        f["T_torso_wrist"] = arm.wrist("left", rng.uniform(-1, 1, 7))
    assert solve.axxb_check(frames)["median_rot_mismatch_deg"] > 2.0


def test_capture_auto_captures_distinct_still_poses(tmp_path, monkeypatch):
    import json
    import time as _time

    capture = pytest.importorskip("capture")
    pytest.importorskip("PIL")
    real_window, real_between, real_age = (
        capture.Body.window,
        capture.Body.between,
        capture.Body.age,
    )
    q_a = np.zeros(29)
    q_a[22:29] = [-1.1, -0.2, 0.3, 0.2, 0.0, 0.0, 0.0]
    q_b = q_a.copy()
    q_b[26:29] = [0.6, 0.4, -0.5]  # wrist rotated well away from pose A
    t0 = _time.time()
    # still at A (1.5 s), moving (0.6 s), still near A again (1.2 s: too similar), moving,
    # still at B
    script = [
        (1.5, q_a, 0.0),
        (0.6, None, 0.5),
        (1.2, q_a + 0.002, 0.0),
        (0.6, None, 0.5),
        (3.0, q_b, 0.0),
    ]

    def state_at(t):
        el = t - t0
        for dur, q, dq in script:
            if el < dur:
                return (q if q is not None else q_a + 0.3 * np.sin(el * 7)), np.full(29, dq)
            el -= dur
        return q_b, np.zeros(29)

    class FakeBody:
        def __init__(self, endpoint):
            self.samples = capture.deque(maxlen=400)
            self.t_last = _time.time()

        def pump(self, wait_s=0.0):
            _time.sleep(wait_s)
            now = _time.time()
            t = self.t_last
            while t < now:
                q, dq = state_at(t)
                self.samples.append((t, np.asarray(q, float), dq))
                t += 0.01
            self.t_last = t

        def window(self, seconds):
            return real_window(self, seconds)

        def between(self, t0, t1):
            return real_between(self, t0, t1)

        def age(self):
            return real_age(self)

    class FakeOak:
        W, H, device_id, version = 64, 40, "FAKE", "3.8.0"

        def __init__(self, fps=10):
            pass

        def intrinsics(self):
            return {
                "K": [[50, 0, 32], [0, 50, 20], [0, 0, 1]],
                "dist": [0.0] * 14,
                "width": 64,
                "height": 40,
            }

        def latest(self, not_before, timeout_s=2.0):
            return max(not_before, _time.time()), np.zeros((40, 64, 3), np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(capture, "Body", FakeBody)
    monkeypatch.setattr(capture, "Oak", FakeOak)
    monkeypatch.setattr(capture, "oak_holders", lambda: [])
    monkeypatch.setattr(
        sys, "argv", ["capture.py", "--side", "right", "--target", "2", "--out", str(tmp_path)]
    )
    assert capture.main() == 0
    lines = [json.loads(s) for s in (tmp_path / "poses.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and [rec["side"] for rec in lines] == ["right", "right"]
    assert np.allclose(lines[0]["q"][22:29], q_a[22:29], atol=0.01)
    assert np.allclose(lines[1]["q"][22:29], q_b[22:29], atol=0.01)
    assert (tmp_path / lines[1]["image"]).exists() and json.loads(
        (tmp_path / "intrinsics.json").read_text()
    )["K"]


def test_single_axis_motion_is_flagged_unobservable():
    rng = np.random.default_rng(5)
    arm = fk.ArmFK()
    X = solve.inv(arm.d435_prior() @ solve.D435_BODY_TO_OPTICAL)
    Y = solve.inv(solve.to_T(fk.rpy_matrix(0.2, -1.0, 0.4), [0.15, -0.04, 0.02]))
    spec = {
        "type": "charuco",
        "dictionary": "DICT_5X5_100",
        "squares_x": 8,
        "squares_y": 8,
        "square_m": 0.04,
        "marker_m": 0.03,
        "legacy": False,
    }
    assert solve.axxb_check(_synthetic_frames(rng, X, Y, spec, n=20))["rotation_axis_spread"] > 0.2
    corners = boardmod.charuco_board(spec).getChessboardCorners().astype(np.float64)
    single = []
    for roll in np.linspace(
        -0.8, 0.8, 12
    ):  # only the wrist roll moves: one rotation axis for every pair
        q = np.array([-1.1, -0.2, 0.3, 0.2, roll, 0.0, 0.0])
        T_tw = arm.wrist("right", q)
        T_cb = X @ T_tw @ solve.inv(Y)
        img, _ = cv2.projectPoints(corners, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, DIST)
        single.append(
            {
                "T_cam_board": T_cb,
                "T_torso_wrist": T_tw,
                "obj": corners.astype(np.float32),
                "img": img.astype(np.float32),
            }
        )
    assert solve.axxb_check(single)["rotation_axis_spread"] < 0.2


def test_solve_reports_camera_uncertainty():
    rng = np.random.default_rng(9)
    arm = fk.ArmFK()
    X = solve.inv(arm.d435_prior() @ solve.D435_BODY_TO_OPTICAL)
    Y = solve.inv(solve.to_T(fk.rpy_matrix(0.3, -1.2, 0.5), [0.16, -0.05, 0.02]))
    spec = {
        "type": "charuco",
        "dictionary": "DICT_5X5_100",
        "squares_x": 8,
        "squares_y": 8,
        "square_m": 0.04,
        "marker_m": 0.03,
        "legacy": False,
    }
    out = solve.solve(_synthetic_frames(rng, X, Y, spec, n=20), K, DIST)
    assert max(out["camera_position_std_mm"]) < 5.0 and np.isfinite(out["jacobian_condition"])


#: the base keys of a result.json (the README and install.py read them)
RESULT_KEYS_BASE = {
    "frame",
    "T_torso_cam_optical",
    "camera",
    "T_wrist_board",
    "board_origin_from_wrist_m",
    "rms_px",
    "trustworthy",
    "camera_position_std_mm",
    "jacobian_condition",
    "leave_one_out_failed",
    "consistency",
    "seed",
    "frames_used",
    "per_frame_rms_px",
    "leave_one_out_translation_spread_mm",
    "prior_stock_d435_slot",
    "prior_groot_0529_xyz_m",
    "board",
}


def _truth():
    """(T_torso_cam, X = T_cam<-torso, Y = T_board<-wrist) of the synthetic rig: the OAK a few
    cm off the D435 origin, the board at an arbitrary pose on the wrist."""
    T_torso_cam = fk.ArmFK().d435_prior() @ solve.D435_BODY_TO_OPTICAL
    T_torso_cam[:3, 3] += [0.03, -0.02, -0.01]
    T_wrist_board = solve.to_T(fk.rpy_matrix(0.3, -1.2, 0.5), [0.16, -0.05, 0.02])
    return T_torso_cam, solve.inv(T_torso_cam), solve.inv(T_wrist_board)


def test_result_carries_rotation_sigma_and_provenance(tmp_path):
    _, X, Y = _truth()
    frames = _synthetic_frames(np.random.default_rng(11), X, Y, SPEC, n=10, dist=OAK14)
    (tmp_path / "session.json").write_text(json.dumps({"side": "right", "started": "x"}))
    result, _ = solve.build_result(frames, K, OAK14, SPEC, tmp_path)
    result = json.loads(json.dumps(result))  # exactly what result.json holds
    assert RESULT_KEYS_BASE <= set(result)  # every existing key stays
    rot = result["camera_rotation_std_deg"]
    assert len(rot) == 3 and all(np.isfinite(v) and v > 0 for v in rot)
    assert 0 < result["leave_one_out_rotation_spread_deg"] < 0.1
    assert datetime.fromisoformat(result["solved_at"]).tzinfo is not None
    assert re.fullmatch(r"[0-9a-f]{40}", result["git"]["sha"])
    assert isinstance(result["git"]["dirty"], bool)
    assert result["fk_source"] == ("urdf" if fk.DEFAULT_URDF.exists() else "vendored")
    assert result["side"] == "right" and result["trustworthy"] is True
    # below 8 frames leave-one-out does not run: both spreads are None, the sigmas still exist;
    # without a session.json the side is unknown, not guessed
    few, _ = solve.build_result(frames[:7], K, OAK14, SPEC, tmp_path / "no_session")
    assert few["leave_one_out_rotation_spread_deg"] is None
    assert few["leave_one_out_translation_spread_mm"] is None
    assert all(v > 0 for v in few["camera_rotation_std_deg"]) and few["side"] is None


def test_rotation_sigma_matches_the_error():
    """The rotation 1-sigma is the solve's real error: over 30 seeded solves, the camera
    rotation error about each torso axis, divided by its sigma, has an rms near 1 and about
    68 % of it inside +-1 (the per-axis sigma point_to_3d propagates)."""
    T_true, X, Y = _truth()
    z = []
    for seed in range(30):
        frames = _synthetic_frames(np.random.default_rng(100 + seed), X, Y, SPEC, n=20, dist=OAK14)
        out = solve.solve(frames, K, OAK14)
        R = solve.inv(out["X"])[:3, :3]
        err_deg = np.degrees(Rotation.from_matrix(R @ T_true[:3, :3].T).as_rotvec())
        z.append(err_deg / np.array(out["camera_rotation_std_deg"]))
    z = np.array(z)
    assert 0.8 < np.sqrt(np.mean(z**2)) < 1.25
    assert 0.55 < np.mean(np.abs(z) < 1) < 0.8


@pytest.mark.parametrize("lens", ["oak14", "mild14"])
def test_synthetic_solve_under_the_14_coefficient_oak_lens(lens):
    """The solve under the real wide lens, where the tests above use a zero one: board corners
    out past 45 deg off-axis, every coefficient through PnP and the refinement, and the camera
    recovered within 1 mm and 0.05 deg."""
    dist = {"oak14": OAK14, "mild14": MILD14}[lens]
    T_true, X, Y = _truth()
    frames = _synthetic_frames(np.random.default_rng(7), X, Y, SPEC, dist=dist)
    off_axis = [
        np.degrees(np.arctan2(np.hypot(p[0], p[1]), p[2]))
        for f in frames
        for p in f["obj"].astype(float) @ f["T_cam_board"][:3, :3].T + f["T_cam_board"][:3, 3]
    ]
    assert max(off_axis) > 45  # the lens is far from a pinhole there
    T_est = solve.inv(solve.solve(frames, K, dist)["X"])
    assert np.linalg.norm(T_est[:3, 3] - T_true[:3, 3]) < 0.001
    assert solve.rot_deg(T_est[:3, :3].T @ T_true[:3, :3]) < 0.05
    if lens == "mild14":
        # teeth: the same detections solved with only the first 8 coefficients (all the repo's
        # OAK_DIST keeps) miss by more than those bounds
        cut = [{**f, "T_cam_board": solve.pnp(f["obj"], f["img"], K, dist[:8])[0]} for f in frames]
        T8 = solve.inv(solve.solve(cut, K, dist[:8])["X"])
        assert (
            np.linalg.norm(T8[:3, 3] - T_true[:3, 3]) > 0.001
            and solve.rot_deg(T8[:3, :3].T @ T_true[:3, :3]) > 0.05
        )


def _fake_capture_env(capture, script, t0, oak_delay_s=0.0, stop_after_s=None):
    import time as _time

    real_window, real_between, real_age = (
        capture.Body.window,
        capture.Body.between,
        capture.Body.age,
    )

    def state_at(t):
        el = t - t0
        for dur, q, dq in script:
            if el < dur:
                return (q if q is not None else script[0][1] + 0.3 * np.sin(el * 7)), np.full(
                    29, dq
                )
            el -= dur
        return script[-1][1], np.zeros(29)

    class FakeBody:
        def __init__(self, endpoint):
            self.samples = capture.deque(maxlen=400)
            self.t_last = _time.time()

        def pump(self, wait_s=0.0):
            _time.sleep(wait_s)
            now = _time.time()
            if stop_after_s is not None:
                now = min(now, t0 + stop_after_s)
            t = self.t_last
            while t < now:
                q, dq = state_at(t)
                self.samples.append((t, np.asarray(q, float), dq))
                t += 0.01
            self.t_last = max(t, self.t_last)

        window, between, age = real_window, real_between, real_age

    class FakeOak:
        W, H, device_id, version = 64, 40, "FAKE", "3.8.0"

        def __init__(self, fps=10):
            pass

        def intrinsics(self):
            return {
                "K": [[50, 0, 32], [0, 50, 20], [0, 0, 1]],
                "dist": [0.0] * 14,
                "width": 64,
                "height": 40,
            }

        def latest(self, not_before, timeout_s=2.0):
            _time.sleep(oak_delay_s)
            return max(not_before, _time.time()), np.zeros((40, 64, 3), np.uint8)

        def close(self):
            pass

    return FakeBody, FakeOak


def test_capture_rejects_motion_during_the_exposure(tmp_path, monkeypatch):
    import json
    import time as _time

    capture = pytest.importorskip("capture")
    pytest.importorskip("PIL")
    q_a = np.zeros(29)
    q_a[22:29] = [-1.1, -0.2, 0.3, 0.2, 0.0, 0.0, 0.0]
    q_b = q_a.copy()
    q_b[26:29] = [0.6, 0.4, -0.5]
    # still at A just long enough to trigger, then it moves while the (slow) frame arrives
    script = [(1.0, q_a, 0.0), (0.8, None, 0.5), (3.0, q_b, 0.0)]
    FakeBody, FakeOak = _fake_capture_env(capture, script, _time.time(), oak_delay_s=0.4)
    monkeypatch.setattr(capture, "Body", FakeBody)
    monkeypatch.setattr(capture, "Oak", FakeOak)
    monkeypatch.setattr(capture, "oak_holders", lambda: [])
    monkeypatch.setattr(
        sys, "argv", ["capture.py", "--side", "right", "--target", "1", "--out", str(tmp_path)]
    )
    assert capture.main() == 0
    lines = [json.loads(s) for s in (tmp_path / "poses.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and np.allclose(lines[0]["q"][22:29], q_b[22:29], atol=0.01)


def test_capture_ends_when_joint_data_stops(tmp_path, monkeypatch):
    import time as _time

    capture = pytest.importorskip("capture")
    pytest.importorskip("PIL")
    q_a = np.zeros(29)
    q_a[22:29] = [-1.1, -0.2, 0.3, 0.2, 0.0, 0.0, 0.0]
    FakeBody, FakeOak = _fake_capture_env(
        capture, [(9.0, q_a, 0.0)], _time.time(), stop_after_s=0.3
    )
    monkeypatch.setattr(capture, "Body", FakeBody)
    monkeypatch.setattr(capture, "Oak", FakeOak)
    monkeypatch.setattr(capture, "oak_holders", lambda: [])
    monkeypatch.setattr(capture, "BODY_STALL_EXIT_S", 1.0)
    monkeypatch.setattr(
        sys, "argv", ["capture.py", "--side", "right", "--target", "3", "--out", str(tmp_path)]
    )
    t = _time.monotonic()
    assert capture.main() == 1 and _time.monotonic() - t < 5.0
    assert not (tmp_path / "poses.jsonl").exists()
