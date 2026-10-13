#!/usr/bin/env python3
"""Capture a head-OAK eye-to-hand calibration session on the Thor.

READ-ONLY for the robot: it opens the head OAK (exclusive) and SUBSCRIBES to
the drive server's body wire for joint angles. It never commands anything.

Setup: robot on the gantry, SONIC OFF (arms limp, hand-guided), the drive
unit up for the body wire (e.g. `just groot-up none`), every OAK server stopped
(`just groot-oak-stop`: the oak / oak_stereo units and a hand-launched
oak_server). A ChArUco board is clamped RIGIDLY to one gripper; one arm per
session.

Guide the arm through 15-25 poses in front of the face, with large changes of
WRIST ORIENTATION (pure translations make the problem degenerate). Hold each
pose still for about a second: the tool captures automatically once the arm
is still and the pose differs enough from every earlier one.

    capture.py --side left                     # auto-capture on stillness
    capture.py --side left --manual            # Enter captures (still-gated)
    capture.py --snap 3                        # just a few board frames (for board.py identify)

Writes ~/head_calib/<stamp>_<side>/{intrinsics.json, session.json, poses.jsonl, frames/NNN.png}.
Solve on the Mac: just groot-headcalib-pull && just groot-headcalib-solve <session> <board.json>
"""

import argparse
import json
import math
import select
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam_a  # noqa: E402
from fk import ArmFK, arm_q  # noqa: E402

BODY_WIRE = "tcp://127.0.0.1:5573"
MAX_BODY_AGE_S = 0.3  # newest joint sample older than this (vs wall clock) = telemetry stalled
BODY_STALL_EXIT_S = 10.0
BRACKET_S = 0.1  # joints are taken from +-this around the exposure
ARM = {"left": slice(15, 22), "right": slice(22, 29)}


class Stop(Exception):
    pass


def _on_signal(signum, frame):
    raise Stop(signal.Signals(signum).name)


class Body:
    """Latest arm joint samples from the drive server's body wire (JSON 'state' topic)."""

    def __init__(self, endpoint: str):
        import zmq

        self.zmq = zmq
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"state")
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(endpoint)
        self.samples = deque(maxlen=400)

    def pump(self, wait_s: float = 0.0) -> None:
        deadline = time.monotonic() + wait_s
        while True:
            timeout_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if not self.sock.poll(timeout_ms):
                return
            parts = self.sock.recv_multipart()
            m = json.loads(parts[1])
            self.samples.append(
                (float(m["t"]), np.asarray(m["q"], float), np.asarray(m["dq"], float))
            )
            deadline = time.monotonic()  # drain what is queued, then return

    def window(self, seconds: float):
        """Samples of the last `seconds`; empty if the newest one is stale vs the wall clock."""
        if not self.samples or time.time() - self.samples[-1][0] > MAX_BODY_AGE_S:
            return []
        t_end = self.samples[-1][0]
        return [s for s in self.samples if s[0] >= t_end - seconds]

    def between(self, t0: float, t1: float):
        return [s for s in self.samples if t0 <= s[0] <= t1]

    def age(self) -> float:
        return time.time() - self.samples[-1][0] if self.samples else float("inf")


class Oak:
    """Head OAK CAM_A at its native 1280x800, depthai v3. Always closed on exit.

    Built by cam_a: the sensor mode pinned, raw NV12, undistortion off: the same
    construction the `oak` / `oak_stereo` units serve, so the image solved in here is the image
    the robot later points in.
    """

    def __init__(self, fps: int = 10):
        import depthai as dai

        self.dai = dai
        self.version = dai.__version__
        if int(self.version.split(".")[0]) < 3:
            raise RuntimeError(
                f"depthai {self.version}: this tool needs the v3 API "
                "(backends/g1_real/venv has 3.x; do not run it from the runtime venv, $CAPRA_PY)"
            )
        self.geometry = None
        self.dev = cam_a.open_device(dai)
        try:
            self.W, self.H = cam_a.native_size(self.dev, dai)
            self.intr = cam_a.intrinsics(self.dev, dai, self.W, self.H)
            self.K = np.array(self.intr["K"], float)
            self.dist, self.model = self.intr["dist"], self.intr["model"]
            self.device_id = self.intr["device_id"]
            self.pipe = dai.Pipeline(self.dev)
            _, out = cam_a.cam_a_output(self.pipe, dai, self.W, self.H, fps)
            self.q = out.createOutputQueue(maxSize=1, blocking=False)
            self.pipe.start()
        except BaseException:
            self.close()
            raise

    def intrinsics(self) -> dict:
        """The EEPROM record plus frame_geometry (cam_a.frame_geometry of the first frame).

        It is what the frame says it is (None if it says nothing), so a solve can be checked
        against the image it actually got: raw, not undistorted, at the native size.
        """
        if self.geometry is None:
            deadline = time.monotonic() + 2.0
            while self.geometry is None and time.monotonic() < deadline:
                msg = self.q.tryGet()
                if msg is None:
                    time.sleep(0.01)
                    continue
                self.geometry = cam_a.frame_geometry(msg) or {}
        return {**self.intr, "frame_geometry": self.geometry or None}

    def latest(self, not_before: float, timeout_s: float = 2.0):
        """(t_cap in Thor time.time(), RGB array) for a frame captured at or after not_before."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            msg = self.q.tryGet()
            if msg is None:
                time.sleep(0.01)
                continue
            t_cap = cam_a.t_cap(self.dai, msg)
            if t_cap >= not_before:
                return t_cap, msg.getCvFrame()[..., ::-1]
        return None, None

    def close(self) -> None:
        for step in ("pipe", "dev"):
            obj = getattr(self, step, None)
            try:
                if obj is not None:
                    obj.stop() if step == "pipe" else obj.close()
            except Exception:
                pass


def oak_holders() -> list:
    """Other processes holding the OAK (cam_a.oak_holders: what each runs, read from /proc; the
    HOLDERS regex only where there is no /proc); this one and its parent do not count."""
    return cam_a.oak_holders(exclude_pids=cam_a.own_pids())


def rot_angle_deg(Ra, Rb) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


def save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(np.ascontiguousarray(rgb)).save(path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--side", choices=["left", "right"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--target", type=int, default=20)
    ap.add_argument(
        "--still-dq",
        type=float,
        default=0.03,
        help="max |arm joint velocity| [rad/s] to count as still",
    )
    ap.add_argument("--still-s", type=float, default=0.8)
    ap.add_argument(
        "--min-rot-deg",
        type=float,
        default=12.0,
        help="new pose must rotate the wrist this much from every earlier one",
    )
    ap.add_argument("--min-move-m", type=float, default=0.05, help="... or move the wrist this far")
    ap.add_argument(
        "--manual",
        action="store_true",
        help="capture on Enter (still-gated) instead of automatically",
    )
    ap.add_argument(
        "--snap", type=int, default=0, help="only save N frames (board identification); no arm data"
    )
    ap.add_argument("--body", default=BODY_WIRE)
    a = ap.parse_args()
    if not a.snap and not a.side:
        ap.error("--side is required unless --snap")

    holders = oak_holders()
    if holders:
        print("[capture] the OAK is held by another process (access is exclusive):")
        for line in holders:
            print("          " + line)
        print(
            "          stop it first: just groot-oak-stop "
            "(stops the oak / oak_stereo units through the supervisor)"
        )
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = a.out or Path.home() / "head_calib" / (f"{stamp}_snap" if a.snap else f"{stamp}_{a.side}")
    (out / "frames").mkdir(parents=True, exist_ok=True)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)
    oak = None
    try:
        oak = Oak()
        (out / "intrinsics.json").write_text(json.dumps(oak.intrinsics(), indent=2))
        print(f"[capture] OAK {oak.device_id} CAM_A {oak.W}x{oak.H} depthai {oak.version} -> {out}")

        if a.snap:
            for i in range(a.snap):
                t, rgb = oak.latest(time.time())
                if rgb is None:
                    print("[capture] no frame from the OAK")
                    return 1
                save_png(out / "frames" / f"snap_{i:02d}.png", rgb)
                print(
                    f"[capture] saved frames/snap_{i:02d}.png — "
                    "move the board a little between snaps"
                )
                time.sleep(1.0)
            return 0

        body = Body(a.body)
        body.pump(3.0)
        if not body.samples:
            print(f"[capture] no joint data on {a.body}: start the drive unit (just groot-up none)")
            return 2
        fk = ArmFK()
        (out / "session.json").write_text(
            json.dumps(
                {
                    "side": a.side,
                    "started": stamp,
                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                },
                indent=2,
            )
        )
        captured = []  # (T_torso_wrist)
        print(
            f"[capture] {a.side} arm: guide it through {a.target} poses; hold each still ~1 s. "
            f"{'Press Enter to capture.' if a.manual else 'Captures automatically.'} Ctrl-C ends."
        )
        still_since = None
        last_hint = 0.0
        stalled_since = None
        while len(captured) < a.target:
            body.pump(0.05)
            if body.age() > MAX_BODY_AGE_S:
                still_since = None
                stalled_since = stalled_since or time.monotonic()
                if time.monotonic() - stalled_since > BODY_STALL_EXIT_S:
                    print(
                        f"[capture] joint data stopped for {BODY_STALL_EXIT_S:.0f} s "
                        "(drive unit down?); ending"
                    )
                    return 1
                if time.monotonic() - last_hint > 3.0:
                    print(f"[capture] waiting for joint data (newest is {body.age():.1f} s old)")
                    last_hint = time.monotonic()
                continue
            stalled_since = None
            win = body.window(a.still_s)
            if len(win) < 3:
                continue
            q_arm = np.array([s[1][ARM[a.side]] for s in win])
            dq_max = float(np.max(np.abs([s[2][ARM[a.side]] for s in win])))
            q_range = float(np.max(q_arm.max(0) - q_arm.min(0)))
            span = win[-1][0] - win[0][0]
            still = dq_max < a.still_dq and q_range < 0.01 and span >= a.still_s * 0.8
            if not still:
                still_since = None
                continue
            still_since = still_since or win[0][0]
            q29 = np.mean([s[1] for s in win], axis=0)
            T = fk.wrist(a.side, arm_q(q29, a.side))
            nearest_rot = min(
                (rot_angle_deg(T[:3, :3], P[:3, :3]) for P in captured), default=999.0
            )
            nearest_move = min(
                (float(np.linalg.norm(T[:3, 3] - P[:3, 3])) for P in captured), default=999.0
            )
            if nearest_rot < a.min_rot_deg and nearest_move < a.min_move_m:
                if time.monotonic() - last_hint > 3.0:
                    print(
                        f"[capture] too close to an earlier pose (rotated {nearest_rot:.0f} deg, "
                        f"moved {nearest_move * 100:.0f} cm) — change the wrist orientation"
                    )
                    last_hint = time.monotonic()
                continue
            if a.manual:
                if not select.select([sys.stdin], [], [], 0)[0]:
                    continue
                if sys.stdin.readline() == "":
                    print("[capture] stdin closed; ending")
                    break
            t_cap, rgb = oak.latest(not_before=still_since + 0.1)
            if rgb is None:
                print("[capture] no fresh OAK frame; holding off")
                continue
            # The arm must be still THROUGH the exposure, and the joints are taken
            # around it, not from before the (possibly long) wait for a frame.
            wait_until = time.monotonic() + 0.5
            while (
                not body.samples or body.samples[-1][0] < t_cap + BRACKET_S
            ) and time.monotonic() < wait_until:
                body.pump(0.05)
            span = body.between(still_since, t_cap + BRACKET_S)
            around = body.between(t_cap - BRACKET_S, t_cap + BRACKET_S)
            ok = (
                len(around) >= 3
                and bool(span)
                and span[-1][0] >= t_cap + BRACKET_S * 0.5
                and float(np.max(np.abs([s[2][ARM[a.side]] for s in span]))) < a.still_dq
                and float(np.max(np.ptp([s[1][ARM[a.side]] for s in span], axis=0))) < 0.01
            )
            if not ok:
                print(
                    "[capture] arm moved (or joint data missing) around the exposure; "
                    "hold still and retry"
                )
                still_since = None
                continue
            q29 = np.mean([s[1] for s in around], axis=0)
            dq_max = float(np.max(np.abs([s[2][ARM[a.side]] for s in span])))
            q_range = float(np.max(np.ptp([s[1][ARM[a.side]] for s in span], axis=0)))
            win = around
            T = fk.wrist(a.side, arm_q(q29, a.side))
            idx = len(captured)
            name = f"frames/{idx:03d}.png"
            save_png(out / name, rgb)
            rec = {
                "image": name,
                "side": a.side,
                "q": q29.round(6).tolist(),
                "t_cap": t_cap,
                "t_body": float(np.mean([s[0] for s in win])),
                "dq_max": dq_max,
                "q_range": q_range,
                "n_body": len(win),
            }
            with (out / "poses.jsonl").open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            captured.append(T)
            where = (
                "first pose"
                if idx == 0
                else f"{nearest_rot:.0f} deg / {nearest_move * 100:.0f} cm from nearest"
            )
            print(
                f"[capture] {idx + 1}/{a.target}  wrist at "
                f"({T[0, 3]:+.2f}, {T[1, 3]:+.2f}, {T[2, 3]:+.2f}) m, {where} — move on"
            )
            still_since = None
            body.samples.clear()
        print(f"[capture] done: {len(captured)} poses in {out}")
        return 0
    except Stop as e:
        print(f"[capture] stopped ({e}); {out} keeps what was captured")
        return 0
    finally:
        if oak is not None:
            oak.close()


if __name__ == "__main__":
    sys.exit(main())
