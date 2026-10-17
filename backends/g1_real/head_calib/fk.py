"""Forward kinematics torso_link -> {left,right}_wrist_yaw_link from the G1 URDF.

numpy + stdlib only (no mujoco), so it runs on the Mac and the Thor alike.
The stock G1 arm chain is seven revolute joints per side; the
G1+YAM model has the same chain, so the wrist frame is the same with the
grippers on. The head camera and both arms hang off torso_link, which is why
the eye-to-hand calibration uses torso_link as its base (pelvis sway and the
waist joints drop out).

The grip point between the YAM jaws is the solver's: the same
refs/robot/gripper_yam.json asena/device/upper_body.py reads, with a copy
vendored into g1_arm_chain.json for the Thor, where refs/ may not be synced.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DEFAULT_URDF = REPO / "backends/g1_mujoco/assets/robots/g1/g1.urdf"
# The URDF is gitignored and never synced to the Thor; this vendored extract of
# the arm chains + d435_joint (python fk.py --export-chain) stands in for it.
VENDORED_CHAIN = Path(__file__).resolve().parent / "g1_arm_chain.json"
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw"]

# The YAM gripper's points, from the ONE spec the solver, the validator and the
# renders use: grip_m (between the jaws, where a held object sits;
# a prior until the head calibration measures it) and tip_m (the finger ends), both measured
# from the wrist_yaw_link origin along fingers_axis; jaw_axis is the axis the
# jaws close along. 'just groot-sync' ships only backends/g1_real/, so the Thor
# may lack refs/: then the copy --export-chain wrote into g1_arm_chain.json
# stands in. tests/test_torso_frame_and_landing.py holds the two equal — re-export
# (python fk.py --export-chain) whenever the spec's grip changes.
GRIPPER_SPEC = REPO / "refs/robot/gripper_yam.json"
GRIPPER_KEYS = ("grip_m", "tip_m", "fingers_axis", "jaw_axis")


def _gripper_fields(d: dict) -> dict:
    return {"grip_m": float(d["grip_m"]), "tip_m": float(d["tip_m"]),
            "fingers_axis": [float(v) for v in d["fingers_axis"]],
            "jaw_axis": [float(v) for v in d["jaw_axis"]]}


def load_gripper(spec: Path = GRIPPER_SPEC) -> dict:
    """{grip_m, tip_m, fingers_axis, jaw_axis, source}: from the spec when the
    file exists (source "spec"), else from g1_arm_chain.json's vendored copy
    (source "vendored")."""
    if Path(spec).exists():
        return {**_gripper_fields(json.loads(Path(spec).read_text())), "source": "spec"}
    data = json.loads(VENDORED_CHAIN.read_text())
    if "gripper" not in data:
        raise FileNotFoundError(f"no gripper spec at {spec} and no vendored copy in "
                                f"{VENDORED_CHAIN.name} (python fk.py --export-chain)")
    return {**_gripper_fields(data["gripper"]), "source": "vendored"}


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    return T


def _floats(s, n=3):
    return tuple(float(v) for v in (s or " ".join(["0"] * n)).split())


class ArmFK:
    def __init__(self, urdf: Path = DEFAULT_URDF):
        self.gripper = load_gripper()
        if not Path(urdf).exists():
            self._load_vendored()
            return
        root = ET.parse(urdf).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            a = j.find("axis")
            self.joints[j.get("name")] = {
                "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                "type": j.get("type"),
                "origin": transform(_floats(o.get("xyz") if o is not None else None),
                                    _floats(o.get("rpy") if o is not None else None)),
                "axis": _floats(a.get("xyz") if a is not None else "1 0 0"),
            }

    def _load_vendored(self):
        data = json.loads(VENDORED_CHAIN.read_text())
        self.joints = {}
        for name, j in data["joints"].items():
            self.joints[name] = {"parent": j["parent"], "child": j["child"], "type": j["type"],
                                 "origin": transform(j["xyz"], j["rpy"]), "axis": tuple(j["axis"])}

    def export(self, urdf: Path = DEFAULT_URDF) -> dict:
        root = ET.parse(urdf).getroot()
        keep = {f"{side}_{j}_joint" for side in ("left", "right") for j in ARM_JOINTS}
        keep.add("d435_joint")
        out = {}
        for j in root.findall("joint"):
            if j.get("name") not in keep:
                continue
            o, a = j.find("origin"), j.find("axis")
            out[j.get("name")] = {"parent": j.find("parent").get("link"),
                                  "child": j.find("child").get("link"),
                                  "type": j.get("type"),
                                  "xyz": list(_floats(o.get("xyz") if o is not None else None)),
                                  "rpy": list(_floats(o.get("rpy") if o is not None else None)),
                                  "axis": list(_floats(a.get("xyz") if a is not None else "1 0 0"))}
        # the grip copy comes from the spec itself, never from an older vendored copy
        grip = _gripper_fields(json.loads(GRIPPER_SPEC.read_text()))
        return {"source": str(Path(urdf).relative_to(REPO)), "joints": out,
                "gripper": {**grip, "source": str(GRIPPER_SPEC.relative_to(REPO))}}

    def chain(self, side: str):
        names = [f"{side}_{j}_joint" for j in ARM_JOINTS]
        assert self.joints[names[0]]["parent"] == "torso_link", "arm chain must start at torso_link"
        for a, b in zip(names, names[1:]):
            assert self.joints[b]["parent"] == self.joints[a]["child"], f"{b} does not follow {a}"
        return names

    def wrist(self, side: str, q7) -> np.ndarray:
        """T_torso<-wrist_yaw_link (maps wrist-frame points into torso_link)
        for 7 arm angles [rad]."""
        q7 = np.asarray(q7, float)
        assert q7.shape == (7,), q7.shape
        T = np.eye(4)
        for name, q in zip(self.chain(side), q7):
            j = self.joints[name]
            T = T @ j["origin"] @ axis_angle(j["axis"], q)
        return T

    def point(self, side: str, q7, anchor: str = "grip") -> np.ndarray:
        """A gripper point in torso_link (3,): the wrist_yaw_link origin
        (anchor "wrist"), the grip between the jaws ("grip", grip_m along
        fingers_axis) or the finger ends ("tip", tip_m) — the points the solver's
        anchor= places and its <side>_grip / <side>_tip sites mark."""
        g = self.gripper
        d = {"wrist": 0.0, "grip": g["grip_m"], "tip": g["tip_m"]}.get(anchor)
        if d is None:
            raise ValueError(f"anchor must be 'wrist', 'grip' or 'tip', not {anchor!r}")
        local = np.append(d * np.asarray(g["fingers_axis"], float), 1.0)
        return (self.wrist(side, q7) @ local)[:3]

    def d435_prior(self) -> np.ndarray:
        """Stock RealSense frame (T_torso<-d435_link): the slot our OAK sits in. x = view axis."""
        j = self.joints["d435_joint"]
        assert j["parent"] == "torso_link"
        return j["origin"]


def arm_q(q29, side: str) -> np.ndarray:
    """The 7 arm angles of one side from a 29-dof G1 joint vector (Unitree order:
    legs 0-11, waist 12-14, left arm 15-21, right arm 22-28)."""
    q29 = np.asarray(q29, float)
    assert q29.shape == (29,), q29.shape
    return q29[15:22] if side == "left" else q29[22:29]


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--export-chain"]:
        VENDORED_CHAIN.write_text(json.dumps(ArmFK().export(), indent=1) + "\n")
        print(f"wrote {VENDORED_CHAIN}")
    else:
        sys.exit("usage: fk.py --export-chain")
