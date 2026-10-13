"""The robot the agent designs in: Menagerie's G1 with a YAM gripper on each wrist.

The model is built, not vendored. The inputs are
Menagerie's hand-less g1.xml (29 body joints, the standing keyframe) and the gripper in
`refs/robot/gripper_yam.json`. Each `<side>_wrist_yaw_link` gets a fixed `<side>_gripper` body
carrying boxes and a cylinder (collision in group 3, the same shapes again as visuals in group 2),
plus two sites: `<side>_grip`, between the jaws GRIP_M along the fingers, and `<side>_tip`, the
finger ends. The rubber-hand visual goes. No joint is added: the gripper is rigid, its jaws one box
over their whole travel (the gap between them counts as gripper), so every qpos, keyframe and motion
file stays as it was, and the wrist kinematics are Menagerie's.

The built file lives next to g1.xml, because Menagerie is gitignored and its meshdir is relative. It
carries the spec's hash and is rebuilt whenever the spec changes. `ensure()` rebuilds it on demand
(upper_body does, before it loads the model), `python -m capra.device.robot_model` by hand, and
`just groot-sync-model` before it ships the model to the Thor. Building needs only the standard
library; compiling the result needs mujoco.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = REPO / "refs/robot/gripper_yam.json"
MENAGERIE = "backends/g1_mujoco/assets/menagerie/unitree_g1"
#: repository-relative, like every model path the device passes around
BASE = f"{MENAGERIE}/g1.xml"
MODEL = f"{MENAGERIE}/g1_with_yam.xml"
MODEL_NAME = "g1_with_yam.xml"
SIDES = ("left", "right")
_MARK = "capra robot_model: generated from refs/robot/gripper_yam.json, spec sha256 "
_VISUAL_RGBA = "0.55 0.57 0.6 1"


def load_spec(path: str | Path = SPEC) -> dict:
    return json.loads(Path(path).read_text())


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _z_to(axis) -> list[float]:
    """The quaternion (w x y z) turning +z onto `axis`: MuJoCo's cylinders run along their z."""
    a = [float(x) for x in axis]
    n = math.sqrt(sum(x * x for x in a))
    a = [x / n for x in a]
    c = a[2]  # cos of the angle between +z and a
    if c > 1 - 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    if c < -1 + 1e-12:
        return [0.0, 1.0, 0.0, 0.0]
    # axis of rotation z x a = (-a_y, a_x, 0), angle acos(c)
    s = math.sqrt((1 - c) / 2)
    k = math.sqrt(a[0] ** 2 + a[1] ** 2)
    return [math.sqrt((1 + c) / 2), -a[1] / k * s, a[0] / k * s, 0.0]


def _envelope(spec: dict) -> tuple[list[float], list[float]]:
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for b in spec["boxes"]:
        for i in range(3):
            lo[i] = min(lo[i], b["center"][i] - b["half"][i])
            hi[i] = max(hi[i], b["center"][i] + b["half"][i])
    for c in spec.get("cylinders", []):
        r, h = c["radius"], c["half_length"]
        for i in range(3):
            ext = abs(c["axis"][i]) * h + math.sqrt(max(0.0, 1 - c["axis"][i] ** 2)) * r
            lo[i] = min(lo[i], c["center"][i] - ext)
            hi[i] = max(hi[i], c["center"][i] + ext)
    return lo, hi


def _find_body(root: ET.Element, name: str) -> ET.Element:
    for b in root.iter("body"):
        if b.get("name") == name:
            return b
    raise KeyError(f"the base model has no body {name!r}")


def build_xml(base: str | Path, spec: dict, meshdir: str | None = None) -> str:
    """The G1-with-YAM MJCF text: `base` (Menagerie g1.xml) with the gripper of `spec` on both
    wrists. `meshdir` overrides the compiler's (an absolute path lets the text compile from
    anywhere; the default keeps g1.xml's relative one, for a file written next to it)."""
    root = ET.parse(base).getroot()
    root.set("model", "g1_with_yam")
    if meshdir is not None:
        root.find("compiler").set("meshdir", str(meshdir))
    root.insert(0, ET.Comment(f" {_MARK}{spec_hash(spec)} — do not edit; rebuild instead "))
    lo, hi = _envelope(spec)
    m = float(spec["mass_kg"])
    dx, dy, dz = (hi[i] - lo[i] for i in range(3))
    inertia = [m / 12 * (dy**2 + dz**2), m / 12 * (dx**2 + dz**2), m / 12 * (dx**2 + dy**2)]
    for side in SIDES:
        wy = _find_body(root, f"{side}_wrist_yaw_link")
        for g in list(wy):
            if g.tag == "geom" and "rubber_hand" in (g.get("mesh") or ""):
                wy.remove(g)
        body = ET.SubElement(wy, "body", {"name": f"{side}_gripper", "pos": "0 0 0"})
        ET.SubElement(body, "inertial", {"pos": _fmt(spec["com"]), "mass": f"{m:.6g}",
                                         "diaginertia": _fmt(inertia)})
        shapes = [(b["name"], "box", b["center"], {"size": _fmt(b["half"])})
                  for b in spec["boxes"]]
        shapes += [(c["name"], "cylinder", c["center"],
                    {"size": _fmt([c["radius"], c["half_length"]]), "quat": _fmt(_z_to(c["axis"]))})
                   for c in spec.get("cylinders", [])]
        for name, kind, center, extra in shapes:
            ET.SubElement(body, "geom", {"name": f"{side}_gripper_{name}", "type": kind,
                                         "pos": _fmt(center), "group": "3", "contype": "1",
                                         "conaffinity": "1", **extra})
            ET.SubElement(body, "geom", {"name": f"{side}_gripper_{name}_visual", "type": kind,
                                         "pos": _fmt(center), "group": "2", "contype": "0",
                                         "conaffinity": "0", "density": "0",
                                         "rgba": _VISUAL_RGBA, **extra})
        for site, x in (("grip", spec["grip_m"]), ("tip", spec["tip_m"])):
            ET.SubElement(body, "site", {"name": f"{side}_{site}", "pos": _fmt([x, 0, 0]),
                                         "size": "0.006", "rgba": "1 0.4 0.1 1", "group": "5"})
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def model_spec_hash(path: str | Path) -> str | None:
    """The spec hash a built model was generated from (its header mark), or None when the file is
    missing or carries no mark."""
    try:
        with open(path, encoding="utf-8") as f:
            head = f.read(512)
    except OSError:
        return None
    i = head.find(_MARK)
    return head[i + len(_MARK):].split()[0] if i >= 0 else None


def resolve(path: str | Path) -> Path:
    """A model path as the platform means it: absolute paths as given, relative ones against the
    repository root (not the caller's working directory)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO / p


def ensure(path: str | Path = MODEL, spec_path: str | Path = SPEC) -> Path:
    """Make sure the G1-with-YAM model at `path` exists and matches the spec; rebuild it
    (atomically, next to its g1.xml) when it is missing or older than the spec. Any other model
    path is returned untouched. A rebuild that cannot be written (a read-only tree) leaves what is
    there and says so on stderr; a missing model then fails where it is loaded, with the recipe in
    the message. Returns the resolved (absolute) path."""
    p = resolve(path)
    if p.name != MODEL_NAME:
        return p
    base = p.parent / "g1.xml"
    if not base.exists():
        return p
    spec = load_spec(spec_path)
    h = spec_hash(spec)
    if model_spec_hash(p) == h:
        return p
    text = build_xml(base, spec)
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=".g1_with_yam.", suffix=".xml", dir=p.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        # mkstemp makes 0600: the jailed agent (another user) loads this file too
        os.chmod(tmp, 0o644)
        os.replace(tmp, p)
        tmp = None
    except OSError as exc:
        print(f"[robot_model] could not rebuild {p} ({exc}); "
              f"{'using the older file' if p.exists() else 'no model'}", file=sys.stderr)
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--model", default=str(REPO / MODEL))
    ap.add_argument("--check", action="store_true", help="also compile it with mujoco")
    args = ap.parse_args(argv)
    p = ensure(args.model)
    if not p.exists():
        print(f"[robot_model] {p} missing: fetch Menagerie first (scripts/install_g1.sh)",
              file=sys.stderr)
        return 1
    print(f"[robot_model] {p} (spec {spec_hash(load_spec())})")
    if args.check:
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(p))
        print(f"[robot_model] compiles: nq={m.nq} nbody={m.nbody} ngeom={m.ngeom}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
