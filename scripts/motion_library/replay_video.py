#!/usr/bin/env python3
"""Replay upper-body trajectories kinematically in MuJoCo and write mp4 videos.

Input is either the gesture library (`refs/robot/poses/gestures.json`: each entry rebuilt as
approach + hold + return from the idle pose with its recorded parameters) or trajectory files in
the `upper_body` tool's format ({"t": [...], "q": [[17]...]}, optionally "targets_m" and "name").
Every frame shows the front and the left side, the wrist targets as red spheres, the time and the
phase. Legs stay in the model's standing keyframe (SONIC balances them); the arms are interpolated
between rows exactly as the drive does (linear); nothing is simulated — this is the COMMANDED
motion, the arm joints track 86–111 % of the excursion. The model gets a lit floor and a sky
for the picture only (MjSpec); collisions are not evaluated here.

    uv run --with mujoco --with imageio-ffmpeg --with pillow \\
        python scripts/motion_library/replay_video.py --out data/g1_gestures
    # all gestures, a 2x3 grid video and six-frame filmstrips
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from capra.device import upper_body as ub  # noqa: E402

VIEW_W, VIEW_H, HEADER = 640, 480, 44
FRONT, SIDE = 180, 90  # camera azimuths


def sample(traj: dict, fps: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(traj["t"], dtype=float)
    q = np.asarray(traj["q"], dtype=float)
    ts = np.arange(0.0, t[-1] + 1e-9, 1.0 / fps)
    qs = np.column_stack([np.interp(ts, t, q[:, k]) for k in range(q.shape[1])])
    return ts, qs


def phase_at(t: float, approach_s: float, hold_s: float) -> str:
    if t < approach_s:
        return "approach"
    if t < approach_s + hold_s:
        return "hold"
    return "return"


class Stage:
    def __init__(self, model_xml: str | Path, door: dict | None = None, scene: list | None = None):
        import mujoco

        self.mujoco = mujoco
        self.z0 = ub._load(model_xml)["z0"]  # the floor in the model's frame (sole bottoms)
        spec = mujoco.MjSpec.from_file(str(Path(model_xml)))
        wb = spec.worldbody
        self.door = door
        self.scene = scene
        if door:
            self._add_door(spec, wb, door)
        if scene:
            # the agent's scene boxes, drawn as validate() sees them (visual only here)
            ub.add_scene_geoms(spec, scene, self.z0, collide=False)
        floor = wb.add_geom()
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size[:] = [4, 4, 0.1]
        floor.pos[:] = [0, 0, self.z0]
        floor.rgba[:] = [0.92, 0.92, 0.9, 1]
        floor.contype = floor.conaffinity = 0
        for pos, direction, shadow in (
            ([0.6, -1.2, 2.2], [-0.3, 0.5, -1], True),
            ([-1.0, 1.5, 2.0], [0.4, -0.6, -1], False),
        ):
            light = wb.add_light()
            light.pos[:] = pos
            light.dir[:] = direction
            light.castshadow = shadow
        sky = spec.add_texture()
        sky.name = "sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1[:] = [1, 1, 1]
        sky.rgb2[:] = [0.85, 0.88, 0.92]
        sky.width = sky.height = 64
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetData(self.m, self.d)
        if self.m.nkey:
            self.d.qpos[:] = self.m.key_qpos[0]
        self.key = self.d.qpos.copy()
        jids = [
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ub.UPPER_BODY_JOINTS
        ]
        self.qadr = [int(self.m.jnt_qposadr[j]) for j in jids]
        self.r = mujoco.Renderer(self.m, VIEW_H, VIEW_W)
        self.t = 0.0  # the replay clock, for the door's scripted swing
        self._door_adr = None
        if door:
            jd = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "imag_door_hinge")
            jl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "imag_lever")
            self._door_adr = (int(self.m.jnt_qposadr[jd]), int(self.m.jnt_qposadr[jl]))

    def _add_door(self, spec, wb, door: dict) -> None:
        """An IMAGINED door on the stage — picture only, no contacts: a frame, a panel on a hinge
        at the far edge, a lever handle on the robot's side. Geometry in the robot's frame (x
        forward, y left, z up from the floor); the panel plane sits at door["panel_x"]."""
        mujoco = self.mujoco
        z0 = self.z0
        px = float(door.get("panel_x", 0.55))
        hinge_y = float(door.get("hinge_y", 0.45))  # the hinge edge (left of the robot)
        width = float(door.get("width", 0.9))
        height = float(door.get("height", 2.05))
        lever = door.get("lever", [px, -0.30, 1.02])  # [x, y, z_up] of the lever's pivot
        # the frame: two posts and a lintel, dark
        for y in (hinge_y + 0.04, hinge_y - width - 0.04):
            g = wb.add_geom()
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size[:] = [0.03, 0.03, height / 2 + 0.03]
            g.pos[:] = [px, y, z0 + height / 2 + 0.03]
            g.rgba[:] = [0.25, 0.22, 0.2, 1]
            g.contype = g.conaffinity = 0
        g = wb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = [0.03, width / 2 + 0.07, 0.03]
        g.pos[:] = [px, hinge_y - width / 2, z0 + height + 0.06]
        g.rgba[:] = [0.25, 0.22, 0.2, 1]
        g.contype = g.conaffinity = 0
        # the panel, hinged at the far edge; translucent so the front camera still sees the arm
        panel = wb.add_body()
        panel.name = "imag_door_panel"
        panel.pos[:] = [px, hinge_y, z0]
        j = panel.add_joint()
        j.name = "imag_door_hinge"
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis[:] = [0, 0, 1]
        g = panel.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = [0.02, width / 2, height / 2]
        g.pos[:] = [0, -width / 2, height / 2]
        g.rgba[:] = [0.72, 0.56, 0.42, 0.55]
        g.contype = g.conaffinity = 0
        # the lever: a short bar on the robot's side of the panel, rotating about the door normal
        lv = panel.add_body()
        lv.name = "imag_lever_body"
        lv.pos[:] = [-0.05, float(lever[1]) - hinge_y, float(lever[2])]
        jl = lv.add_joint()
        jl.name = "imag_lever"
        jl.type = mujoco.mjtJoint.mjJNT_HINGE
        jl.axis[:] = [1, 0, 0]
        for size, pos, kind in (
            ([0.02, 0.02, 0.01], [0, 0, 0], mujoco.mjtGeom.mjGEOM_CYLINDER),  # the rose
            ([0.011, 0.06, 0.011], [0, 0.06, 0], mujoco.mjtGeom.mjGEOM_BOX),  # the lever arm
        ):
            g = lv.add_geom()
            g.type = kind
            g.size[:] = size
            g.pos[:] = pos
            if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                g.quat[:] = [0.7071, 0, 0.7071, 0]  # axis along x
            g.rgba[:] = [0.75, 0.75, 0.78, 1]
            g.contype = g.conaffinity = 0

    def _scripted(self, spec: dict | None) -> float:
        """A hinge angle (rad) from {t0, t1, deg}: 0 before t0, ramps to deg by t1, holds after."""
        if not spec:
            return 0.0
        t0, t1, deg = float(spec.get("t0", 0)), float(spec.get("t1", 0)), float(spec.get("deg", 0))
        if self.t <= t0 or t1 <= t0:
            return 0.0
        f = min(1.0, (self.t - t0) / (t1 - t0))
        f = 0.5 - 0.5 * np.cos(np.pi * f)
        return np.radians(deg) * f

    def pose(self, q17, base_xy=None) -> None:
        """Set the upper body; `base_xy` slides the whole robot in the floor plane (a step drawn
        as a translation — the gait is NOT simulated, the legs stay in the standing pose)."""
        self.d.qpos[:] = self.key
        if base_xy is not None:
            self.d.qpos[0] = self.key[0] + float(base_xy[0])
            self.d.qpos[1] = self.key[1] + float(base_xy[1])
        for a, v in zip(self.qadr, q17):
            self.d.qpos[a] = float(v)
        if self._door_adr is not None:
            self.d.qpos[self._door_adr[0]] = self._scripted(self.door.get("swing"))
            self.d.qpos[self._door_adr[1]] = -self._scripted(self.door.get("press"))
        self.mujoco.mj_forward(self.m, self.d)

    def frame(self, q17, targets: dict | None, az: int, base_xy=None) -> np.ndarray:
        mujoco = self.mujoco
        self.pose(q17, base_xy)
        shift = np.array([base_xy[0], base_xy[1], 0.0]) if base_xy is not None else np.zeros(3)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if self.door or self.scene:
            cam.lookat[:] = [0.3, -0.1, 1.0]
            cam.distance, cam.azimuth, cam.elevation = 2.3, az, -10
        else:
            cam.lookat[:] = [0.05, 0, 0.98]
            cam.distance, cam.azimuth, cam.elevation = 1.9, az, -8
        self.r.update_scene(self.d, cam)
        scn = self.r.scene
        for side, xyz in (targets or {}).items():
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.02, 0, 0]),
                np.array(xyz, dtype=float) + np.array([0, 0, self.z0]) + shift,
                np.eye(3).flatten(),
                np.array([1, 0.1, 0.1, 0.85], dtype=np.float32),
            )
            scn.ngeom += 1
        return self.r.render().copy()


def tile(stage: Stage, q17, targets, title: str, sub: str, base_xy=None):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (2 * VIEW_W, VIEW_H + HEADER), "white")
    # with a door the front camera would look at the panel: behind the right shoulder + right side
    a1, a2 = (FRONT, SIDE) if not (stage.door or stage.scene) else (330, 270)
    im.paste(Image.fromarray(stage.frame(q17, targets, a1, base_xy)), (0, HEADER))
    im.paste(Image.fromarray(stage.frame(q17, targets, a2, base_xy)), (VIEW_W, HEADER))
    dr = ImageDraw.Draw(im)
    dr.text((10, 8), title, fill="black")
    dr.text((10, 26), sub, fill=(90, 90, 90))
    dr.text((VIEW_W + 10, 26), "left side · red spheres = wrist targets", fill=(90, 90, 90))
    return im


def write_video(path: Path, frames, fps: float):
    import imageio_ffmpeg

    it = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    gen = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, quality=7, pix_fmt_out="yuv420p")
    gen.send(None)
    gen.send(np.ascontiguousarray(first).tobytes())
    for f in it:
        gen.send(np.ascontiguousarray(f).tobytes())
    gen.close()


def gesture_trajectories(lib_path: Path, model_xml, names=None) -> list[dict]:
    lib = json.load(open(lib_path))
    idle = lib["idle"]
    out = []
    for name, ent in lib.items():
        if name.startswith("_") or name == "idle" or (names and name not in names):
            continue
        ex = ent.get("example", {})
        approach, hold, gain = ex.get("duration_s", 2.5), ex.get("hold_s", 1.0), ex.get("gain", 1.3)
        sol = ub.solve_hands(ent["targets_m"], idle, model_xml)
        traj = ub.trajectory_between(
            idle,
            sol["q"],
            duration_s=approach,
            hold_s=hold,
            back=True,
            gain=gain,
            via=sol["via"],
            model_xml=model_xml,
        )
        rep = ub.validate(traj, model_xml, q_now=idle)
        out.append(
            {
                "name": name,
                "traj": traj,
                "targets_m": ent["targets_m"],
                "approach_s": approach,
                "hold_s": hold,
                "desc": ent.get("desc", ""),
                "valid": rep["ok"],
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gestures", type=Path, default=REPO / "refs/robot/poses/gestures.json")
    ap.add_argument(
        "--traj", nargs="*", type=Path, default=[], help="trajectory JSON files (tool format)"
    )
    ap.add_argument("--names", nargs="*", help="subset of gesture names")
    ap.add_argument("--model", default=ub.DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=Path("data/g1_gestures"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument(
        "--door",
        action="store_true",
        help="stage an imagined door from the trajectory file's 'door' key (panel, lever, swing)",
    )
    ap.add_argument(
        "--scene",
        nargs="?",
        const="auto",
        help="draw scene boxes: a JSON file with a list (or a 'scene' key), or no value "
        "to take the 'scene' key of the trajectory files",
    )
    a = ap.parse_args(argv)
    from PIL import Image

    a.out.mkdir(parents=True, exist_ok=True)
    door = None
    if a.door:
        for p in a.traj:
            door = json.load(open(p)).get("door") or door
        door = door or {}
    scene = None
    if a.scene:
        srcs = list(a.traj) if a.scene == "auto" else [Path(a.scene)]
        for p in srcs:
            d = json.load(open(p))
            scene = (d.get("scene") if isinstance(d, dict) else d) or scene
    stage = Stage(a.model, door=door, scene=scene)
    items = (
        gesture_trajectories(a.gestures, a.model, a.names)
        if a.gestures and a.gestures.exists()
        else []
    )
    for p in a.traj:
        tr = json.load(open(p))
        items.append(
            {
                "name": tr.get("name", p.stem),
                "traj": {"t": tr["t"], "q": tr["q"]},
                "targets_m": tr.get("targets_m"),
                "approach_s": tr.get("approach_s", tr["t"][-1]),
                "hold_s": tr.get("hold_s", 0.0),
                "desc": tr.get("text", tr.get("desc", "")),
                "valid": None,
                # optional per-row [x, y] of the robot's base: a step drawn as a slide
                "base_xy": tr.get("base_xy"),
            }
        )
    rendered = {}
    for it in items:
        ts, qs = sample(it["traj"], a.fps)
        bases = None
        if it.get("base_xy"):
            bxy = np.asarray(it["base_xy"], dtype=float)
            tt = np.asarray(it["traj"]["t"], dtype=float)
            bases = np.column_stack([np.interp(ts, tt, bxy[:, k]) for k in range(2)])
        frames = []
        for i, (t, q) in enumerate(zip(ts, qs)):
            stage.t = float(t)
            ph = phase_at(t, it["approach_s"], it["hold_s"])
            sub = f"t = {t:4.1f} s  {ph:8s}  commanded (gain applied); the arms track 86–111 %"
            if bases is not None:
                sub += (
                    f"  · base x {bases[i][0]:+.2f} m (a step drawn as a slide, gait not simulated)"
                )
            frames.append(
                np.asarray(
                    tile(
                        stage,
                        q,
                        it["targets_m"],
                        f"{it['name']} — {it['desc']}",
                        sub,
                        bases[i] if bases is not None else None,
                    )
                )
            )
        rendered[it["name"]] = frames
        write_video(a.out / f"{it['name']}.mp4", frames, a.fps)
        # a six-frame filmstrip for a glance without playing
        picks = np.linspace(0, len(frames) - 1, 6).astype(int)
        strip = Image.new("RGB", (6 * VIEW_W, VIEW_H + HEADER), "white")
        for i, k in enumerate(picks):
            strip.paste(Image.fromarray(frames[k][:, :VIEW_W]), (i * VIEW_W, 0))
        strip.save(a.out / f"{it['name']}_filmstrip.png")
        print(
            f"  {it['name']}: {len(frames)} frames, {ts[-1]:.1f} s, valid={it['valid']} "
            f"-> {a.out / (it['name'] + '.mp4')}"
        )
    if not a.no_grid and len(rendered) > 1:
        names = list(rendered)
        cols = 2
        rows = (len(names) + cols - 1) // cols
        n = max(len(f) for f in rendered.values())
        tw, th = 2 * VIEW_W, VIEW_H + HEADER

        def grid_frames():
            for k in range(n):
                canvas = np.full((rows * th, cols * tw, 3), 255, np.uint8)
                for i, nm in enumerate(names):
                    fr = rendered[nm][min(k, len(rendered[nm]) - 1)]
                    r, c = divmod(i, cols)
                    canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = fr
                yield canvas

        write_video(a.out / "all_gestures_grid.mp4", grid_frames(), a.fps)
        print(f"  grid: {n} frames -> {a.out / 'all_gestures_grid.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
