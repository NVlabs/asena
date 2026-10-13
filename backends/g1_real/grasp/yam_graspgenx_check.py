#!/usr/bin/env python3
"""GraspGenX with the YAM description: load it through GraspGenX's own loader, propose grasps for
simple objects and for GraspGenX's sample data, and check every proposal's geometry.

The smoke test of yam_graspgenx.py's description on a machine that has GraspGenX. It runs in a
GraspGenX venv (torch + graspgenx importable), on CUDA where there is one and on the CPU elsewhere
(never MPS: it runs there and gives wrong numbers):

    ~/.capra/venvs/graspgenx/bin/python backends/g1_real/grasp/yam_graspgenx_check.py \\
        --assets_dir ~/.capra/weights/graspgenx/custom_grippers \\
        --out data/grasp/ggx_out

    1. writes the description where it is missing or stale (yam_graspgenx.ensure), loads it BY NAME
       (GraspGenXSampler -> resolve_gripper_info -> get_gripper_info) and compares what the loader
       holds with config.json and with the URDF read by yourdfpy;
    2. proposes grasps (GraspMoE with the demos' settings, or --planner diffusion) for a 12 x 4 x
       2 cm box lying on z = 0, a 7 cm x 10 cm cylinder standing on it, GraspGenX's sample objects,
       and any cloud .npz given with --cloud (a `points` array, e.g. locate.py's bar_cloud.npz;
       where it also holds `scene`, the proposals are tested against it with scene_hits);
    3. checks the best `--top` proposals with yam_graspgenx.check_grasps: the object between the
       two pads, no point of it inside a finger (`straddle`), nor inside a carrier, the base or
       the motor (`clear`). The box and the cylinder are tested as SOLIDS (a grid of points through
       their volume); a recorded cloud only has its seen surface, so there `empty` can also mean
       that the pads close on a part of the object the camera did not see;
    4. with --out: summary.json, and with matplotlib present the pictures (the gripper drawn from
       the description, and each object's best proposals drawn in the gripper's own frame).

What it does not test: the arm, and (but for --cloud files with a scene) the desk and the
neighbours. A proposal that passes here can still come from below the desk or be out of reach.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yam_graspgenx as yg  # noqa: E402

BOX_SIZE = (0.12, 0.04, 0.02)  # lying flat on z = 0
CYLINDER = (0.07, 0.10)  # diameter, height: standing on z = 0


# ──────────── the objects ────────────


def box_cloud(size=BOX_SIZE, n: int = 4000, seed: int = 0) -> np.ndarray:
    """n points spread evenly over the six faces of a box resting on z = 0, centred on the z
    axis."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy])
    face = rng.choice(6, size=n, p=areas / areas.sum())
    u = rng.uniform(-0.5, 0.5, size=(n, 3)) * np.array(size)
    for f in range(6):
        axis, sign = f // 2, 1.0 if f % 2 else -1.0
        u[face == f, axis] = sign * size[axis] / 2.0
    u[:, 2] += sz / 2.0
    return u.astype(np.float32)


def box_solid(size=BOX_SIZE, step: float = 0.0025) -> np.ndarray:
    """A grid of points through the box's volume (for the inside tests)."""
    axes = [np.arange(-s / 2.0 + step / 2.0, s / 2.0, step) for s in size]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    g[:, 2] += size[2] / 2.0
    return g.astype(np.float32)


def cylinder_cloud(diameter=CYLINDER[0], height=CYLINDER[1], n: int = 4000, seed: int = 0):
    """n points spread evenly over the wall and the two ends of a cylinder standing on z = 0."""
    rng = np.random.default_rng(seed)
    r = diameter / 2.0
    areas = np.array([2.0 * np.pi * r * height, np.pi * r * r, np.pi * r * r])
    part = rng.choice(3, size=n, p=areas / areas.sum())
    ang = rng.uniform(0.0, 2.0 * np.pi, n)
    rad = np.where(part == 0, r, r * np.sqrt(rng.uniform(0.0, 1.0, n)))
    z = np.where(part == 0, rng.uniform(0.0, height, n), np.where(part == 1, height, 0.0))
    return np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z]).astype(np.float32)


def cylinder_solid(diameter=CYLINDER[0], height=CYLINDER[1], step: float = 0.0025) -> np.ndarray:
    r = diameter / 2.0
    a = np.arange(-r + step / 2.0, r, step)
    z = np.arange(step / 2.0, height, step)
    g = np.stack(np.meshgrid(a, a, z, indexing="ij"), axis=-1).reshape(-1, 3)
    return g[np.hypot(g[:, 0], g[:, 1]) < r].astype(np.float32)


# ──────────── GraspGenX ────────────


def install_device() -> str:
    """CUDA where torch has it; else route GraspGenX's hard-coded .cuda() calls to the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"

    def to_cpu(self, *args, **kwargs):  # noqa: ARG001
        return self.to("cpu")

    torch.Tensor.cuda = to_cpu
    torch.nn.Module.cuda = to_cpu
    return "cpu"


def load_sampler(assets_dir: str | Path | None, name: str = yg.NAME, d0: float | None = None):
    """(sampler, cfg). By NAME through GraspGenX's own loader; with `d0` given, from the 12 numbers
    alone (no files), for comparing base-frame offsets."""
    from graspgenx import get_checkpoints_version_dir
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.serving.types import SweepVolumeParams
    from graspgenx.utils.checkpoint_io import load_model_cfg

    root = str(get_checkpoints_version_dir())
    cfg = load_model_cfg(os.path.join(root, "gen"), os.path.join(root, "dis"))
    if d0 is None:
        return GraspGenXSampler(cfg, name, assets_dir=str(Path(assets_dir).expanduser())), cfg
    params = SweepVolumeParams.from_dict(yg.sweep_volume_params(d0))
    return GraspGenXSampler.from_sweep_volume(cfg, params), cfg


def loader_checks(sampler, gripper_dir: Path) -> list[tuple[str, bool, str]]:
    """What GraspGenX's loader holds for the gripper against config.json and the URDF: [(what,
    passed, detail)]."""
    g = sampler.gripper
    conf = json.loads((gripper_dir / "config.json").read_text())
    sv = conf["sweep_volume"]
    out = []

    def add(what, ok, detail=""):
        out.append((what, bool(ok), str(detail)))

    add("loaded by name", g.gripper_name == gripper_dir.name, g.gripper_name)
    add("type parallel_2f -> 0", g.gripper_type == 0, g.gripper_type)
    add(
        "sweep volume, open",
        np.allclose(g.sweep_volume, sv["extents"] + sv["offset"], atol=1e-9),
        np.round(g.sweep_volume, 5).tolist(),
    )
    add(
        "sweep volume, half open",
        np.allclose(g.sweep_volume_mid, sv["extents2"] + sv["offset2"], atol=1e-9),
        np.round(g.sweep_volume_mid, 5).tolist(),
    )
    add("fingertip depth", abs(g.depth - conf["fingertip"][2]) < 1e-9, f"{g.depth:.4f}")
    width = conf["bbox"][1][0] - conf["bbox"][0][0]
    add("width = bbox x span", abs(g.width - width) < 1e-9, f"{g.width:.4f}")
    add("symmetric", g.symmetric is True, g.symmetric)
    m = g.collision_mesh
    add(
        "collision mesh = the open gripper",
        len(m.faces) > 100 and np.allclose(m.bounds, conf["bbox"], atol=1e-5),
        f"{len(m.vertices)} vertices, {len(m.faces)} faces, "
        f"bounds {np.round(m.bounds, 4).tolist()}",
    )
    # nothing of the gripper may sit inside the box between its own pads
    lo = np.array(sv["offset"]) - np.array(sv["extents"]) / 2.0
    hi = np.array(sv["offset"]) + np.array(sv["extents"]) / 2.0
    v = np.asarray(m.vertices)
    inside = np.all((v > lo + 1e-6) & (v < hi - 1e-6), axis=1)
    add("no mesh vertex inside the open sweep volume", not inside.any(), f"{inside.sum()} inside")
    try:
        import yourdfpy
    except ImportError:
        add("URDF through yourdfpy", True, "yourdfpy not installed: skipped")
        return out
    robot = yourdfpy.URDF.load(
        str(gripper_dir / "gripper.urdf"),
        build_scene_graph=True,
        load_meshes=True,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
    )
    model = yg.urdf_model((gripper_dir / "gripper.urdf").read_text())
    worst = 0.0
    for js in (conf["open"], conf["close"]):
        robot.update_cfg(js)
        for geom, p in zip(robot.scene.geometry, yg.urdf_primitives(model, js)):
            T = robot.scene.graph.get(geom)[0]
            vv = np.asarray(robot.scene.geometry[geom].vertices) @ T[:3, :3].T + T[:3, 3]
            worst = max(worst, np.abs(vv.min(0) - p["lo"]).max(), np.abs(vv.max(0) - p["hi"]).max())
    add("URDF through yourdfpy = this module's FK (open, closed)", worst < 1e-6, f"{worst:.1e} m")
    Tw = robot.get_transform("wrist_yaw_link", robot.base_link)
    add(
        "URDF root -> wrist_yaw_link = T_grasp_wrist",
        np.allclose(Tw, yg.grasp_wrist_transform(conf["d0_wrist_to_G_m"]), atol=1e-9),
        f"root link {robot.base_link!r}",
    )
    return out


def propose(sampler, points, planner: str = "graspmoe", num_grasps: int = 200, seed: int = 0):
    """All of GraspGenX's proposals for one object, best first: (grasps (K, 4, 4), scores (K,),
    tags (K,) 'diff' | 'obb', seconds). The demos' GraspMoE settings."""
    import torch
    from graspgenx.samplers import run_planner_on_object

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    grasps, scores, tags, _obb = run_planner_on_object(
        np.asarray(points, dtype=np.float32),
        sampler,
        planner=planner,
        grasp_threshold=-1.0,
        num_grasps=num_grasps,
        topk_num_grasps=-1 if planner == "graspmoe" else num_grasps,
        moe_z_offsets_cm=(-2.0, 0.0),
        moe_obb_density="dense-topandside",
    )
    dt = time.time() - t0
    order = np.argsort(-scores)
    return grasps[order], scores[order], np.asarray(tags)[order], dt


def model_cloud(points: np.ndarray) -> np.ndarray:
    """The cloud as the model sees it: GraspGenX drops outlying points before inference (mean L1
    distance to the 20 nearest neighbours >= 14 mm) and keeps the raw cloud if under 10 survive."""
    import torch
    from graspgenx.utils.point_cloud import point_cloud_outlier_removal

    kept, _ = point_cloud_outlier_removal(torch.from_numpy(np.asarray(points, dtype=np.float32)))
    return points if len(kept) < 10 else kept.cpu().numpy()


def evaluate(grasps, scores, tags, points, solid=None, d0: float = yg.D0, threshold=0.7, top=100):
    """check_grasps over the best `top` proposals scoring >= threshold. Returns (the table's row,
    the check's arrays for those proposals or None)."""
    sel = np.flatnonzero(scores >= threshold)
    row = {
        "proposals": int(len(scores)),
        "n_ge_threshold": int(len(sel)),
        "best": float(scores[0]) if len(scores) else None,
        "checked": int(min(len(sel), top)),
    }
    sel = sel[:top]
    if not len(sel):
        return row, None
    chk = yg.check_grasps(grasps[sel], points, solid=solid, d0=d0)
    appr = grasps[sel][:, 2, 2]  # z of the approach axis: -1 = straight down
    ok = chk["clear"]
    row.update(
        straddles=float(chk["straddles"].mean()),
        clear=float(ok.mean()),
        clear_top20=float(ok[:20].mean()),
        empty=float((chk["between"] < chk["min_between"]).mean()),
        cut_by_finger=float((chk["in_fingers"] > 0).mean()),
        cut_by_body=float((chk["in_body"] > 0).mean()),
        by_the_tips=float((chk["contact_from_tip"][ok] < 0.010).mean()) if ok.any() else None,
        width_mm_median=float(np.median(chk["width"][ok]) * 1e3) if ok.any() else None,
        from_above=float((appr < -0.7).mean()),
        horizontal=float((np.abs(appr) <= 0.7).mean()),
        from_below=float((appr > 0.7).mean()),
        obb=float((tags[sel] == "obb").mean()),
    )
    return row, chk


def against_scene(grasps, scores, points, scene, threshold=0.7) -> dict:
    """Every proposal >= threshold against the scene that came with a cloud (scene_hits, 5 mm)."""
    keep = np.flatnonzero(scores >= threshold)
    clear = yg.check_grasps(grasps[keep], points)["clear"]
    hit = yg.scene_hits(grasps[keep], scene)
    both = clear & hit["free"]
    return {
        "scene_points": int(len(scene)),
        "proposals": int(len(keep)),
        "no_hit": int((hit["hits"] == 0).sum()),
        "free": int(hit["free"].sum()),
        "clear_and_free": int(both.sum()),
        "of_them_from_above": int((both & (grasps[keep][:, 2, 2] < -0.7)).sum()),
        "best_clear_and_free": float(scores[keep][both].max()) if both.any() else None,
    }


# ──────────── pictures ────────────

SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3, validated as a set
GOOD, CRITICAL = "#0ca30c", "#d03b3b"  # status: always with a word beside it


def _axes(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def _rect(ax, lo, hi, i, j, **kw):
    from matplotlib.patches import Rectangle

    size = ((hi[i] - lo[i]) * 1e3, (hi[j] - lo[j]) * 1e3)
    ax.add_patch(Rectangle((lo[i] * 1e3, lo[j] * 1e3), *size, **kw))


def _draw_gripper(ax, i, j, d0, label=None):
    """The open gripper's primitives in G, projected on axes (i, j) of G, millimetres."""
    for p in yg.grasp_primitives(1.0, d0):
        finger = p["link"].startswith("finger_")
        color = BLUE if finger else MUTED
        _rect(
            ax,
            p["lo"],
            p["hi"],
            i,
            j,
            facecolor=color,
            alpha=0.16 if finger else 0.10,
            edgecolor=color,
            linewidth=1.2,
            label=label if p["name"] == "finger_plus_y" else None,
        )


def picture_gripper(path: Path, gripper_dir: Path) -> None:
    """The description as GraspGenX reads it: the primitives in G, open and closed, the two
    sweep-volume boxes, the fingertip point, our grip point and the wrist origin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conf = json.loads((gripper_dir / "config.json").read_text())
    d0 = conf["d0_wrist_to_G_m"]
    sv = conf["sweep_volume"]
    boxes = (
        (sv["extents"], sv["offset"], ORANGE, 4.0, "sweep volume, open (config.json)"),
        (sv["extents2"], sv["offset2"], AQUA, 1.8, "sweep volume, half open"),
    )
    marks = (
        ("G origin (the pose GraspGenX returns)", 0.0, "o"),
        ("wrist_yaw_link origin", -d0, "s"),
        (f"grip point (solver, {yg.GRIP_M} m from the wrist)", conf["grip_point_G"][2], "D"),
        ("fingertip point (config.json)", conf["fingertip"][2], "^"),
    )
    views = (
        (0, "G x: closing direction = wrist y  (mm)", "the jaws, across the line they close along"),
        (1, "G y = wrist z  (mm)", "edge-on to the pads"),
    )
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 6.4), facecolor=SURFACE)
    for ax, (i, xlabel, title) in zip(axs, views):
        _axes(ax, xlabel, "G z: approach = wrist x  (mm)", title)
        _draw_gripper(ax, i, 2, d0, "fingers, open (the URDF's boxes)")
        for p in yg.grasp_primitives(0.0, d0):
            if p["link"].startswith("finger_") and i == 0:
                _rect(
                    ax,
                    p["lo"],
                    p["hi"],
                    i,
                    2,
                    facecolor="none",
                    edgecolor=BLUE,
                    linewidth=1.0,
                    linestyle=(0, (4, 3)),
                    label="fingers, closed" if p["name"] == "finger_plus_y" else None,
                )
        for ext, off, color, lw, label in boxes:
            lo, hi = np.array(off) - np.array(ext) / 2.0, np.array(off) + np.array(ext) / 2.0
            _rect(ax, lo, hi, i, 2, facecolor="none", edgecolor=color, linewidth=lw, label=label)
        for label, z, marker in marks:
            ax.plot(
                [0.0],
                [z * 1e3],
                marker=marker,
                color=INK,
                markersize=7,
                linestyle="none",
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=label,
            )
        ax.set_xlim(-95, 95)
        ax.set_ylim(-45, 205)
    axs[0].annotate("base, motor, carriers", xy=(-52, 70), color=INK2, fontsize=8)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2
    )
    e = [v * 1e3 for v in sv["extents"]]
    fig.suptitle(
        f"{gripper_dir.name}: the YAM gripper as GraspGenX reads it, in its base frame G "
        f"(pads {e[0]:.0f} mm apart, {e[1]:.0f} mm wide, {e[2]:.0f} mm long)",
        color=INK,
        fontsize=11,
        x=0.02,
        ha="left",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.20, wspace=0.18)
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def picture_grasps(path: Path, title: str, points, grasps, scores, chk, d0: float, n: int = 6):
    """The best n proposals, each drawn in the gripper's OWN frame: the gripper stays put and the
    object's points move, so 'between the pads, inside no finger' is read off directly."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(grasps))
    fig, axs = plt.subplots(2, n, figsize=(2.9 * n + 0.6, 7.6), facecolor=SURFACE, squeeze=False)
    rng = np.random.default_rng(0)
    pts = points if len(points) <= 2500 else points[rng.choice(len(points), 2500, replace=False)]
    rows = ((0, "closing axis (mm)"), (1, "across the pad (mm)"))
    for c in range(n):
        T = np.asarray(grasps[c], dtype=float)
        q = (pts - T[:3, 3]) @ T[:3, :3]
        ok = bool(chk["clear"][c])
        cut = chk["in_fingers"][c] or chk["in_body"][c]
        word = "passes" if ok else ("cuts the object" if cut else "nothing between the pads")
        for r, (i, xlabel) in enumerate(rows):
            ax = axs[r][c]
            head = f"#{c + 1}  score {scores[c]:.2f}" if r == 0 else ""
            _axes(ax, xlabel, "approach (mm)" if c == 0 else "", head)
            _draw_gripper(ax, i, 2, d0)
            ax.scatter(q[:, i] * 1e3, q[:, 2] * 1e3, s=2.0, color=INK2, alpha=0.55, linewidths=0)
            ax.set_xlim(-110, 110)
            ax.set_ylim(-20, 290)
            if r == 0:
                frame = {
                    "facecolor": SURFACE,
                    "edgecolor": GOOD if ok else CRITICAL,
                    "linewidth": 1.6,
                    "pad": 3,
                }
                ax.text(
                    0.03,
                    0.965,
                    ("✓ " if ok else "✗ ") + word,
                    fontsize=8.5,
                    transform=ax.transAxes,
                    color=INK,
                    va="top",
                    bbox=frame,
                )
    fig.suptitle(title, color=INK, fontsize=11, x=0.02, ha="left")
    fig.text(
        0.02,
        0.012,
        "grey dots: the object's points in the gripper's frame G. Blue: the two finger boxes, "
        "open. Grey boxes: carriers, base, motor.",
        color=INK2,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.10, wspace=0.28, hspace=0.22)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ──────────── the run ────────────


def sample_objects(max_points: int, seed: int = 0) -> list[dict]:
    """GraspGenX's bundled objects: assets/sample_data/object_pc (5) and real_world (2 scenes)."""
    import graspgenx
    from graspgenx.utils.scene_loaders import collect_object_items

    root = Path(graspgenx.__file__).resolve().parents[1] / "assets" / "sample_data"
    rng = np.random.default_rng(seed)
    out = []
    for sub in ("object_pc", "real_world"):
        if not (root / sub).is_dir():
            print(f"[check] no sample data at {root / sub}")
            continue
        for it in collect_object_items(str(root / sub)):
            pc = np.asarray(it["pc"], dtype=np.float32)
            pc = pc[np.isfinite(pc).all(axis=1)]
            if len(pc) > max_points:
                pc = pc[rng.choice(len(pc), max_points, replace=False)]
            out.append(
                {"name": f"{sub}/{it['name']}", "points": pc, "solid": None, "kind": "sample"}
            )
    return out


def _pct(key):
    return lambda r: "-" if r.get(key) is None else f"{100.0 * r[key]:.0f}%"


#: the table: (header, width, text of a row)
COLUMNS = (
    ("object", -34, lambda r: r["name"]),
    ("pts", 5, lambda r: str(r["points"])),
    ("s", 5, lambda r: f"{r['seconds']:.1f}"),
    ("prop", 5, lambda r: str(r["proposals"])),
    (">=thr", 5, lambda r: str(r["n_ge_threshold"])),
    ("best", 5, lambda r: "-" if r["best"] is None else f"{r['best']:.2f}"),
    ("chk", 4, lambda r: str(r["checked"])),
    ("straddle", 8, _pct("straddles")),
    ("clear", 6, _pct("clear")),
    ("top20", 6, _pct("clear_top20")),
    ("empty", 6, _pct("empty")),
    ("finger", 6, _pct("cut_by_finger")),
    ("body", 5, _pct("cut_by_body")),
    ("tips", 5, _pct("by_the_tips")),
    ("above", 6, _pct("from_above")),
    ("horiz", 6, _pct("horizontal")),
    ("below", 6, _pct("from_below")),
)
LEGEND = """
prop: GraspGenX's proposals; >=thr: scoring at least the threshold; chk: the best of those, checked.
Of the checked: straddle: the object between the pads and in no finger; clear: and in no carrier,
base or motor; top20: clear among the best 20; empty: nothing between the pads; finger / body: the
object inside one; tips: of the clear ones, held by the last 10 mm of the fingers; above / horiz /
below: the approach against +z of the cloud's frame.
"""


def _cells(values) -> str:
    return " ".join(v.ljust(-w) if w < 0 else v.rjust(w) for v, (_, w, _) in zip(values, COLUMNS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--assets_dir",
        default="~/.capra/weights/graspgenx/custom_grippers",
        help="GraspGenX assets root: x_grippers/<name>/ is written under it if missing or stale",
    )
    ap.add_argument("--name", default=yg.NAME)
    ap.add_argument("--out", default=None, help="directory for summary.json and the pictures")
    ap.add_argument("--objects", default="box,cylinder,samples", help="any of box,cylinder,samples")
    ap.add_argument("--cloud", action="append", default=[], help="a cloud .npz with `points`")
    ap.add_argument("--planner", default="graspmoe", choices=["graspmoe", "diffusion"])
    ap.add_argument("--num_grasps", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--top", type=int, default=100, help="how many of the best proposals to check")
    ap.add_argument("--max_points", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="keep GraspGenX's own log lines")
    a = ap.parse_args(argv)

    device = install_device()
    if not a.verbose:
        logging.disable(logging.INFO)
    import torch

    gdir, wrote = yg.ensure(a.assets_dir, a.name)
    print(f"[check] description {gdir}: " + (f"wrote {', '.join(wrote)}" if wrote else "current"))
    t0 = time.time()
    sampler, _cfg = load_sampler(a.assets_dir, a.name)
    took = time.time() - t0
    print(
        f"[check] device={device} torch={torch.__version__} model + gripper loaded in {took:.1f} s"
    )
    checks = loader_checks(sampler, gdir)
    for what, ok, detail in checks:
        print(f"[check] {'PASS' if ok else 'FAIL'}  {what}  {detail}")

    wanted = [w.strip() for w in a.objects.split(",") if w.strip()]
    objects = []
    if "box" in wanted:
        cloud = box_cloud(n=a.max_points, seed=a.seed)
        objects.append({"name": "box 12x4x2 cm", "points": cloud, "solid": box_solid()})
    if "cylinder" in wanted:
        cloud = cylinder_cloud(n=a.max_points, seed=a.seed)
        objects.append({"name": "cylinder 7x10 cm", "points": cloud, "solid": cylinder_solid()})
    for obj in objects:
        obj["kind"] = "synthetic"
    if "samples" in wanted:
        objects += sample_objects(a.max_points, a.seed)
    for f in a.cloud:
        z = np.load(os.path.expanduser(f), allow_pickle=True)
        pts = np.asarray(z["points"], dtype=np.float32).reshape(-1, 3)
        scene = (
            np.asarray(z["scene"], dtype=np.float32).reshape(-1, 3) if "scene" in z.files else None
        )
        pts = pts[np.isfinite(pts).all(axis=1)]
        objects.append(
            {
                "name": f"cloud/{Path(f).stem}",
                "points": pts,
                "solid": None,
                "kind": "cloud",
                "scene": scene,
            }
        )

    out = Path(a.out).expanduser() if a.out else None
    pictures = out is not None and not a.no_pictures
    pictured = ("object_pc/1740788032_190651", "real_world/00/obj_1")  # two of the samples
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if pictures:
        try:
            picture_gripper(out / f"{a.name}_gripper.png", gdir)
            print(f"[check] picture {out / (a.name + '_gripper.png')}")
        except ImportError:
            pictures = False
            print("[check] matplotlib is not installed: no pictures")

    print(LEGEND)
    print(_cells([h for h, _, _ in COLUMNS]))
    rows = []
    for obj in objects:
        seen = model_cloud(obj["points"]) if obj["solid"] is None else obj["points"]
        grasps, scores, tags, dt = propose(sampler, obj["points"], a.planner, a.num_grasps, a.seed)
        row, chk = evaluate(
            grasps, scores, tags, seen, obj["solid"], threshold=a.threshold, top=a.top
        )
        row.update(
            name=obj["name"], kind=obj["kind"], points=len(obj["points"]), seconds=round(dt, 2)
        )
        rows.append(row)
        print(_cells([text(row) for _, _, text in COLUMNS]))
        if obj.get("scene") is not None and chk is not None:
            sc = row["scene"] = against_scene(grasps, scores, seen, obj["scene"], a.threshold)
            print(
                f"{'':34s} against its scene ({sc['scene_points']} points, 5 mm): of "
                f"{sc['proposals']} proposals >= {a.threshold:g}, {sc['no_hit']} put no scene "
                f"point in a box,\n{'':34s} {sc['free']} of those have nothing between the pads "
                f"either; "
                f"clear and free: {sc['clear_and_free']} ({sc['of_them_from_above']} from above)"
            )
        if pictures and chk is not None and (obj["kind"] != "sample" or obj["name"] in pictured):
            safe = "".join(ch if ch.isalnum() else "_" for ch in obj["name"]).strip("_")
            keep = np.flatnonzero(scores >= a.threshold)[: a.top]
            title = (
                f"{obj['name']}: GraspGenX's {min(6, len(keep))} best proposals for {a.name}, in "
                f"the gripper's frame ({100.0 * row['clear']:.0f}% of the best {row['checked']} "
                f"pass)"
            )
            picture_grasps(
                out / f"{a.name}_{safe}.png", title, seen, grasps[keep], scores[keep], chk, yg.D0
            )
            print(f"[check] picture {out / (a.name + '_' + safe + '.png')}")

    def overall(kind):
        sel = [r for r in rows if r["kind"] == kind and r.get("clear") is not None]
        n = sum(r["checked"] for r in sel)
        if not n:
            return None
        return {
            "objects": len(sel),
            "checked": n,
            "straddles": sum(r["straddles"] * r["checked"] for r in sel) / n,
            "clear": sum(r["clear"] * r["checked"] for r in sel) / n,
        }

    summary = {
        "gripper": a.name,
        "assets_dir": str(Path(a.assets_dir).expanduser()),
        "device": device,
        "torch": torch.__version__,
        "planner": a.planner,
        "threshold": a.threshold,
        "top": a.top,
        "seed": a.seed,
        "loader_checks": [{"what": w, "passed": ok, "detail": d} for w, ok, d in checks],
        "overall": {k: overall(k) for k in ("synthetic", "sample", "cloud")},
        "objects": rows,
    }
    print()
    for kind, o in summary["overall"].items():
        if o:
            print(
                f"[check] {kind}: {o['objects']} object(s), {o['checked']} proposals checked: "
                f"{100.0 * o['straddles']:.1f}% straddle the object, "
                f"{100.0 * o['clear']:.1f}% clear of the whole gripper"
            )
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"[check] {out / 'summary.json'}")
    ok = all(c[1] for c in checks)
    print(f"[check] loader checks: {'ALL PASS' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
