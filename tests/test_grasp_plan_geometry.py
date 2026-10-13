"""backends/g1_real/grasp/grasp_plan.py and its helpers: from a look and a prompt to a stage chain.

The pure parts run in the repo's venv (numpy, OpenCV): the desk as a solid, the desk's edge found
in a painted look, the geometric candidates (a hand-made edge pinch reproduced from its own
measurements on a recorded look), the screen of GraspGenX-style proposals with the REAL fingers, the stage
offsets, the two corrections, the file protocol with a stand-in worker, the neighbours, a look
whose body sample is not its frame's, a mask that is the desk and not a thing.

The arm parts need mujoco and the platform's model, and skip without them:

    uv run --no-sync --with mujoco pytest tests/test_grasp_plan_geometry.py -q

No SAM, no GraspGenX, no robot. CAPRA_GRASP_E2E=1 adds one run of grasp_plan.py on a recorded
look with a ready mask (it needs data/grasp/recorded, which is not in the repository).
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "backends/g1_real/grasp"
sys.path.insert(0, str(GRASP))
import grasp_candidates as gc  # noqa: E402
import grasp_plan as gp  # noqa: E402
import yam_graspgenx as yg  # noqa: E402

# ---- a hand-made grasp's own measurements of a recorded look (<look>_obs.json) and the
# chain its planner made from them, fingers turned 20 degrees
N_T = [-0.121862848, 0.048264108, 0.991372797]
C_T = [0.416731738, -0.113176211, 0.004816918]
NEAR_END = [0.277003125, -0.060345546, 0.005243042]
BAR_AXIS = [-0.953314217, 0.272353458, -0.130443848]
BAR_CENTRE = [0.318911916, -0.072318518, 0.010977504]
EDGE_FIT = [0.03306025, 0.331344938]
BAR_L, BAR_W, BAR_T = 0.12550596, 0.03957689, 0.02
Q17 = [
    *(0.010687, 0.046168, 0.135159, -0.016358, 0.006903, 0.264132, -0.280706, -0.566926, 0.552161),
    *(1.01202, 0.999065, -0.156334, 0.125595, -0.183023, -0.134571, 0.146615, -0.30392),
]
REF = {
    "G": [0.271082, -0.084331, -0.004404],
    "R_des": [
        [0.945145, 0.121863, -0.303068],
        [0.310626, -0.048264, 0.949306],
        [0.101058, -0.991373, -0.08347],
    ],
    "E0": [0.328443, -0.07531, -0.007879],
    "overhang_m": 0.049888,
    "desired": {
        "PRE-GRASP": [0.202777, -0.15604, -0.009309],
        "GRASP": [0.275665, -0.068489, -0.004612],
        "LIFT": [0.264895, -0.135891, 0.047781],
    },
    # the LIFT is NOT stand_plan4.py's [0.262895, -0.135891, 0.064281]: that took the GRASP's hand
    # offset for the lift. It is `desired` less the offset the hand showed AT the lift
    # (LIFT_SETTLED, below)
    "commanded": {
        "PRE-GRASP": [0.182277, -0.14704, -0.003309],
        "GRASP": [0.273665, -0.068489, 0.011888],
        "LIFT": [0.256295, -0.169591, 0.046481],
    },
    "q_grasp": [
        *(0.0107, 0.0462, 0.1352, -0.0164, 0.2149, 0.2641, -0.4259, -0.5669, 0.764),
        *(1.012, -0.0281, -0.1563, -1.3097, -0.183, 0.4051, 0.1466, -0.5219),
    ],
    "q_pre": [
        *(0.0107, 0.0462, 0.1352, -0.0164, 0.5521, 0.2641, -0.7277, -0.5669, 0.6935),
        *(1.012, -0.0239, -0.1563, -1.1468, -0.183, 0.2819, 0.1466, -0.9774),
    ],
    "scene": {"center": [0.821, -0.0801, 0.7604], "size": [1.0, 1.6, 0.04], "yaw_deg": -1.24},
}
CORR = json.loads((GRASP / "grasp_corrections.json").read_text())
DATA = REPO / "data/grasp/recorded"  # git-excluded: recorded looks and chains
#: the device's own "settled (torso frame, grip)" line at the LIFT of chains 4, 5 and 6: measured
#: minus commanded, mm (chain_result_<unix time>.txt)
LIFT_SETTLED = {
    "1791008048": (1.1, 34.8, -1.1),
    "1791008748": (13.7, 41.5, 11.2),
    "1791009249": (11.0, 24.7, -6.3),
}


def bar_obj() -> dict:
    """The bar as mask_to_points would describe it, from the hand-made grasp's numbers."""
    n, ax = np.array(N_T), np.array(BAR_AXIS)
    sh = np.cross(n, ax)
    sh /= np.linalg.norm(sh)
    top = np.array(NEAR_END) - ax * (BAR_L / 2)
    return {
        "extents": np.array([BAR_L, BAR_W, BAR_T]),
        "height_m": BAR_T,
        "elongation": BAR_L / BAR_W,
        "axes": np.stack([ax, sh, n]),
        "near_end": np.array(NEAR_END),
        "far_end": np.array(NEAR_END) - ax * BAR_L,
        "top_centre": top,
        "base_centre": top - n * BAR_T,
        "centroid": top - n * (BAR_T / 2),
    }


def bar_desk() -> gc.Desk:
    d = gc.Desk(N_T, C_T, EDGE_FIT, NEAR_END)
    return d.at(gc.overhang(bar_obj(), d)["E0"])


def box_cloud(obj: dict, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Points spread over the six faces of the object's box (torso_link)."""
    rng = np.random.default_rng(seed)
    half = np.asarray(obj["extents"]) / 2
    u = rng.uniform(-1, 1, size=(n, 3)) * half
    face = rng.integers(0, 6, size=n)
    for f in range(6):
        u[face == f, f // 2] = (1 if f % 2 else -1) * half[f // 2]
    return obj["centroid"] + u @ np.asarray(obj["axes"])


def cup_obj(centre=(0.36, -0.10), diameter=0.07, height=0.11) -> dict:
    """A round upright thing standing on the bar's desk."""
    desk = gc.Desk(N_T, C_T, EDGE_FIT, NEAR_END)
    n = desk.n
    base = np.array([centre[0], centre[1], desk.plane_z(*centre)])
    return {
        "extents": np.array([diameter, diameter, height]),
        "height_m": height,
        "elongation": 1.0,
        "axes": np.stack([-desk.a, -desk.e, n]),
        "near_end": base + n * height - desk.a * diameter / 2,
        "far_end": base + n * height + desk.a * diameter / 2,
        "top_centre": base + n * height,
        "base_centre": base,
        "centroid": base + n * (height / 2),
    }


def cylinder_cloud(obj: dict, n: int = 3000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r, h = obj["extents"][0] / 2, obj["height_m"]
    A = np.asarray(obj["axes"])
    ang, z = rng.uniform(0, 2 * math.pi, n), rng.uniform(0, h, n)
    return (
        obj["base_centre"]
        + np.outer(r * np.cos(ang), A[0])
        + np.outer(r * np.sin(ang), A[1])
        + np.outer(z, A[2])
    )


# ──────────── the desk ────────────


def test_the_desk_axes_are_the_first_sessions():
    d = bar_desk()
    assert abs(d.e @ d.n) < 1e-12 and abs(d.a @ d.n) < 1e-12 and abs(d.a @ d.e) < 1e-12
    assert d.a[0] > 0.98 and d.e[1] > 0.98  # a into the desk (forward), e to the robot's left
    # stand_plan4.py's a and e, to the 0.3 degrees its e was off the edge line
    assert np.allclose(d.a, [0.991801, -0.032789, 0.123512], atol=6e-3)
    assert np.allclose(d.e, [0.038468, 0.998296, -0.043873], atol=6e-3)
    assert np.allclose(d.E, REF["E0"], atol=1e-3)
    for y in (-0.2, 0.07, 0.3):  # every point of the edge line is on the edge and on the plane
        assert abs(d.depth(d.edge_point(y))) < 1e-12 and abs(d.height(d.edge_point(y))) < 1e-12
    assert np.allclose(d.edge_point(0.1)[:2], [EDGE_FIT[0] * 0.1 + EDGE_FIT[1], 0.1])


def test_the_desk_is_a_solid_under_its_top_and_past_its_edge():
    d = bar_desk()
    E, a, n = d.E, d.a, d.n
    pts = np.array(
        [
            E + a * 0.10 + n * 0.02,  # over the desk, 2 cm above it
            E - a * 0.03 - n * 0.05,  # in front of the face, below the top's level
            E - a * 0.03 + n * 0.04,  # off the corner: 3 cm out and 4 cm up
            E + a * 0.10 - n * 0.01,  # inside, 1 cm under the top
            E + a * 0.004 - n * 0.05,  # inside, 4 mm behind the face
        ]
    )
    dist = d.slab_distance(pts)
    assert np.allclose(dist, [0.02, 0.03, 0.05, -0.01, -0.004], atol=1e-9)


def test_overhang_is_the_first_sessions():
    oh = gc.overhang(bar_obj(), gc.Desk(N_T, C_T, EDGE_FIT, NEAR_END))
    assert abs(oh["over_m"] - REF["overhang_m"]) < 1e-3
    assert np.allclose(oh["E0"], REF["E0"], atol=1e-3)


# ──────────── the geometric candidates ────────────


def test_edge_pinch_at_20_degrees_is_the_first_sessions_grasp():
    cands, why = gc.edge_pinches(bar_obj(), bar_desk())
    assert why == "" and {c["yaw_deg"] for c in cands} >= {0.0, 10.0, 20.0, 30.0, 90.0}
    c = next(c for c in cands if c["yaw_deg"] == 20.0)
    R = np.array(REF["R_des"])
    assert np.allclose(c["grip"], REF["G"], atol=1e-3)
    assert np.allclose(c["fingers"], R[:, 0], atol=6e-3)  # 0.3 degrees: the edge's direction
    assert abs(abs(c["jaw"] @ R[:, 1]) - 1) < 1e-6  # an axis: either sign
    grip, fingers, jaw = yg.grasp_to_wrist(c["T"])  # and T is the same grasp, GraspGenX's way
    assert np.allclose(grip, c["grip"]) and np.allclose(fingers, c["fingers"])


def test_edge_pinches_keep_the_real_fingers_short_of_the_desks_face():
    desk = bar_desk()
    cands, _ = gc.edge_pinches(bar_obj(), desk)
    for c in cands:
        assert abs(abs(c["jaw"] @ desk.n) - 1) < 1e-9 and abs(c["fingers"] @ desk.n) < 1e-9
        clear, part = gc.desk_clearance(c["grip"], c["fingers"], c["jaw"], desk)
        yaw = c["yaw_deg"]
        if abs(yaw) <= 30:  # the rule: the tip's middle SHORT_M before the face
            want = gc.SHORT_M - 0.010 * math.sin(math.radians(abs(yaw)))  # its nearer corner
            assert abs(clear - want) < 6e-4 and part.startswith("finger"), (yaw, clear, part)
        elif yaw in (45.0, 60.0):  # past 30 degrees: the nearer corner SHORT_M before the face
            assert abs(clear - gc.SHORT_M) < 6e-4 and part.startswith("finger"), (yaw, clear, part)
        tip = c["grip"] + c["fingers"] * (gc.TIP_REAL_M - gc.GRIP_M)
        assert desk.depth(tip) < -0.004  # no finger end ever reaches the face
    square = next(c for c in cands if c["yaw_deg"] == 0.0)
    assert (
        abs(gc.desk_clearance(square["grip"], square["fingers"], square["jaw"], desk)[0] - 0.012)
        < 6e-4
    )


def test_no_edge_pinch_for_an_object_that_lies_on_the_desk():
    obj, desk = bar_obj(), bar_desk()
    for k in ("near_end", "far_end", "top_centre", "base_centre", "centroid"):
        obj[k] = obj[k] + desk.a * 0.10  # 10 cm further in: nothing hangs over the edge
    cands, why = gc.edge_pinches(obj, desk)
    assert cands == [] and "in from the desk's edge" in why
    got, notes = gc.geometric_candidates(obj, desk)
    assert got and any("edge pinch" in n for n in notes)
    assert {c["kind"] for c in got} == {"top_down", "tilted"}  # no edge pinch among them


def test_top_down_pinches_come_down_the_normal_across_the_width():
    obj, desk = bar_obj(), bar_desk()
    cands, why = gc.top_down_pinches(obj, desk)
    assert why == "" and len(cands) >= 2
    for c in cands:
        assert np.allclose(c["fingers"], -desk.n) and abs(abs(c["jaw"] @ obj["axes"][1]) - 1) < 1e-9
        tip = c["grip"] + c["fingers"] * (gc.TIP_REAL_M - gc.GRIP_M)
        if "over the desk" in c["label"]:
            assert abs(desk.height(tip) - gc.TIP_CLEAR_M) < 1e-9
        else:  # past the edge: the grip point at half the object's height
            assert abs(desk.height(c["grip"]) - BAR_T / 2) < 1e-9 and desk.depth(c["grip"]) < -0.02
    wide = dict(obj, extents=np.array([0.12, 0.09, 0.02]))
    assert gc.top_down_pinches(wide, desk)[0] == []


def test_side_pinches_of_a_round_upright_thing():
    obj = cup_obj()
    desk = gc.Desk(N_T, C_T, EDGE_FIT, obj["base_centre"])
    cands, notes = gc.geometric_candidates(
        obj, desk, diameter_m=0.07, view=np.array([0.3, -0.1, -0.4])
    )
    assert notes == [] and len(cands) == len(gc.SIDE_THETAS_DEG) * len(gc.SIDE_PINCH_HEIGHTS)
    for c in cands:
        assert c["kind"] == "side_pinch"
        assert abs(c["fingers"] @ desk.n) < 1e-9 and abs(c["jaw"] @ desk.n) < 1e-9
        assert abs(c["fingers"] @ c["jaw"]) < 1e-9
        assert any(  # on its axis, at one of the pinch heights (half way up, and higher)
            np.allclose(c["grip"], obj["base_centre"] + desk.n * 0.11 * h)
            for h in gc.SIDE_PINCH_HEIGHTS
        )
        assert c["expect_width_m"] == 0.07 and abs(c["jaw_spare_m"] - 0.0115) < 1e-9
    # the jaws closing ACROSS the line of sight rank first
    best = max(cands, key=lambda c: c["score"])
    view = np.array([0.3, -0.1, 0.0])
    assert abs(best["theta_deg"] - math.degrees(math.atan2(view @ desk.e, view @ desk.a))) <= 10.0
    assert gc.side_pinches(obj, desk, diameter_m=0.09)[0] == []  # 1.5 mm a side: not offered


def test_candidates_are_measured_against_the_object_the_desk_and_its_end():
    obj, desk = bar_obj(), bar_desk()
    cloud = box_cloud(obj)
    cands, _ = gc.edge_pinches(obj, desk)
    gc.measure(cands, cloud, desk, None, obj)
    c20 = next(c for c in cands if c["yaw_deg"] == 20.0)
    assert c20["clear"] and c20["free"] and c20["on_body"]
    assert 0.018 <= c20["width_m"] <= 0.0201  # the jaws close on its thickness
    assert 0.030 <= c20["hold_m"] <= 0.050 and c20["reach_m"] >= 0.035
    # the same pinch slid out to the object's very end holds only its last centimetres
    end = gc.candidate(
        c20["grip"] - c20["fingers"] * 0.03,
        c20["fingers"],
        c20["jaw"],
        kind="x",
        label="x",
        score=1,
        source="t",
    )
    gc.measure([end], cloud, desk, None, obj)
    assert end["straddles"] and end["reach_m"] < gc.END_MARGIN_M and not end["on_body"]
    gc.measure([end], cloud, desk, None, obj, end_margin_m=0.0)
    assert end["on_body"]


# ──────────── the screen of proposals ────────────


def test_screen_refuses_a_jaw_under_the_desk_and_pulls_fingers_back_from_its_face():
    obj, desk = bar_obj(), bar_desk()
    cloud = box_cloud(obj)
    n, a, e = desk.n, desk.a, desk.e
    c0 = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 0.0)
    f, j = c0["fingers"], c0["jaw"]
    mid = obj["top_centre"] - n * (BAR_T / 2)
    good = yg.wrist_to_grasp(c0["grip"] - f * 0.005, f, j)  # finger ends 17 mm short of the face
    deep = yg.wrist_to_grasp(c0["grip"] + f * 0.02, f, j)  # finger ends 8 mm INTO the face
    under = yg.wrist_to_grasp(mid, a, n)  # level, jaws vertical, in the middle of the desk
    below = yg.wrist_to_grasp(mid - n * 0.03, n, e)  # from below, through the desk
    grasps = np.stack([good, under, below])
    scores = np.array([0.9, 0.99, 0.8])
    cands, funnel = gc.screen(grasps, scores, ["diff", "obb", "diff"], cloud, desk, obj=obj)
    assert funnel["proposals"] == 3 and funnel["scored"] == 3 and funnel["kept"] == 1
    kept = cands[0]  # a jaw under the desk's top is refused whatever its score
    assert kept["index"] == 0 and kept["retreat_m"] == 0.0 and kept["source"] == "graspgenx"
    assert kept["label"].startswith("GraspGenX #0 (diff): level, fingers +0 deg")
    assert kept["desk_clear_m"] >= gc.DESK_CLEAR_M and kept["clear"] and kept["on_body"]
    # the same pinch 2 cm deeper has its finger ends in the desk's face: it is pulled back
    pulled, _ = gc.screen(deep[None], np.array([0.95]), ["diff"], cloud, desk, obj=obj)
    assert len(pulled) == 1 and 0.019 <= pulled[0]["retreat_m"] <= 0.022
    assert "pulled back" in pulled[0]["label"] and pulled[0]["desk_clear_m"] >= gc.DESK_CLEAR_M
    assert pulled[0]["score"] == 0.95  # GraspGenX's score for the pose it proposed
    # and with no room to pull back (the object must stay in the pads) it is refused
    none, fun = gc.screen(
        deep[None], np.array([0.95]), ["diff"], cloud, desk, obj=obj, max_retreat_m=0.004
    )
    assert none == [] and fun["straddle"] == 1 and fun["off_desk"] == 0
    low = gc.screen(grasps, np.array([0.5, 0.6, 0.2]), None, cloud, desk, obj=obj)
    assert low[0] == [] and low[1]["scored"] == 0
    # something standing just behind the gripper's motor: pulling back would run into it, and
    # the pose as proposed has its finger ends in the desk, so nothing is left of the proposal
    R, p = gc.wrist_frame(c0["grip"] + f * 0.02, f, j)
    post = p + R @ np.array([0.030, 0.0, 0.0])
    post = post + np.random.default_rng(0).uniform(-0.003, 0.003, (60, 3))
    assert gc.neighbours_free(deep[None], post)[0]
    assert not gc.neighbours_free(pulled[0]["T"][None], post)[0]
    blocked, fun = gc.screen(deep[None], np.array([0.95]), ["diff"], cloud, desk, post, obj=obj)
    assert blocked == [] and fun["free"] == 1 and fun["off_desk"] == 0


def test_the_desk_clearance_of_a_candidate_is_its_worse_roll():
    desk = bar_desk()
    cup = cup_obj(centre=(0.50, -0.10))  # well in on the desk: the whole gripper is over it
    c = gc.side_pinches(cup, desk, diameter_m=0.07, heights=(0.45,))[0][0]  # level, 5 cm up
    R, p = gc.wrist_frame(c["grip"], c["fingers"], c["jaw"])
    one = gc.wrist_clearance(R, p, desk)
    other = gc.wrist_clearance(R @ np.diag([1.0, -1.0, -1.0]), p, desk)
    # the base reaches 42.1 mm to one side of the fingers; rolled, the carriers' 33.7 mm are lowest
    assert {one[1], other[1]} == {"base", "carrier_plus_y"} or {one[1], other[1]} == {
        "base",
        "carrier_minus_y",
    }
    assert abs(abs(one[0] - other[0]) - 0.0084) < 1e-3
    assert gc.desk_clearance(c["grip"], c["fingers"], c["jaw"], desk) == min(one, other)


def test_diversify_drops_near_repeats_best_first():
    obj, desk = bar_obj(), bar_desk()
    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 20.0)
    twin = dict(c, grip=c["grip"] + 0.005, score=0.5)
    far = dict(c, grip=c["grip"] + np.array([0.0, 0.05, 0.0]), score=0.7)
    out = gc.diversify([twin, far, c])
    assert [x["score"] for x in out] == [0.9, 0.7]


def test_neighbours_are_things_that_stand_up_not_the_stereos_ripple():
    desk = bar_desk()
    rng = np.random.default_rng(0)
    xy = rng.uniform([0.35, -0.2], [0.6, 0.2], size=(4000, 2))
    plane = np.array([[x, y, desk.plane_z(x, y)] for x, y in xy])
    ripple = plane + desk.n * rng.uniform(-0.01, 0.024, size=(4000, 1))  # +-1 cm, some at 2 cm
    cup = cylinder_cloud(cup_obj(centre=(0.45, 0.12)), 1500)
    got = gc.neighbour_clusters(np.vstack([ripple, cup]), desk)
    assert len(got) == 1
    h = desk.height(got[0])
    assert h.max() > 0.10 and h.min() < 0.03  # the cup, with its foot
    assert np.abs(got[0][:, 1] - 0.12).max() < 0.06
    assert gc.neighbour_points(ripple, desk).shape == (0, 3)


# ──────────── the stages' geometry and the corrections ────────────


def test_approaches_never_cross_the_jaws_nor_go_deeper_along_the_fingers():
    obj, desk = bar_obj(), bar_desk()
    cands = gc.edge_pinches(obj, desk)[0] + gc.top_down_pinches(obj, desk)[0]
    cands += gc.side_pinches(cup_obj(), desk, diameter_m=0.07)[0]
    for c in cands:
        offs = gc.approach_offsets(c, desk)
        assert [round(float(-d @ c["fingers"]), 3) for _, d in offs["back"]] == [0.10, 0.08, 0.06]
        assert offs["sideways"], c["label"]
        for _words, d in offs["back"] + offs["sideways"]:
            assert abs(d @ c["jaw"]) < 1e-9, c["label"]  # the object passes between the open pads
            assert d @ c["fingers"] <= 1e-9, c["label"]
    c20 = next(c for c in cands if c.get("yaw_deg") == 20.0)
    words, d = gc.approach_offsets(c20, desk)["sideways"][0]  # the hand-made pre-grasp
    assert np.allclose(d, -desk.e * 0.10 - desk.a * 0.07) and "to the right" in words
    c90 = next(c for c in cands if c.get("yaw_deg") == 90.0)  # fingers along the edge, to the left
    assert all(d @ desk.e <= 1e-9 for _, d in gc.approach_offsets(c90, desk)["sideways"])
    lifts = gc.lift_offsets(c20, desk)
    assert np.allclose(lifts[0][1], desk.n * 0.05 - desk.e * 0.08)  # 5 cm up, 8 cm right
    top = next(c for c in cands if c["kind"] == "top_down")
    assert np.allclose(gc.lift_offsets(top, desk)[0][1], desk.n * 0.06)
    up = gc.approach_offsets(top, desk)["back"][0][1]
    assert np.allclose(up, desk.n * 0.10)  # backing off a top-down pinch is going up


def test_the_corrections_reproduce_the_first_sessions_numbers():
    desk = bar_desk()
    G = np.array(REF["G"])
    scene = {
        "PRE-GRASP": G - desk.e * 0.10 - desk.a * 0.07,
        "GRASP": G,
        "LIFT": G + desk.n * 0.05 - desk.e * 0.08,
    }
    desired, commanded = gc.apply_corrections(scene, desk, CORR)
    for k in scene:  # to the half millimetre the two edge directions differ by
        assert np.allclose(desired[k], REF["desired"][k], atol=5e-4), k
        assert np.allclose(commanded[k], REF["commanded"][k], atol=5e-4), k
    # the shift: 16-26 mm to the robot's left; the hand offset: position only, per stage
    assert abs((desired["GRASP"] - G) @ desk.e - 0.016) < 1e-9
    assert np.allclose(desired["GRASP"] - commanded["GRASP"], [0.002, 0.0, -0.0165])
    # the lift is asked 34 mm further to the right than it should end, and no higher: the hand
    # stops that far short of the move, and does not sag there as it does at the grasp
    assert np.allclose(desired["LIFT"] - commanded["LIFT"], [0.0086, 0.0337, 0.0013])
    off = gc.apply_corrections(scene, desk, None)
    assert all(np.allclose(off[0][k], scene[k]) and np.allclose(off[1][k], scene[k]) for k in scene)
    only_hand = gp.load_corrections(GRASP / "grasp_corrections.json", shift=False)
    d2, c2 = gc.apply_corrections(scene, desk, only_hand)
    assert np.allclose(d2["GRASP"], G) and np.allclose(c2["GRASP"], G - [0.002, 0.0, -0.0165])
    no_hand = gp.load_corrections(GRASP / "grasp_corrections.json", hand=False)
    d3, c3 = gc.apply_corrections(scene, desk, no_hand)
    assert np.allclose(d3["GRASP"], c3["GRASP"]) and no_hand["adopted_pose"]["enabled"]
    other, cmd = gc.apply_corrections({"WAYPOINT": G}, desk, CORR)  # a stage nobody measured
    assert np.allclose(other["WAYPOINT"], G) and np.allclose(
        cmd["WAYPOINT"], G - CORR["hand_offsets"]["default"]
    )


def test_the_corrections_file_is_the_first_sessions_measurements():
    by_stage = CORR["hand_offsets"]["by_stage"]
    assert by_stage == {
        "PRE-GRASP": [0.0205, -0.009, -0.006],
        "GRASP": [0.002, 0.0, -0.0165],
        "LIFT": [0.0086, 0.0337, 0.0013],
    }
    # each stage's offset is what the hand did AT that stage. The LIFT's is the mean of the three
    # lifts the robot played, to a tenth of a millimetre — not the GRASP's copied
    mean = np.mean(list(LIFT_SETTLED.values()), axis=0) / 1000.0
    assert np.allclose(by_stage["LIFT"], mean, atol=5e-5) and by_stage["LIFT"] != by_stage["GRASP"]
    assert "chains 4-6 AT THE LIFT" in CORR["hand_offsets"]["_doc"]
    assert CORR["torso_shift"]["by_stage"] == {
        "PRE-GRASP": [0.004, 0.026],
        "GRASP": [0.004, 0.016],
        "LIFT": [0.002, 0.026],
    }
    assert len(CORR["adopted_pose"]["q17"]) == 17
    for part in ("hand_offsets", "torso_shift", "adopted_pose"):
        assert CORR[part]["enabled"] is True and CORR[part]["_doc"]


def test_the_lift_offset_is_the_devices_own_settled_lines():
    files = {k: DATA / f"chain_result_{k}.txt" for k in LIFT_SETTLED}
    if not all(f.exists() for f in files.values()):
        pytest.skip("data/grasp/recorded is git-excluded")
    import re

    for key, path in files.items():
        lift = path.read_text().split("stage 4 LIFT", 1)[1].split("stage 5", 1)[0]
        got = re.search(
            r"settled \(torso frame, grip\): right [\d.]+ mm off the command \((.+?) mm\)", lift
        )
        assert [float(v) for v in got.group(1).split(",")] == list(LIFT_SETTLED[key]), key


def test_the_held_object_is_where_it_sat_in_the_jaws():
    obj, desk = bar_obj(), bar_desk()
    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 0.0)
    held = gc.held_primitive(obj, c)
    assert held["type"] == "box" and np.allclose(held["half"], [BAR_L / 2, BAR_W / 2, BAR_T / 2])
    R, p = gc.wrist_frame(c["grip"], c["fingers"], c["jaw"])
    assert np.allclose(p + R @ held["pos"], obj["centroid"])  # its middle, back in the torso frame
    assert np.allclose(R @ held["R"][:, 0], obj["axes"][0])  # its long axis
    assert abs(np.linalg.det(held["R"]) - 1) < 1e-9
    assert held["pos"][0] > gc.GRIP_M  # most of the bar lies beyond the grip point, on the desk
    # the wrist rolled half a turn about the fingers (the jaw's other sign): the same bar, on the
    # other side of the wrist's axis
    c20 = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 20.0)
    one, other = gc.held_primitive(obj, c20), gc.held_primitive(obj, c20, jaw=-c20["jaw"])
    assert np.allclose(other["pos"], one["pos"] * [1, -1, -1]) and abs(one["pos"][2]) > 0.01
    for h, jaw in ((one, c20["jaw"]), (other, -c20["jaw"])):
        R, p = gc.wrist_frame(c20["grip"], c20["fingers"], jaw)
        assert np.allclose(p + R @ h["pos"], obj["centroid"])
    cup = cup_obj()
    side = gc.side_pinches(cup, desk, diameter_m=0.07)[0][0]
    h = gc.held_primitive(cup, side)
    assert h["type"] == "cylinder" and h["radius"] == 0.035 and h["half_height"] == 0.055
    assert np.allclose(h["pos"], [gc.GRIP_M, 0, 0], atol=1e-9)  # its axis through the grip point
    # the wrist as the ARM holds it — the solver's pose, 4 mm and a few degrees off the ideal
    # one: the bar is still where the look saw it, so it sits elsewhere in that wrist
    R, p = gc.wrist_frame(c["grip"], c["fingers"], c["jaw"])
    tilt = np.deg2rad(5.0)
    Rz = np.array([[np.cos(tilt), -np.sin(tilt), 0], [np.sin(tilt), np.cos(tilt), 0], [0, 0, 1]])
    R2, p2 = R @ Rz, p + np.array([0.003, -0.002, 0.002])
    solved = gc.held_primitive(obj, wrist=(R2, p2))
    assert np.allclose(p2 + R2 @ solved["pos"], obj["centroid"])
    assert np.allclose(R2 @ solved["R"][:, 0], obj["axes"][0])
    assert np.linalg.norm(solved["pos"] - held["pos"]) > 0.003
    # the object's cloud lies in its primitive, whichever wrist it is seen from
    cloud = box_cloud(obj)
    assert gc.primitive_distance(solved, cloud, wrist=(R2, p2)).max() < 1e-9
    assert gc.primitive_distance(h, cylinder_cloud(cup), wrist=gc.wrist_frame(
        side["grip"], side["fingers"], side["jaw"])).max() < 1e-9  # fmt: skip
    assert gc.primitive_distance(solved, cloud + [0.0, 0.0, 0.05], wrist=(R2, p2)).min() > 0.029


def test_an_object_that_cannot_stand_for_what_is_held_is_named():
    obj, cup = bar_obj(), cup_obj()
    assert gc.object_fault(obj) is None and gc.object_fault(obj, box_cloud(obj)) is None
    assert gc.object_fault(cup, cylinder_cloud(cup)) is None
    assert "not an object" in gc.object_fault(None)
    # a scalar where a point belongs would broadcast into a centre metres away
    assert "shapes" in gc.object_fault(dict(obj, base_centre=10.0))
    assert "shapes" in gc.object_fault(dict(obj, extents=[0.13, 0.05]))
    assert "missing or unreadable" in gc.object_fault({k: v for k, v in obj.items() if k != "axes"})
    assert "not finite" in gc.object_fault(dict(obj, extents=[0.13, float("nan"), 0.02]))
    assert "right angles" in gc.object_fault(dict(obj, axes=np.ones((3, 3))))
    assert "sizes between" in gc.object_fault(dict(obj, extents=[0.13, 0.05, -0.02]))
    # ...and an object with another thing's cloud (the plan put together from two)
    assert "of its cloud" in gc.object_fault(obj, box_cloud(obj) + [0.0, 0.10, 0.0])


def test_a_gripper_on_its_way_in_is_tested_against_the_object():
    obj, desk = bar_obj(), bar_desk()
    cloud = box_cloud(obj)
    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 0.0)
    R, p = gc.wrist_frame(c["grip"], c["fingers"], c["jaw"])

    def pose(dp):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p + dp
        return T

    back = [pose(-c["fingers"] * s) for s in (0.10, 0.05, 0.0)]  # through the mouth: clean
    deeper = pose(c["fingers"] * 0.09)  # 9 cm too deep: the gripper's base is where the bar is
    hits = gc.sweep_hits(np.stack(back + [deeper]), cloud)
    assert list(hits[:3]) == [0, 0, 0] and hits[3] > 0


# ──────────── the desk's edge in a painted look ────────────


def test_the_desks_edge_is_found_in_a_painted_look():
    cv2 = pytest.importorskip("cv2")
    import points as pt
    import selftest as st

    n, c = st.desk()
    ke, be = 0.03, 0.33
    u0, u1, v0, v1 = 250, 1050, 300, 760
    vv, uu = np.mgrid[v0:v1, u0:u1]
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(float)
    rays, o = pt.rays_torso(uv, st.K, st.DIST, st.T_CAM)
    z = ((c - o) @ n) / (rays @ n)
    P = o + rays * z[:, None]
    on_desk = P[:, 0] >= ke * P[:, 1] + be
    z = np.where(on_desk, z, ((c - n * 0.75 - o) @ n) / (rays @ n))  # past the edge: the floor
    depth = np.zeros((st.H, st.W))
    depth[v0:v1, u0:u1] = (np.round(z * 1000) / 1000).reshape(v1 - v0, u1 - u0)
    image = np.full((st.H, st.W, 3), (48, 46, 44), np.uint8)
    wood = np.where(on_desk[:, None], np.array([130, 165, 195]), np.array([48, 46, 44]))
    image[v0:v1, u0:u1] = wood.reshape(v1 - v0, u1 - u0, 3)
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    near = np.array([0.38, -0.03, 0.0])
    got = gc.find_desk_edge(image, depth, st.K, st.DIST, st.T_CAM, (n, c), near)
    assert got["source"] == "image" and got["step"] == 1 and got["n_inliers"] >= 40
    for y in (-0.15, 0.0, 0.15):
        assert abs((got["edge_fit"][0] * y + got["edge_fit"][1]) - (ke * y + be)) < 0.002, y
    coarse = gc.find_desk_edge(None, depth, st.K, st.DIST, st.T_CAM, (n, c), near)  # stereo alone
    assert coarse["source"] == "stereo"
    assert abs(coarse["edge_fit"][1] - be) < 0.01
    with pytest.raises(gc.EdgeError):
        gc.find_desk_edge(image, np.zeros_like(depth), st.K, st.DIST, st.T_CAM, (n, c), near)
    # and the silhouette's width: a 7 cm tub seen from the head camera
    tub = (np.linalg.norm(P[:, :2] - [0.45, 0.05], axis=1) < 0.035).reshape(v1 - v0, u1 - u0)
    mask = np.zeros((st.H, st.W), bool)
    mask[v0:v1, u0:u1] = tub
    centre = np.array([0.45, 0.05, c[2] - (n[0] * 0.05 + n[1] * 0.05) / n[2]])
    wide = gc.silhouette_width(mask, centre, st.K, st.DIST, st.T_CAM, n)
    assert abs(wide - 0.07) < 0.004


# ──────────── GraspGenX: where it is, and the file protocol ────────────


def test_graspgenx_settings_come_from_the_environment(tmp_path):
    capra_home = tmp_path / "capra"  # the Thor's workspace (CAPRA_HOME)
    env = {"HOME": str(tmp_path), "CAPRA_HOME": str(capra_home)}
    s = gc.graspgenx_settings(env)
    assert s == {
        "server": None,
        "python": None,
        "assets": None,
        "gripper": "yam_finray",
        "timeout_s": 300.0,
    }
    thor = capra_home / ".venv_graspgenx/bin"
    thor.mkdir(parents=True)
    (thor / "python").write_text("")
    assets = capra_home / "graspgenx/weights/custom_grippers"
    assets.mkdir(parents=True)
    s = gc.graspgenx_settings(env)  # the Thor's staged locations are found without a variable
    assert s["python"] == thor / "python" and s["assets"] == assets
    mac = tmp_path / ".capra/venvs/graspgenx/bin"
    mac.mkdir(parents=True)
    (mac / "python").write_text("")
    assert gc.graspgenx_settings(env)["python"] == mac / "python", "the Mac's location first"
    env.update(CAPRA_GGX_PYTHON="/x/python", CAPRA_GGX_ASSETS="/x/assets", CAPRA_GGX_GRIPPER="g",
               CAPRA_GGX_SERVER="tcp://127.0.0.1:5791", CAPRA_GGX_TIMEOUT="12")  # fmt: skip
    s = gc.graspgenx_settings(env)
    assert (str(s["python"]), str(s["assets"]), s["gripper"]) == ("/x/python", "/x/assets", "g")
    assert s["server"] == "tcp://127.0.0.1:5791" and s["timeout_s"] == 12.0
    with pytest.raises(gc.GraspGenXUnavailable, match="CAPRA_GGX_PYTHON"):
        gc.propose_graspgenx(
            np.zeros((100, 3)),
            tmp_path,
            settings=gc.graspgenx_settings({"HOME": "/nowhere", "CAPRA_HOME": "/nowhere"}),
        )


STAND_IN = """
import json, sys
import numpy as np
req = json.load(open(sys.argv[sys.argv.index("--request") + 1]))
assert req["protocol"] == "capra.grasp_proposals/1" and req["gripper"] == "yam_finray"
pts = np.load(req["cloud"])["points"]
T = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
T[:, :3, 3] = pts.mean(axis=0)
reply = {"protocol": req["protocol"], "device": "stand-in", "n_points": len(pts)}
with open(req["out"], "wb") as f:
    np.savez(f, grasps=T, scores=np.array([0.9, 0.8, 0.1], np.float32),
             tags=np.array(["diff", "obb", "diff"]), reply=json.dumps(reply))
"""


def test_the_file_protocol_with_a_stand_in_worker(tmp_path):
    worker = tmp_path / "stand_in.py"
    worker.write_text(STAND_IN)
    s = {"server": None, "python": sys.executable, "assets": tmp_path, "gripper": "yam_finray",
         "timeout_s": 60.0, "worker": worker}  # fmt: skip
    pts = box_cloud(bar_obj(), 500)
    out = gc.propose_graspgenx(pts, tmp_path / "work", settings=s, seed=3)
    assert out["grasps"].shape == (3, 4, 4) and np.allclose(out["scores"], [0.9, 0.8, 0.1])
    assert out["tags"] == ["diff", "obb", "diff"]
    assert out["meta"]["mode"] == "subprocess" and out["meta"]["device"] == "stand-in"
    assert np.allclose(out["grasps"][0, :3, 3], pts.mean(axis=0), atol=1e-6)
    req = json.loads((tmp_path / "work/ggx_request.json").read_text())
    assert req["seed"] == 3 and req["planner"] == "graspmoe" and Path(req["cloud"]).exists()
    # a worker that exits well and answers nonsense is as unusable as one that does not answer
    worker.write_text(
        STAND_IN.replace("scores=np.array([0.9, 0.8, 0.1], np.float32)", "scores=np.zeros(2)")
    )
    with pytest.raises(gc.GraspGenXUnavailable, match="3 grasps and 2 scores"):
        gc.propose_graspgenx(pts, tmp_path / "work", settings=s)
    worker.write_text(STAND_IN.replace("grasps=T", "poses=T"))
    with pytest.raises(gc.GraspGenXUnavailable, match="unreadable answer"):
        gc.propose_graspgenx(pts, tmp_path / "work", settings=s)
    worker.write_text(STAND_IN.replace("reply=json.dumps(reply)", 'reply="[]"'))
    with pytest.raises(gc.GraspGenXUnavailable, match="reply is not an object"):
        gc.propose_graspgenx(pts, tmp_path / "work", settings=s)
    with pytest.raises(gc.GraspGenXUnavailable, match="CAPRA_GGX_TIMEOUT"):
        gc.graspgenx_settings({"HOME": str(tmp_path), "CAPRA_GGX_TIMEOUT": "300s"})
    # a worker that fails is "unavailable", with its own last words
    worker.write_text("import sys\nprint('no torch here', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(gc.GraspGenXUnavailable, match="exited 3: no torch here"):
        gc.propose_graspgenx(pts, tmp_path / "work", settings=s)


def test_the_real_worker_says_what_is_missing_without_graspgenx(tmp_path):
    try:
        import graspgenx  # noqa: F401

        pytest.skip("GraspGenX is importable here: this is the test of a venv without it")
    except ImportError:
        pass
    s = {
        "server": None,
        "python": sys.executable,
        "assets": tmp_path,
        "gripper": "yam_finray",
        "timeout_s": 120.0,
    }
    with pytest.raises(gc.GraspGenXUnavailable, match="exited 3"):
        gc.propose_graspgenx(box_cloud(bar_obj(), 500), tmp_path, settings=s)
    assert (
        tmp_path / "x_grippers/yam_finray/config.json"
    ).exists()  # the description was written first


# ──────────── grasp_plan.py's small parts ────────────


def test_prompts_ranking_and_the_close_width():
    assert gp.numbers("717,530", 2, "--point") == [717.0, 530.0]
    assert gp.numbers("418 340 576 517", 4, "--box") == [418.0, 340.0, 576.0, 517.0]
    with pytest.raises(ValueError, match="--point takes 2 numbers"):
        gp.numbers("717", 2, "--point")
    with pytest.raises(ValueError):
        gp.numbers("a,b", 2, "--point")
    # room first: 10 mm more room outweighs a third of a point of score
    assert gp.merit(30, 0.77) > gp.merit(10, 0.96) > gp.merit(10, 0.90) > gp.merit(-2, 0.97)
    assert gp.merit(80, 0.5) == gp.merit(30, 0.5)  # capped
    assert gp.close_width_mm({"expect_width_m": 0.020}) == 18.0  # the hand-made grasp's close
    label = "GraspGenX #437 (diff): level, fingers +25 deg from square to the edge, jaws vertical"
    line = gp.card_summary("bar", label + ", pulled back 20 mm")
    assert line.startswith("GRASP the bar: GraspGenX #437 (diff): level, fingers +25 deg, jaws")
    assert len(line) <= 95  # the device cuts a card's line at 160 and adds the scene after it
    assert gp.close_width_mm({"width_m": 0.0755}) == 74.0
    assert (
        gp.close_width_mm({"width_m": 0.001}) == 3.0 and gp.close_width_mm({"width_m": 0.2}) == 91.0
    )
    s = {"python": "/v/python", "model": "sam2.1_b.pt", "device": "cuda:0"}
    cmd = gp.sam_command(
        "a.jpg", "m.png", "o.jpg", s, points=[[717.0, 530.0]], negs=[[1, 2]], box=None, text=None
    )
    assert cmd[:2] == ["/v/python", str(GRASP / "segment.py")]
    rest = "--image a.jpg --point 717 530 --neg 1 2 --model sam2.1_b.pt --out m.png --overlay o.jpg"
    assert cmd[2:] == (rest + " --device cuda:0").split()
    env = {"HOME": "/nowhere", "CAPRA_SAM_PYTHON": "/t/python", "CAPRA_SAM_MODEL": "sam3.pt"}
    assert gp.sam_settings(env) == {"python": Path("/t/python"), "model": "sam3.pt", "device": None}
    assert gp.sam_settings({"HOME": "/nowhere"})["python"] is None
    with pytest.raises(gp.Refused, match="CAPRA_SAM_PYTHON"):
        gp.run_sam(
            Path("a.jpg"),
            Path("."),
            "x",
            gp.sam_settings({"HOME": "/nowhere"}),
            points=[[1, 2]],
            negs=[],
            box=None,
            text=None,
        )


def test_the_cli_refuses_a_run_without_a_prompt(capsys):
    with pytest.raises(SystemExit):
        gp.parse(["t3"])
    assert "give a prompt" in capsys.readouterr().err
    a, prompt = gp.parse(["t3", "--point", "717,530", "--box", "1,2,3,4", "--edge", "0.03,0.33"])
    assert prompt == {
        "points": [[717.0, 530.0]],
        "negs": [],
        "box": [1.0, 2.0, 3.0, 4.0],
        "text": None,
    }
    assert a.edge == [0.03, 0.33] and a.generator == "auto" and a.side == "right"


# ──────────── the look and the mask grasp_plan.py refuses ────────────


def write_look(prefix: Path, t_cap=1000.0, t_body=1000.4) -> Path:
    """The painted desk (selftest.paint) as a look's files, the way grab_look.py records
    them: <prefix>_rgb.jpg, _depth.zip (t_cap inside), _body.json (t inside), _calib.json."""
    cv2 = pytest.importorskip("cv2")
    import selftest as st

    image, depth, _masks, _n, _c = st.paint()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(f"{prefix}_rgb.jpg", image)
    with open(f"{prefix}_depth.zip", "wb") as f:
        np.savez(
            f,
            depth_mm=np.round(depth * 1000).astype(np.uint16),
            K=st.K,
            dist=st.DIST,
            geometry=np.array("raw"),
            t_cap=np.float64(t_cap),
        )
    q = [0.0] * 29
    q[12:15] = st.WAIST
    body = {"q": q, "rpy": list(st.RPY)}
    if t_body is not None:
        body["t"] = t_body
    Path(f"{prefix}_body.json").write_text(json.dumps(body))
    Path(f"{prefix}_calib.json").write_text(json.dumps({"T_torso_cam_optical": st.T_CAM.tolist()}))
    return prefix


def test_a_look_whose_body_sample_is_not_its_frames_is_refused(tmp_path, capsys):
    # a frame pinned five minutes before the body sample it was saved with: the waist, the tilt
    # and the start pose would be read from the body of another moment
    old = write_look(tmp_path / "old", t_cap=1000.0, t_body=1300.0)
    a, _ = gp.parse([str(old), "--mask", "m.png"])
    with pytest.raises(gp.Refused, match=r"the body sample is \+300\.0 s from the frame") as err:
        gp.step_look(a)
    assert err.value.code == 2 and "--stale-body-ok" in str(err.value)
    assert "Take a new look" in str(err.value)
    # a person's word that the robot has not moved since: planned, and said at every turn
    a, _ = gp.parse([str(old), "--mask", "m.png", "--stale-body-ok"])
    ctx = gp.step_look(a)
    assert ctx["body_gap_s"] == 300.0 and "300.0 s" in ctx["stale_body"]
    assert "OVER THE LIMIT, accepted on --stale-body-ok" in capsys.readouterr().out
    # no time on the body sample: nothing says the two are one moment
    blind = write_look(tmp_path / "blind", t_body=None)
    with pytest.raises(gp.Refused, match="time is missing"):
        gp.step_look(gp.parse([str(blind), "--mask", "m.png"])[0])
    # ...and a gap noted beside the look does not stand in for the stamps themselves
    note = {"seq": 7, "t_cap": 1000.0, "body_gap_s": 0.4, "stale_body_ok": False}
    Path(f"{blind}_frame.json").write_text(json.dumps(note))
    import points as pt

    assert pt.load_look(blind)["body_gap_s"] is None
    with pytest.raises(gp.Refused, match="time is missing"):
        gp.step_look(gp.parse([str(blind), "--mask", "m.png"])[0])
    # a look whose grab was cut short is a refusal (exit 2), not a traceback
    cut = write_look(tmp_path / "cut")
    Path(f"{cut}_depth.zip").write_bytes(Path(f"{cut}_depth.zip").read_bytes()[:4000])
    with pytest.raises(gp.Refused, match="cannot read the look") as err:
        gp.step_look(gp.parse([str(cut), "--mask", "m.png"])[0])
    assert err.value.code == 2
    # a look of one moment is planned on, and its line says how far apart the two were
    fresh = write_look(tmp_path / "fresh", t_cap=1000.0, t_body=1000.4)
    ctx = gp.step_look(gp.parse([str(fresh), "--mask", "m.png"])[0])
    assert ctx["stale_body"] is None and ctx["body_gap_s"] == pytest.approx(0.4)
    assert "the body sample +0.40 s from the frame" in capsys.readouterr().out
    assert len(ctx["q0"]) == 17 and ctx["work"] == Path(str(fresh) + "_plan")


def painted_ctx(tmp_path, mask, name="thing"):
    """(a, ctx) for grasp_plan.step_cloud on the painted desk with `mask` as SAM's answer. The
    painted desk fills the picture and has no edge in view: --edge states one."""
    import selftest as st

    image, depth, _masks, _n, _c = st.paint()
    look = {"image_bgr": image, "depth_m": depth, "K": st.K, "dist": st.DIST,
            "waist": st.WAIST, "rpy": st.RPY}  # fmt: skip
    a, _ = gp.parse(["painted", "--mask", "m.png", "--name", name, "--height", "0.02", "--edge",
                     "0.0,0.30"])  # fmt: skip
    ctx = {"look": look, "T": st.T_CAM, "mask": mask, "work": tmp_path,
           "mask_picture": str(tmp_path / f"{name}_sam.jpg")}  # fmt: skip
    return a, ctx


def test_a_mask_that_is_the_desk_is_refused_before_any_generator(tmp_path, capsys):
    pytest.importorskip("cv2")
    import selftest as st

    masks = st.paint()[2]
    u0, u1, v0, v1 = st.ROI
    things = masks["bar"] | masks["tub"]
    # a point on the desk: SAM answers with the desk itself, a third of the frame
    desk = np.zeros((st.H, st.W), bool)
    desk[v0:v1, u0:u1] = True
    desk &= ~things
    a, ctx = painted_ctx(tmp_path, desk)
    with pytest.raises(gp.Refused) as err:
        gp.step_cloud(a, ctx)
    text = str(err.value)
    assert err.value.code == 2 and "cloud" not in ctx  # refused, and before any generator
    assert f"the mask is {int(desk.sum())} px, 29% of the frame" in text
    assert "the thing it gives measures" in text and " mm: the prompt took the desk" in text
    assert "--box x0,y0,x1,y1" in text and str(tmp_path / "thing_sam.jpg") in text
    assert not list(tmp_path.glob("*"))  # no cloud written, no request to GraspGenX
    # a strip of the desk's surface: 1 % of the frame, and half a metre long
    strip = np.zeros_like(desk)
    strip[440:460, 320:980] = True
    strip &= ~things
    a, ctx = painted_ctx(tmp_path, strip)
    with pytest.raises(gp.Refused, match="1% of the frame, and the thing it gives measures") as err:
        gp.step_cloud(a, ctx)
    assert err.value.code == 2
    # the bar itself is a thing: the step runs to its end
    a, ctx = painted_ctx(tmp_path, masks["bar"], "bar")
    gp.step_cloud(a, ctx)
    assert abs(ctx["info"]["length_m"] - 0.113) < 0.01 and "bar: 1" in capsys.readouterr().out
    assert gp.mask_fault(masks["bar"], ctx["info"]) is None and gp.mask_fault(masks["bar"]) is None
    assert "29% of the frame" in gp.mask_fault(desk)  # nothing fitted: the share alone says it
    long = dict(ctx["info"], length_m=0.41)
    assert "measures 410 x" in gp.mask_fault(masks["bar"], long)
    assert gp.mask_fault(masks["bar"], dict(ctx["info"], length_m=0.39)) is None


def test_no_chain_with_not_one_candidate_says_why_and_points_at_no_empty_file():
    ring = {"length_m": 0.031, "width_m": 0.028, "height_m": 0.004}
    low = "no top-down pinch: it is 4 mm high: the pads would hold less than 10 mm of it"
    ctx = {"funnel": {"proposals": 776, "kept": 0}, "geo": {"built": 0, "usable": 0, "why": [low]}}
    text = gp.no_candidates_text("ring", ring, ctx, "ring_sam.jpg")
    assert text.startswith("not one grasp candidate was built for the ring (31 x 28 x 4 mm)")
    assert "GraspGenX gave 776 proposals and the screen kept 0" in text
    assert f"the geometric generator offered none ({low})" in text
    assert "ring_sam.jpg shows what it took" in text and "candidates.json" not in text
    assert "No side of it fits" not in text  # 4 mm does
    box = {"length_m": 0.30, "width_m": 0.20, "height_m": 0.12}
    ctx = {"ggx_off": "no interpreter", "geo": {"built": 4, "usable": 0, "why": []}}
    text = gp.no_candidates_text("box", box, ctx, "the mask")
    assert "GraspGenX did not run (no interpreter)" in text
    assert "the geometric generator built 4, none of which holds the object clear" in text
    assert "No side of it fits the 93 mm jaws." in text


# ──────────── the arm (mujoco + the platform's model) ────────────


@pytest.fixture(scope="module")
def planner():
    pytest.importorskip("mujoco")
    from capra.device import robot_model
    from capra.device import upper_body as ub

    if not robot_model.resolve(robot_model.BASE).exists():
        pytest.skip("Menagerie's g1.xml is not installed (scripts/install_g1.sh)")
    import grasp_stages as gs

    desk = bar_desk()
    scene = gs.desk_scene(desk, Q17)
    obj = bar_obj()
    pl = gs.ChainPlanner(Q17, desk, scene, CORR, obj=obj, object_points=box_cloud(obj))
    return gs, ub, pl, desk, scene, obj


def test_the_desk_box_is_the_first_sessions(planner):
    _gs, _ub, _pl, _desk, scene, _obj = planner
    box = scene[0]
    assert box["name"] == "desk" and box["size"] == REF["scene"]["size"]
    # to the 0.3 degrees the two edge directions differ by, over the box's half metre
    assert np.allclose(box["center"], REF["scene"]["center"], atol=4e-3)
    assert abs(box["yaw_deg"] - REF["scene"]["yaw_deg"]) < 0.4


def test_ik_puts_the_grip_point_and_both_axes_on_a_pose_the_arm_can_take(planner):
    gs, _ub, pl, _desk, _scene, _obj = planner
    arm = pl.arm
    q = np.array(REF["q_grasp"])
    p, R = arm.wrist(q)
    target = p + R @ np.array([gc.GRIP_M, 0, 0])
    got, e, fa, ja = arm.ik(arm.q0, target, R[:, 0], R[:, 1])
    assert e < 1e-3 and fa < 0.5 and ja < 0.5
    assert np.allclose(arm.grip(got), target, atol=1e-3)
    assert np.allclose(got[[0, 1, 2]], arm.q0[[0, 1, 2]])  # the waist is not the arm's to move
    poses, why = arm.poses(target, R[:, 0], R[:, 1])
    assert poses and all(arm.judge(x) == "ok" for x in poses)
    far, why = arm.poses(target + np.array([0.6, 0.0, 0.0]), R[:, 0], R[:, 1])
    assert far == [] and why == {"not reached": len(arm.seeds)} and arm.nearest_miss["mm"] > 100


def test_the_first_sessions_grasp_gives_the_first_sessions_chain(planner):
    gs, ub, pl, desk, scene, obj = planner
    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 20.0)
    res = pl.plan(c)
    assert res["status"] == "ok", res
    plan = res["plan"]
    # the pre-grasp it played: 10 cm to the right along the edge and 7 cm back from the desk
    assert (
        res["approach"] == "sideways"
        and abs(plan["s"] - 0.10) < 1e-9
        and abs(plan["b"] - 0.07) < 1e-9
    )
    assert abs(plan["dz"] - 0.05) < 1e-9 and abs(plan["r"] - 0.08) < 1e-9
    assert np.abs(np.array(plan["q_grasp"]) - REF["q_grasp"]).max() < 0.02
    assert np.abs(np.array(plan["q_pre"]) - REF["q_pre"]).max() < 0.02
    assert np.allclose(plan["R_des"], REF["R_des"], atol=6e-3)
    for k in ("PRE-GRASP", "GRASP", "LIFT"):
        assert np.allclose(plan["desired"][k], REF["desired"][k], atol=1e-3)
        assert np.allclose(plan["commanded"][k], REF["commanded"][k], atol=1e-3)
        assert np.allclose(np.array(plan["desired_scene"][k]) - plan["commanded"][k], pl.off[k])
    for name, (dur, hold) in (
        ("PRE-GRASP", (4.0, 1.0)),
        ("SLIDE IN", (2.5, 2.0)),
        ("LIFT", (2.5, 1.0)),
    ):
        tr = plan["stages"][name]
        assert abs(tr["t"][-1] - (dur + hold)) < 1e-6 and tr["q"][-1] == tr["q"][-2]
    assert plan["stages"]["SLIDE IN"]["q"][0] == plan["stages"]["PRE-GRASP"]["q"][-1]  # the join
    assert (
        plan["self_min"] >= gs.MIN_ROOM_MM
        and min(v["desk"] for v in plan["room"].values()) >= gs.MIN_ROOM_MM
    )
    # the CARRY, with the bar in the jaws, and the whole chain as the poster rebuilds it
    assert pl.carry(plan) is plan
    assert (
        abs(plan["stages"]["CARRY"]["t"][-1] - 7.0) < 1e-6 and plan["carry_score"] >= gs.MIN_ROOM_MM
    )
    bar = plan["bar"]
    assert min(bar["carry_desk_mm"], bar["carry_body_mm"], bar["lift_desk_mm"]) >= gs.MIN_ROOM_MM
    assert bar["lift_dip_mm"] >= -gs.SUPPORT_DIP_MM  # the bar leaves the desk upwards
    # a lift that first dips 8 mm (a via under the grasp pose) and then rises as planned: after
    # LIFT_FREE_S the bar is clear of the desk, the gripper, past the desk's edge, was clear of
    # it all along — and the bar was pressed into the desk on the way
    grasp_cmd, R_des = np.array(plan["commanded"]["GRASP"]), np.array(plan["R_des"])
    q_dip, err, _f, _j = pl.arm.ik(
        plan["q_grasp"], grasp_cmd - desk.n * 0.008, R_des[:, 0], R_des[:, 1]
    )
    assert err < gs.IK_TOL_M
    dipping = ub.trajectory_between(
        plan["q_grasp"], plan["q_lift"], duration_s=2.5, hold_s=1.0, via=[q_dip.tolist()]
    )
    pressed = pl._held(plan["held"]).held_room(
        dipping, pl._span(dipping, "GRASP", "LIFT"), gs.LIFT_FREE_S
    )
    # (8 mm under the grasp's command, where the hand hangs 16.5 mm low; the lift's own offset is
    # 1.3 mm high, so the hand is expected to gain 18 mm on its command over the lift, 2 mm of
    # them by the time of the dip)
    assert pressed["desk"][0] >= gs.MIN_ROOM_MM and -8.5 < pressed["dip"][0] < -5
    assert "pressed 6 mm into the desk" in gs.held_fault(pressed)
    # the bar is carried where it sat in the jaws of the SOLVED pose: its middle, taken back to
    # the torso frame through the wrist the arm really holds there (its FK, where the hand is
    # expected to be), is the bar's middle
    wp, wR = pl.scene_wrist(plan["q_grasp"], pl.off["GRASP"])
    assert np.allclose(wp + wR @ plan["held"]["pos"], obj["centroid"], atol=1e-9)
    ideal = np.array(plan["desired_scene"]["GRASP"]) - np.array(plan["R_des"])[:, 0] * gc.GRIP_M
    assert np.linalg.norm(wp - ideal) < gs.IK_TOL_M + 0.02  # the solver's residual, lever included
    full = dict(plan, q0=Q17, scene=scene, side="right", n_t=N_T, c_t=C_T, edge_fit=EDGE_FIT,
                E0=desk.E.tolist(), corrections=CORR, object=obj,
                object_cloud=pl.obj_pts.tolist())  # fmt: skip
    for key in (
        "q0",
        "q_pre",
        "q_grasp",
        "q_lift",
        "via",
        "carry_via",
        "stages",
        "desired",
        "R_des",
        "scene",
    ):
        assert key in full, key  # what post_arm.py and stand_preview2.py read from the chain
    rebuilt = gs.rebuild(full)
    assert list(rebuilt) == ["PRE-GRASP", "SLIDE IN", "LIFT", "CARRY"]
    assert all(r["report"]["ok"] for r in rebuilt.values())
    # the same chain through every check of the planner, as the poster runs it
    checked = gs.verify(full, clearance_model=None)
    assert checked["problems"] == [] and checked["swept"] is False and checked["skipped"] == []
    assert list(checked["rooms"]) == ["PRE-GRASP", "SLIDE IN", "LIFT", "CARRY"]
    assert checked["rooms"]["SLIDE IN"] == plan["room"]["SLIDE IN"]  # the planner's own numbers
    assert checked["held"]["CARRY"]["body"][0] == bar["carry_body_mm"]
    assert checked["held"]["LIFT"]["desk"][0] == bar["lift_desk_mm"]
    assert checked["clearance"] == gs.PLATFORM
    # a plan that does not carry the object's cloud, or the object: it says what it cannot test
    bare = gs.verify({k: v for k, v in full.items() if k != "object_cloud"}, clearance_model=None)
    assert bare["swept"] is None and any("cloud" in t for t in bare["skipped"])
    for junk in ([], [[float("nan")] * 3] * 80, "none"):
        bare = gs.verify(dict(full, object_cloud=junk), clearance_model=None)
        assert bare["swept"] is None and any("cloud" in t for t in bare["skipped"]), junk
    bare = gs.verify({k: v for k, v in full.items() if k != "object"}, clearance_model=None)
    assert bare["held"] is None and any("no object" in t for t in bare["skipped"])
    for wrong in (dict(obj, base_centre=10.0), dict(obj, axes=np.ones((3, 3)))):
        bare = gs.verify(dict(full, object=wrong), clearance_model=None)
        assert bare["held"] is None and any("cannot be held" in t for t in bare["skipped"])
    elsewhere = dict(obj, base_centre=np.asarray(obj["base_centre"]) + [0.0, 0.2, 0.0])
    bare = gs.verify(dict(full, object=elsewhere), clearance_model=None)
    assert bare["held"] is None and any("of its cloud" in t for t in bare["skipped"])
    # on other live joints (the left arm and the waist a little elsewhere) the platform still
    # validates it...
    live = list(Q17)
    live[0] += 0.02
    live[3] += 0.05
    assert all(r["report"]["ok"] for r in gs.rebuild(full, q_live=live).values())
    # ...and the planner's checks see the hand where that waist carries it against the LOOK's
    # desk and bar: the same arm joints, the wrist a lever arm times the turn from the plan's
    turned = list(Q17)
    turned[0] += 0.045
    moved = gs.verify(full, q_live=turned, clearance_model=None)
    q_there = moved["stages"]["SLIDE IN"]["trajectory"]["q"][-1]  # the planned arm, that waist
    assert q_there[0] == pytest.approx(turned[0], abs=1e-4)
    wp2, _wR2 = moved["planner"].scene_wrist(q_there, pl.off["GRASP"])
    lever = float(np.linalg.norm(wp[:2]))  # the waist's yaw axis runs through the torso's origin
    assert 0.6 * 0.045 * lever < np.linalg.norm(wp2 - wp) < 1.4 * 0.045 * lever
    held_moved = moved["planner"].held_at(q_there)
    assert np.linalg.norm(held_moved["pos"] - plan["held"]["pos"]) > 0.004  # the bar stayed put
    # 8 mm of hand towards the desk's face: the rooms to the desk are those of the turned waist
    assert moved["rooms"]["SLIDE IN"]["desk"] < plan["room"]["SLIDE IN"]["desk"]
    assert moved["held"]["CARRY"]["desk"][0] != bar["carry_desk_mm"]


def test_rooms_are_read_where_the_hand_will_be_not_where_it_is_commanded(planner):
    gs, _ub, pl, desk, _scene, _obj = planner
    q = np.array(REF["q_grasp"])
    here = pl.rooms.at(q)
    nearer = pl.rooms.at(q, desk.a * 0.004)  # the same pose, the robot 4 mm nearer the desk
    assert here["desk"] - nearer["desk"] in (3, 4, 5)
    assert (here["torso"], here["legs"]) == (nearer["torso"], nearer["legs"])
    assert np.allclose(pl.off["GRASP"], [0.002, 0.0, -0.0165] - desk.a * 0.004 - desk.e * 0.016)
    # ...and at the lift's end by the offset measured at the lift, not the grasp's
    assert np.allclose(pl.off["LIFT"], [0.0086, 0.0337, 0.0013] - desk.a * 0.002 - desk.e * 0.026)
    assert np.allclose(pl.off["REST"], 0)


def test_a_chain_that_would_push_the_object_is_refused(planner):
    gs, _ub, pl, desk, _scene, obj = planner
    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 20.0)
    plan = pl.plan(c)["plan"]
    s2 = plan["stages"]["SLIDE IN"]
    slide = gs.ramp(s2, pl.off["PRE-GRASP"], pl.off["GRASP"])
    assert np.allclose(slide(0.0), pl.off["PRE-GRASP"]) and np.allclose(slide(9.0), pl.off["GRASP"])
    assert not pl.sweeps(s2, slide)
    # the same slide with something where a finger is when the slide begins
    p, R = pl.arm.wrist(np.array(plan["q_pre"]))
    in_finger = p + pl.off["PRE-GRASP"] + R @ np.array([0.18, 0.06, 0.0])
    blocked = gs.ChainPlanner.__new__(gs.ChainPlanner)
    blocked.__dict__.update(pl.__dict__)
    blocked.obj_pts = in_finger + np.random.default_rng(0).uniform(-0.003, 0.003, size=(50, 3))
    assert blocked.sweeps(s2, slide)
    stages = dict(plan["stages"])
    found = blocked.check(stages)
    assert found["swept"] is True and any("push the object" in t for t in found["problems"])
    # ...or where a finger is only at the END of the slide: the last pose is tested too
    p, R = pl.arm.wrist(np.array(plan["q_grasp"]))
    at_end = p + pl.off["GRASP"] + R @ np.array([0.215, 0.0465 + 0.006, 0.0])
    blocked.obj_pts = at_end + np.random.default_rng(1).uniform(-0.001, 0.001, size=(50, 3))
    assert blocked.sweeps(s2, slide) and "through the object" in blocked.grasp_fault(
        plan["q_grasp"]
    )
    # the reach test's own round trip (another pace: other sampled poses) is read the same way
    ub = pl.ub
    reach = ub.trajectory_between(
        Q17, plan["q_pre"], duration_s=3.5, hold_s=1.0, back=True, via=plan["via"]
    )
    assert pl.check_reach(reach, 3.5) == []
    blocked.obj_pts = in_finger + np.random.default_rng(0).uniform(-0.003, 0.003, size=(50, 3))
    assert any("push the object" in t for t in blocked.check_reach(reach, 3.5))
    blocked.obj_pts = None  # no cloud: nothing to test against (verify() says so: `skipped`)
    assert not blocked.sweeps(s2, slide)


def test_an_object_out_of_reach_says_by_how_much(planner):
    _gs, _ub, pl, desk, _scene, _obj = planner
    cup = cup_obj(centre=(0.42, 0.13))  # where the paper cup stood in look t3
    got, _ = gc.side_pinches(cup, desk, diameter_m=0.07)
    res = pl.plan(got[2])
    assert res["status"] == "unreachable" and res["short_mm"] > 4.0 and "short_judge" in res


def test_a_round_thing_within_reach_gets_a_side_pinch_chain_and_is_carried(planner):
    gs, _ub, _pl, _desk, _scene, _obj = planner
    cup = cup_obj(centre=(0.38, -0.12))  # 5 cm in from the edge, on the right arm's side
    desk = gc.Desk(N_T, C_T, EDGE_FIT, cup["base_centre"])
    cloud = cylinder_cloud(cup)
    scene = gs.desk_scene(desk, Q17)
    pl = gs.ChainPlanner(Q17, desk, scene, CORR, obj=cup, object_points=cloud)
    cands, _ = gc.side_pinches(cup, desk, diameter_m=0.07, thetas_deg=(20.0, 40.0))
    done = []
    for c in cands:
        res = pl.plan(c)
        if res["status"] == "ok" and pl.carry(res["plan"]) is not None:
            done.append((c, res["plan"]))
    assert done, "no side pinch of a cup 5 cm in from the edge gives a chain"
    c, plan = done[0]
    R = np.array(plan["R_des"])
    assert abs(R[:, 0] @ desk.n) < 1e-6 and abs(R[:, 1] @ desk.n) < 1e-6  # level fingers and jaws
    assert plan["held"]["type"] == "cylinder"
    bar = plan["bar"]
    assert min(bar["carry_body_mm"], bar["carry_desk_mm"], bar["lift_desk_mm"]) >= gs.MIN_ROOM_MM
    full = dict(plan, q0=Q17, scene=scene, side="right")
    assert all(r["report"]["ok"] for r in gs.rebuild(full).values())


def test_the_rooms_are_never_read_on_the_platforms_short_jaws(planner):
    gs, _ub, pl, desk, scene, _obj = planner
    import mujoco

    m = pl.rooms.arm.m  # the clearance model: the platform's, with the real fingers added
    name = gs.FINGERS_GEOM.format(side="right")
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0 and gid in pl.rooms.far
    assert mujoco.mj_name2id(pl.arm.m, mujoco.mjtObj.mjOBJ_GEOM, name) < 0  # not the platform's
    # one box for the fingers' whole travel, in the wrist frame: to the real finger ends, as
    # wide as the open fingers' outer faces, and the space between them too — after the close
    # the fingers are THERE (a neighbour's corner at wrist (215, 25, 0) mm is inside it)
    lo, hi = m.geom_pos[gid] - m.geom_size[gid], m.geom_pos[gid] + m.geom_size[gid]
    assert abs(hi[0] - gc.TIP_REAL_M) < 1e-6 and lo[0] < 0.14
    assert hi[1] > gc.PAD_GAP_M / 2 + 0.005 and lo[1] < -gc.PAD_GAP_M / 2 - 0.005
    assert np.all(lo < [0.215, 0.025, 0.0]) and np.all([0.215, 0.025, 0.0] < hi)
    # a level pose with the fingers pointing at the desk's face: the platform's jaws (0.205 m)
    # read 17 mm more room than the real finger ends (0.222 m) have
    q = np.array(REF["q_grasp"])
    plain = gs.Rooms(gs.Arm(Q17, scene, n_seeds=1))
    assert 12 <= plain.at(q)["desk"] - pl.rooms.at(q)["desk"] <= 22
    assert gs.arm_fault({"torso": 40, "legs": 30, "desk": 3}) is None
    assert "desk or a neighbour" in gs.arm_fault({"torso": 40, "legs": 30, "desk": 2})
    assert "own torso" in gs.arm_fault({"torso": -1, "legs": 30, "desk": 20})


def test_a_held_object_that_touches_the_body_or_the_desk_refuses_the_stage(planner):
    gs = planner[0]
    ok = {"desk": (20, 1.0), "things": (9000, 0.0), "body": (40, 2.0, "torso_link")}
    assert gs.held_fault(ok) is None and gs.held_fault(dict(ok, dip=(-1.5, 0.2))) is None
    # while it still rests on the desk it may leave it, not be pressed through it
    assert "pressed 5 mm into the desk" in gs.held_fault(dict(ok, dip=(-5.0, 0.3)))
    # scoring the body 15 mm kinder than the desk let a bad carry pass; the limit takes no bonus
    assert "own body" in gs.held_fault(dict(ok, body=(-1, 2.15, "torso_link")))
    assert "the desk" in gs.held_fault(dict(ok, desk=(2, 3.0)))
    assert "a neighbour" in gs.held_fault(dict(ok, things=(0, 3.0)))


def test_the_poster_posts_what_it_checked_and_refuses_a_moved_waist(
    planner, tmp_path, monkeypatch, capsys
):
    gs, ub, pl, desk, scene, obj = planner
    import grasp_post as gpost

    c = next(c for c in gc.edge_pinches(obj, desk)[0] if c["yaw_deg"] == 20.0)
    plan = pl.carry(pl.plan(c)["plan"])
    full = dict(plan, q0=Q17, scene=scene, side="right", n_t=N_T, c_t=C_T, edge_fit=EDGE_FIT,
                E0=desk.E.tolist(), corrections=CORR, clearance_model=gs.PLATFORM, name="bar",
                object=obj, object_cloud=np.round(pl.obj_pts, 4),
                close={"name": "close", "gripper": "right", "width_mm": 18.0},
                summary="GRASP the bar: edge pinch", body_gap_s=0.4,
                stale_body_ok=False)  # fmt: skip
    path = tmp_path / "bar_plan.json"
    path.write_text(json.dumps(gp._plain(full)))
    loaded = json.loads(path.read_text())  # all the poster has: the file, on any machine
    params, lines = gpost.build(loaded, list(Q17), "chain")
    names = [st["name"] for st in params["stages"]]
    # the jaws open as the chain's own first card (the operator's rule)
    assert names == ["open", "PRE-GRASP", "SLIDE IN", "close", "LIFT", "CARRY"]
    assert params["stages"][0] == {"name": "open", "gripper": "right", "width_mm": gpost.OPEN_MM}
    assert params["stages"][3] == {"name": "close", "gripper": "right", "width_mm": 18.0}
    assert params["scene"] == loaded["scene"] and params["summary"] == "GRASP the bar: edge pinch"
    again = gs.verify(loaded, list(Q17))
    assert again["problems"] == [] and again["skipped"] == [] and again["swept"] is False
    for st in params["stages"]:
        if "trajectory" in st:  # what is posted is what was checked
            assert st["trajectory"] == again["stages"][st["name"]]["trajectory"]
    assert any("the held object" in line for line in lines)
    reach, rlines = gpost.build(loaded, list(Q17), "reach")
    assert abs(reach["trajectory"]["t"][-1] - 8.0) < 1e-6 and "REACH TEST" in reach["summary"]
    assert any("its own rooms" in line for line in rlines)
    # a plan without its object or its cloud cannot be checked as the planner checked it: not
    # posted, in either mode
    for missing in ("object_cloud", "object"):
        cut = {k: v for k, v in loaded.items() if k != missing}
        for mode in ("chain", "reach"):
            with pytest.raises(ValueError, match="cannot be made on this plan"):
                gpost.build(cut, list(Q17), mode)
    # the robot's 29 joints as /raw/body gives them, the waist where it was and 0.08 rad on
    body = [0.0] * 29
    for k, i in enumerate(ub.UB_FROM_BODY):
        body[i] = Q17[k]
    monkeypatch.setattr(gpost, "live_joints", lambda base, timeout_s=5.0: list(body))
    assert gpost.main([str(path), "chain", "--dry", "--base", "http://127.0.0.1:1"]) == 0
    out = capsys.readouterr().out
    assert "dry run: not posted" in out and "paired its frame" not in out
    # a plan made on a look whose body sample was not its frame's (--stale-body-ok) is named
    vouched = tmp_path / "vouched_plan.json"
    vouched.write_text(json.dumps(dict(loaded, body_gap_s=300.0, stale_body_ok=True)))
    assert gpost.main([str(vouched), "chain", "--dry", "--base", "http://127.0.0.1:1"]) == 0
    out = capsys.readouterr().out
    assert "this plan's look paired its frame with a body sample +300.0 s from it" in out
    # ...the same gap with nobody's word for it is not posted, and neither is a plan that does
    # not say how its look was paired (one made before the look was checked): the waist guard
    # compares with the look's body sample and cannot tell
    assert (
        gpost.look_fault(loaded) is None
        and gpost.look_fault(json.loads(vouched.read_text())) is None
    )
    for name, doc, why in (
        ("unvouched", dict(loaded, body_gap_s=300.0), "no --stale-body-ok is recorded"),
        ("blind", dict(loaded, body_gap_s=None), "time is missing"),
        ("old", {k: v for k, v in loaded.items() if k != "body_gap_s"}, "Plan again"),
        ("older", {k: v for k, v in loaded.items() if k != "stale_body_ok"}, "Plan again"),
    ):
        bad = tmp_path / f"{name}_plan.json"
        bad.write_text(json.dumps(doc))
        assert gpost.main([str(bad), "chain", "--dry", "--base", "http://127.0.0.1:1"]) == 1, name
        out = capsys.readouterr().out
        assert "REFUSED: the plan" in out and why in out and "dry run" not in out, name
    body[ub.UB_FROM_BODY[0]] += 0.08
    assert gpost.main([str(path), "chain", "--dry", "--base", "http://127.0.0.1:1"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED: more than 0.05 rad of waist since the look" in out and "dry run" not in out


def test_a_run_that_builds_no_candidate_ends_no_chain_with_its_reasons(planner, tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    import selftest as st

    # a flat pad well in on the desk, wider than the jaws: no end over the edge, no pinch across
    look = write_look(tmp_path / "painted")
    pad = np.zeros((st.H, st.W), np.uint8)
    pad[330:450, 760:940] = 255
    cv2.imwrite(str(tmp_path / "pad.png"), pad)
    code = gp.main([str(look), "--mask", str(tmp_path / "pad.png"), "--name", "pad", "--height",
                    "0.02", "--edge", "0.0,0.30", "--generator", "geometric", "--clearance-model",
                    "platform", "--work", str(tmp_path / "work")])  # fmt: skip
    said = capsys.readouterr()
    assert code == 1, said.err
    last = said.err.strip().splitlines()[-1]
    assert last.startswith("NO CHAIN: not one grasp candidate was built for the pad (")
    assert "the geometric generator offered none (no edge pinch: " in last
    assert "no top-down pinch: it is " in last and "mm wide: the jaws open 93 mm" in last
    assert f"{tmp_path / 'pad.png'} shows what it took" in last
    assert "candidates.json" not in last and not (tmp_path / "work/pad_nochain.jpg").exists()


def test_grasp_plan_end_to_end_on_the_recorded_look(tmp_path):
    if os.environ.get("CAPRA_GRASP_E2E") != "1":
        pytest.skip("set CAPRA_GRASP_E2E=1 (30 s; needs data/grasp/recorded and mujoco)")
    pytest.importorskip("mujoco")
    mask = REPO / "data/grasp/recorded/sam_out/locate_t3/bar_mask.png"
    if not mask.exists():
        pytest.skip("the recorded look is not on this machine")
    out = tmp_path / "plan.json"
    code = gp.main(["t3", "--mask", str(mask), "--height", "0.02", "--name", "bar", "--generator",
                    "geometric", "--work", str(tmp_path), "--out", str(out)])  # fmt: skip
    assert code == 0
    plan = json.loads(out.read_text())
    assert plan["schema"] == "capra.grasp_plan/1" and plan["obs"] == "t3"
    assert plan["candidate"]["kind"] == "edge_pinch" and plan["close"]["width_mm"] == 18.0
    # the look's own pairing travels with the plan: its body sample 0.34 s after its frame
    assert plan["body_gap_s"] == pytest.approx(0.335, abs=0.01) and plan["stale_body_ok"] is False
    # the lift is commanded with the offset the hand showed at the lift
    lift = np.array(plan["desired"]["LIFT"]) - plan["commanded"]["LIFT"]
    assert np.allclose(lift, [0.0086, 0.0337, 0.0013])
    read = (
        "q0 q_pre q_grasp q_lift via carry_via stages desired R_des scene a e n_t c_t E0 edge_fit"
    )
    for key in (read + " near_end bar_axis obs").split():  # post_arm.py's and stand_preview2.py's
        assert key in plan, key
    assert (tmp_path / "plan_preview.jpg").stat().st_size > 20_000
