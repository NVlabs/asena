"""The three pieces taken from a recorded-scene workbench into the live planner — the
neighbour partition within the device's box cap, the retreat-then-lift
options after the lifts of record, and the left hand (plain or as the fallback of `--side auto`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_real/grasp"))
import grasp_candidates as gc  # noqa: E402
import grasp_plan as gp  # noqa: E402


def _l_shape(n=400, seed=3):
    """Two thin arms at right angles: one box round both spans the empty corner between them."""
    rng = np.random.default_rng(seed)
    a = np.column_stack(
        [rng.uniform(0.5, 0.7, n), rng.normal(-0.20, 0.004, n), rng.uniform(0.0, 0.1, n)]
    )
    b = np.column_stack(
        [rng.normal(0.7, 0.004, n), rng.uniform(-0.20, -0.05, n), rng.uniform(0.0, 0.1, n)]
    )
    return np.vstack([a, b])


def _volume(pts):
    return float(np.prod(np.ptp(pts, axis=0) + 0.005))


def test_partition_keeps_every_point_and_sheds_the_empty_corner():
    cluster = _l_shape()
    parts = gp.partition_clusters([cluster], cap=15)
    assert 2 <= len(parts) <= 15
    assert sum(len(p) for p in parts) == len(cluster)  # nothing seen is dropped
    stacked = np.vstack(parts)
    assert np.allclose(np.sort(stacked, axis=0), np.sort(cluster, axis=0))
    assert sum(_volume(p) for p in parts) < 0.5 * _volume(cluster)


def test_partition_respects_the_cap_and_small_clusters_stay_whole():
    small = [np.random.default_rng(i).normal(0.6, 0.01, (10, 3)) for i in range(4)]
    assert [len(p) for p in gp.partition_clusters(small, cap=15)] == [10, 10, 10, 10]
    many = [_l_shape(seed=i) for i in range(6)]
    assert len(gp.partition_clusters(many, cap=15)) == 15
    assert gp.partition_clusters([np.zeros((0, 3))], cap=15) == []


def test_neighbour_boxes_number_at_most_the_device_cap():
    desk = gc.Desk([0.0, 0.0, 1.0], [0.5, 0.0, 0.1], (0.0, 0.4), [0.4, 0.0, 0.1])
    q17 = [0.0] * 17
    boxes = gp.neighbour_boxes([_l_shape(seed=i) for i in range(6)], q17, desk)
    assert 2 <= len(boxes) <= gp.NEIGHBOUR_BOX_CAP
    assert [b["name"] for b in boxes] == [f"neighbour{i + 1}" for i in range(len(boxes))]
    assert all(len(b["center"]) == 3 and min(b["size"]) >= 0.01 for b in boxes)


def test_lift_offsets_end_with_the_retreat_options_and_keep_the_order_of_record():
    desk = gc.Desk([0.0, 0.0, 1.0], [0.5, 0.0, 0.1], (0.0, 0.4), [0.4, 0.0, 0.1])
    cand = gc.candidate(np.array([0.5, -0.1, 0.2]), desk.a, np.cross(desk.n, desk.a),
                        kind="side_pinch", source="geometric", score=0.8, label="side")
    lifts = gc.lift_offsets(cand, desk)
    assert np.allclose(lifts[0][1], desk.n * 0.06)  # straight up first, as before
    assert "back from the counter" in lifts[-1][0] and "back from the counter" in lifts[-2][0]
    assert np.allclose(lifts[-2][1], desk.n * 0.06 - desk.a * 0.08)
    assert np.allclose(lifts[-1][1], desk.n * 0.05 - desk.a * 0.05)
    assert not any("back from the counter" in w for w, _ in lifts[:-2])


ARGS = ["look", "--mask", "m.png", "--name", "x"]  # a prompt is required; the mask is not read


def test_side_flag_takes_left_and_auto():
    assert gp.parse(ARGS + ["--side", "left"])[0].side == "left"
    assert gp.parse(ARGS + ["--side", "auto"])[0].side == "auto"
    assert gp.parse(ARGS)[0].side == "right"
    with pytest.raises(SystemExit):
        gp.parse(ARGS + ["--side", "both"])


def _stub_steps(monkeypatch, sides, right_result):
    ctx = {"notes": []}
    monkeypatch.setattr(gp, "step_look", lambda a: ctx)
    for name in ("step_mask", "step_cloud", "step_grasps", "step_correct", "step_plan"):
        monkeypatch.setattr(gp, name, lambda a, c, *rest: None)

    def chains(a, c):
        sides.append(a.side)
        if a.side == "right" and right_result is not None:
            raise gp.Refused(right_result, code=3)

    monkeypatch.setattr(gp, "step_chains", chains)
    return ctx


def test_auto_falls_back_to_the_left_hand_only_on_no_chain(monkeypatch, capsys):
    sides = []
    _stub_steps(monkeypatch, sides, "NO CHAIN: no candidate gives a valid chain")
    assert gp.main(ARGS + ["--side", "auto"]) == 0
    assert sides == ["right", "left"]
    sides.clear()
    _stub_steps(monkeypatch, sides, "NO CHAIN: no candidate gives a valid chain")
    assert gp.main(ARGS + ["--side", "right"]) == 3  # asked for the right: no fallback
    assert sides == ["right"]
    sides.clear()
    _stub_steps(monkeypatch, sides, "the mask took the desk")  # a refusal before the chains
    assert gp.main(ARGS + ["--side", "auto"]) == 3
    assert sides == ["right"]
    assert "REFUSED" in capsys.readouterr().err
