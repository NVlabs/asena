"""grasp_plan.own_halo (a can of chips): the stereo's returns on a shiny
round can land a few centimetres beside its colour mask and were clustered as a THING STANDING
BESIDE IT — every pinch of the can then "hit a neighbour" and the planner offered nothing. A
cluster whose points lie mostly inside the object's own grown footprint, and no higher than its
top, is the object, not a neighbour."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_real/grasp"))
import grasp_plan as gp  # noqa: E402

CAN = {"base_centre": np.array([0.55, -0.18, 0.16]), "extents": np.array([0.064, 0.049, 0.113]),
       "height_m": 0.113}


def _cluster(cx, cy, dz, n=200, spread=0.015):
    rng = np.random.default_rng(1)
    return np.column_stack([rng.normal(cx, spread, n), rng.normal(cy, spread, n),
                            CAN["base_centre"][2] + rng.uniform(0.0, dz, n)])


def test_the_objects_own_returns_beside_its_mask_are_not_a_neighbour():
    halo = _cluster(0.58, -0.21, 0.11)  # 4 cm off the can's axis, as tall as the can
    box = _cluster(0.85, -0.20, 0.05)  # a real thing 30 cm behind it
    keep, dropped = gp.own_halo([halo, box], CAN)
    assert dropped == 1 and len(keep) == 1 and keep[0] is box


def test_something_taller_than_the_object_at_its_place_is_a_neighbour():
    tall = _cluster(0.56, -0.19, 0.30)  # most of it above the can's top
    keep, dropped = gp.own_halo([tall], CAN)
    assert dropped == 0 and len(keep) == 1


def test_a_thing_just_outside_the_grown_footprint_is_kept():
    beside = _cluster(0.55 + 0.032 + 0.04 + 0.03, -0.18, 0.05, spread=0.004)
    keep, dropped = gp.own_halo([beside], CAN)
    assert dropped == 0 and len(keep) == 1


def test_empty_clusters_are_ignored():
    keep, dropped = gp.own_halo([np.zeros((0, 3))], CAN)
    assert keep == [] and dropped == 0
