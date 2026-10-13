"""Robot extent constants (capra/nav/footprint.py).

These are safety numbers, so the tests assert the PROPERTIES that make them
safe rather than the values themselves — a future measurement should be free to
move them, but not to reintroduce the failure each one encodes.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from capra.nav.map.footprint import (
    AGENT_RADIUS_M,
    SELF_RADIUS_M,
    annulus_m,
    signed_clearance,
)


def test_agent_radius_covers_the_measured_body():
    """URDF: shoulders at +/-0.147 m (origins), ~0.21 m of true
    half-width once shell thickness is added; legs reach 0.294 m at full
    stride. The old 0.18 m was a 0.36 m disk for a robot 0.42 m wide — the
    checker was clearing paths for something half the robot's size."""
    assert AGENT_RADIUS_M >= 0.21, "narrower than the shoulders"
    assert AGENT_RADIUS_M > 0.18, "0.18 is the inherited Habitat radius"


def test_agent_radius_still_fits_through_a_doorway():
    """The constraint at the other end. Standard openings are 0.76-0.81 m; a
    radius that needs more than that makes the robot unable to leave a room,
    which is how the 'agent_radius >= self_radius' idea died."""
    assert 2 * AGENT_RADIUS_M < 0.76, "would not fit the narrowest standard door"


def test_self_radius_covers_the_body_but_does_not_delete_the_room():
    """URDF puts the body at 0.40 m nominal, 0.53 m only with arms straight
    out — which SONIC prevents by pinning the upper body. Raising this to
    0.70 m (once proposed, from near-field returns that were actually the test
    stand and a bystander) would delete real obstacles out to 0.70 m."""
    assert SELF_RADIUS_M >= 0.40, "would map the robot's own body as obstacle"
    assert SELF_RADIUS_M <= 0.55, "would delete genuine nearby obstacles"


def test_the_annulus_exists_and_is_bounded():
    """Blind in-sweep, covered by map memory. Not a bug — but it must stay
    small enough that memory can plausibly cover it during an approach."""
    assert annulus_m() > 0.0
    assert annulus_m() < 0.25


def test_agent_radius_is_not_required_to_exceed_self_radius():
    """Guard against reintroducing the rejected invariant: it would demand
    ~1.0 m of clearance and no doorway would pass."""
    assert AGENT_RADIUS_M < SELF_RADIUS_M


def test_signed_clearance_is_margin_beyond_the_body():
    edt = np.array([0.0, AGENT_RADIUS_M, 1.0])
    out = signed_clearance(edt)
    assert out[0] == pytest.approx(-AGENT_RADIUS_M)   # body already intersecting
    assert out[1] == pytest.approx(0.0)               # exactly touching
    assert out[2] == pytest.approx(1.0 - AGENT_RADIUS_M)


# --------------------------------------------------------------------------- #
# the consolidation itself
# --------------------------------------------------------------------------- #
def test_every_consumer_defaults_to_the_shared_constant():
    """The bug this module exists to prevent: four files, three values, one of
    them inherited from a different robot."""
    from capra.nav.map.occupancy import check_path
    from capra.nav.planner.feasibility import check_trajectory
    from capra.nav.planner.repair import repair_trajectory

    for fn in (check_path, repair_trajectory, check_trajectory):
        sig = inspect.signature(fn)
        if "agent_radius" not in sig.parameters:
            continue
        got = sig.parameters["agent_radius"].default
        assert got == AGENT_RADIUS_M, f"{fn.__name__} defaults to {got}"


def test_obstacle_params_uses_the_shared_self_radius():
    from capra.nav.map.lidar_obstacles import ObstacleParams
    assert ObstacleParams().self_radius == SELF_RADIUS_M
