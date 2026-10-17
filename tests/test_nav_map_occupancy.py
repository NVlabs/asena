"""asena.nav.map.occupancy — grid, distance field, and the unknown state.

The unknown cases carry the weight. A point cloud cannot express "I could not
see there", so the corridor checker had to treat unseen space as free — which is
fail-open on a sensor that is blind above ~7 deg and behind every surface. These
pin that the grid distinguishes the three states and that a caller cannot
accidentally read shadow as clear.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.map.occupancy import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    build_occupancy,
    check_path,
)


def _wall(x: float, y0: float = -1.5, y1: float = 1.5, n: int = 400):
    """A vertical slab of returns at distance x."""
    return np.stack([np.full(n, x), np.linspace(y0, y1, n)], axis=1)


def test_free_before_the_wall_and_shadow_behind_it():
    g = build_occupancy(_wall(2.0))
    assert g.state_at([[1.0, 0.0]])[0] == FREE
    assert g.state_at([[2.0, 0.0]])[0] == OCCUPIED
    # Behind the wall the sensor saw nothing — that is shadow, not free space.
    assert g.state_at([[3.0, 0.0]])[0] == UNKNOWN


def test_bearings_with_no_return_are_free_not_unknown():
    """Nothing blocked the beam, so the lane is genuinely observed as clear."""
    g = build_occupancy(_wall(2.0))
    assert g.state_at([[0.0, 2.5]])[0] == FREE     # 90 deg off the wall
    assert g.state_at([[-2.5, 0.0]])[0] == FREE    # behind the robot


def test_clearance_is_a_distance_not_a_verdict():
    g = build_occupancy(_wall(2.0))
    assert g.clearance([[1.0, 0.0]])[0] == pytest.approx(1.0, abs=0.08)
    assert g.clearance([[1.5, 0.0]])[0] == pytest.approx(0.5, abs=0.08)
    assert g.clearance([[2.0, 0.0]])[0] < 0.08


def test_outside_the_window_is_zero_clearance_not_infinite():
    """Leaving the map is not evidence of free space.

    Returning inf here would make `clearance >= radius` read "off the edge" as
    "safe", which is the most dangerous possible default.
    """
    g = build_occupancy(_wall(2.0), half=3.5)
    assert g.clearance([[9.0, 0.0]])[0] == 0.0
    assert g.state_at([[9.0, 0.0]])[0] == UNKNOWN


def test_empty_cloud_is_clear_but_finite():
    g = build_occupancy(np.empty((0, 2)))
    c = g.clearance([[1.0, 0.0]])[0]
    assert math.isfinite(c) and c > 100.0


def test_path_into_a_wall_truncates_at_the_right_waypoint():
    g = build_occupancy(_wall(2.0))
    poses = [(0.5, 0.0), (1.0, 0.0), (1.5, 0.0), (2.5, 0.0)]
    v = check_path(g, poses, agent_radius=0.35)
    assert not v.all_clear
    # 1.5 m is 0.5 m clear; the step to 2.5 crosses the wall.
    assert v.safe_prefix_len == 3
    assert v.first_block_index == 3
    assert v.first_block_xy[0] == pytest.approx(1.65, abs=0.15)


def test_densification_catches_a_wall_between_two_waypoints():
    """Both endpoints clear, the segment is not.

    The corridor test got this free from point-to-segment distance. A grid
    lookup has to walk the segment, and forgetting to is exactly the bug that
    would let a chunk step straight through a table.
    """
    g = build_occupancy(_wall(2.0, y0=-0.4, y1=0.4))
    # 1.5 m and 2.6 m are both outside the slab; the straight line is not.
    v = check_path(g, [(1.5, 0.0), (2.6, 0.0)], agent_radius=0.20)
    assert not v.all_clear and v.safe_prefix_len == 1


def test_unknown_blocks_by_default_and_is_reported_as_such():
    g = build_occupancy(_wall(2.0))
    v = check_path(g, [(1.0, 0.0), (3.0, 0.0)], agent_radius=0.20)
    assert not v.all_clear
    assert v.blocked_by_unknown or v.first_block_index == 1

    # And the caller can opt out knowingly — but must SAY so.
    v2 = check_path(g, [(0.5, 2.5)], agent_radius=0.20,
                    unknown_is_blocked=False)
    assert v2.all_clear


def test_clearance_margin_survives_into_the_verdict():
    """The number a repair step descends, and an operator reads."""
    g = build_occupancy(_wall(3.0))
    v = check_path(g, [(0.5, 0.0), (1.0, 0.0)], agent_radius=0.35)
    assert v.all_clear
    assert v.min_clearance_m > 1.5
    assert len(v.clearance_m) == 2
    assert v.to_dict()["min_clearance_m"] == pytest.approx(v.min_clearance_m,
                                                           abs=1e-3)


def test_radius_is_not_baked_into_the_grid():
    """One grid, many footprints — inflation at query time, not build time.

    Dilating at build time would discard the margin a repair needs and force a
    rebuild whenever the radius changes.
    """
    g = build_occupancy(_wall(1.0))
    poses = [(0.55, 0.0)]
    assert check_path(g, poses, agent_radius=0.30).all_clear
    assert not check_path(g, poses, agent_radius=0.60).all_clear


def test_distance_transform_is_exact():
    """Against brute force, because 'approximately correct' clearance is a
    safety margin that is quietly wrong."""
    from asena.nav.map.occupancy import _edt
    occ = np.zeros((40, 40), bool)
    occ[7, 9] = True
    occ[30, 25] = True
    got = _edt(occ, 0.05)
    ii, jj = np.mgrid[0:40, 0:40]
    want = np.minimum(np.hypot(ii - 7, jj - 9),
                      np.hypot(ii - 30, jj - 25)) * 0.05
    assert np.abs(got - want).max() < 1e-6


def test_grid_build_fits_the_inline_budget():
    """~20 ms is the whole in-line budget at the facade seam, and the Thor's
    cores are ~3x slower than a dev machine — so this has headroom or it does
    not belong on the request path. A pure-Python lower envelope measured 85 ms
    here, which is how this test came to exist.
    """
    import time
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(-3.4, 3.4, 2000),
                    rng.uniform(-3.4, 3.4, 2000)], 1)
    build_occupancy(pts)                     # warm
    t = time.perf_counter()
    build_occupancy(pts)
    ms = (time.perf_counter() - t) * 1e3
    assert ms < 40.0, f"grid build {ms:.0f} ms — too slow for the seam"


# --------------------------------------------------------------------------- #
# the distance transform is the whole cost of a grid, so it is lazy
# --------------------------------------------------------------------------- #
def test_the_distance_field_is_not_computed_until_it_is_read():
    """Measured on the Thor: _edt is 16.9 ms of a 19.2 ms grid build at 3.5 m,
    and 55 ms at 6 m. The live publish path builds a grid every tick and reads
    only `state` — it was computing a 43 ms distance field and discarding it,
    which is most of why the 10 Hz loop ran at 5.8.
    """
    from asena.nav.map import occupancy as O

    calls = []
    real = O._edt

    def counting(occ, res):
        calls.append(1)
        return real(occ, res)

    O._edt = counting
    try:
        g = O.build_occupancy(_wall(1.0), res=0.05, half=3.5)
        assert calls == [], "building a grid computed the distance transform"
        _ = g.state.sum()                     # the publish path's usage
        assert calls == [], "reading state computed the distance transform"
        _ = g.dist                            # the checker's usage
        assert len(calls) == 1, "dist did not compute on first access"
        _ = g.dist
        assert len(calls) == 1, "dist recomputed instead of caching"
    finally:
        O._edt = real


def test_the_lazy_distance_field_is_the_same_one():
    """Laziness must not change a single number: check_path and A* both read
    `dist`, and a subtly different field is a subtly different verdict."""
    from asena.nav.map.occupancy import OCCUPIED, _edt, build_occupancy

    g = build_occupancy(_wall(1.2), res=0.05, half=3.5)
    np.testing.assert_array_equal(g.dist, _edt(g.state == OCCUPIED, g.res))


def test_a_grid_stays_frozen():
    """It is passed around and compared against; a mutable map is a fine way to
    desynchronise a verdict from the field it was made on."""
    import dataclasses

    from asena.nav.map.occupancy import build_occupancy

    g = build_occupancy(_wall(1.0), res=0.05, half=3.5)
    _ = g.dist                                # caching must not unfreeze it
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.res = 0.1


@pytest.mark.xfail(reason="KNOWN, measured: an unsampled bearing bin "
                          "is read as evidence of clear space. Fixing it needs "
                          "the beam pattern; two attempts were worse than the "
                          "bug (see occupancy.py and G1_PLANNER.md 6a). The "
                          "sensor stays at 10 Hz, where bins hold ~13 returns.",
                   strict=True)
def test_a_sparse_sweep_does_not_carve_the_world_free():
    """Raising the sensor rate to 50 Hz emptied the map: mean 470 obstacles at
    10 Hz, mean 46 (min 0) at 50 Hz, same scene, same throughput.

    Free space is carved from a 720-bin polar shadow map, and an empty bin has
    horizon inf — so every cell on that bearing is declared FREE and the
    terrain map clears remembered obstacles as contradicted. A sweep with a
    fifth of the points does not merely add less; it actively erases.

    This pins the mechanism rather than the fix: FREE cells must not outgrow
    the evidence by an order of magnitude when the sweep thins out.
    """
    from asena.nav.map.occupancy import FREE, build_occupancy

    # A ROOM, not a wall: returns spread over every bearing. A wall occupies a
    # narrow arc, so subsampling it still populates those bins and the bug does
    # not appear — the first version of this test passed while the map was
    # emptying on the robot.
    rng = np.random.default_rng(0)
    th = rng.uniform(-np.pi, np.pi, 9700)
    r = rng.uniform(2.0, 3.2, 9700)
    dense = np.stack([r * np.cos(th), r * np.sin(th)], -1).astype(np.float32)
    sparse = dense[::5]                       # same geometry, a fifth of the points
    gd = build_occupancy(dense, res=0.05, half=3.5)
    gs = build_occupancy(sparse, res=0.05, half=3.5)

    free_d = int((gd.state == FREE).sum())
    free_s = int((gs.state == FREE).sum())
    # Documented behaviour, asserted so a fix is visible as a change here:
    # thinning the sweep must not INCREASE the free area (it only ever should
    # shrink or hold, since fewer returns is less evidence, not more).
    assert free_s <= free_d * 1.10, (
        f"a 5x sparser sweep carved {free_s} free cells vs {free_d} dense — "
        f"missing returns are being read as evidence of clear space")


# --------------------------------------------------------------------------- #
# the distance transform's binary first pass
# --------------------------------------------------------------------------- #
def _general_envelope_pass1(occ, big):
    """Pass 1 via the GENERAL lower envelope — what _edt used to do.

    Kept as the reference so the fast path can never drift from it. This is the
    field every clearance number is measured from, so the bar is np.array_equal,
    not a tolerance.
    """
    from asena.nav.map.occupancy import _dt2_axis
    return _dt2_axis(np.where(occ, 0.0, big), axis=0)


@pytest.mark.parametrize("shape", [(2, 2), (5, 5), (7, 13), (13, 7), (140, 140)])
def test_binary_pass1_matches_the_general_envelope(shape):
    from asena.nav.map.occupancy import _dt2_binary_axis0
    rng = np.random.default_rng(0)
    n, m = shape
    cases = {
        "empty": np.zeros(shape, bool),
        "full": np.ones(shape, bool),
        "corner": np.zeros(shape, bool),
        "far corner": np.zeros(shape, bool),
        "first column": np.zeros(shape, bool),
        "first row": np.zeros(shape, bool),
        "one empty column": np.zeros(shape, bool),
    }
    cases["corner"][0, 0] = True
    cases["far corner"][-1, -1] = True
    cases["first column"][:, 0] = True
    cases["first row"][0, :] = True
    cases["one empty column"][n // 2, :] = True
    cases["one empty column"][:, m // 2] = False
    for dens in (0.001, 0.02, 0.3, 0.9):
        cases[f"random {dens}"] = rng.random(shape) < dens

    for name, occ in cases.items():
        big = float(occ.size) ** 2
        want = _general_envelope_pass1(occ, big)
        got = _dt2_binary_axis0(occ, big)
        assert np.array_equal(want, got), f"{shape} {name}: pass 1 diverged"


def test_edt_is_unchanged_by_the_fast_pass1():
    """End to end, on grids build_occupancy actually produces."""
    from asena.nav.map.occupancy import _dt2_axis, _edt
    rng = np.random.default_rng(1)
    for _ in range(12):
        npts = int(rng.integers(1, 3000))
        pts = rng.uniform(-3.4, 3.4, (npts, 2)).astype(np.float32)
        occ = build_occupancy(pts, res=0.05, half=3.5).state == OCCUPIED
        if not occ.any():
            continue
        big = float(occ.size) ** 2
        d2 = _dt2_axis(np.where(occ, 0.0, big), axis=0)
        want = (np.sqrt(_dt2_axis(d2, axis=1)) * 0.05).astype(np.float32)
        assert np.array_equal(want, _edt(occ, 0.05)), "the EDT moved"
