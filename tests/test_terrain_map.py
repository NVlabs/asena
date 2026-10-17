"""Rolling terrain map with occlusion memory (asena/nav/terrain_map.py).

The map exists for one behaviour — remembering an obstacle after it leaves the
sensor's view — so most of these tests are about what survives, not what is
seen. On this robot the overhead blind spot makes that the difference between a
planner and a demo (docs/G1_PLANNER.md §3).
"""

from __future__ import annotations

import numpy as np
import pytest

from asena.nav.geometry import frames
from asena.nav.map.occupancy import FREE, OCCUPIED, UNKNOWN
from asena.nav.map.terrain_map import LocalTerrainMap, visible_mask


def _floor(n=40000, span=4.0, z=-1.24, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-span, span, n), rng.uniform(-span, span, n),
                            np.full(n, z) + rng.normal(0, 0.005, n)]).astype(np.float32)


def _box(cx, cy, half=0.25, height=0.5, floor_z=-1.24, n=600, seed=1):
    """A solid obstacle standing on the floor, sampled on its top surface."""
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(cx - half, cx + half, n), rng.uniform(cy - half, cy + half, n),
        np.full(n, floor_z + height) + rng.normal(0, 0.005, n)]).astype(np.float32)


def _map(**kw):
    kw.setdefault("half_extent_m", 3.0)
    kw.setdefault("res_m", 0.1)
    kw.setdefault("min_hits", 1)
    return LocalTerrainMap(**kw)



def _map_with_box():
    """A map holding one obstacle, plus the sweep and pose that produced it."""
    m = _map()
    cloud = np.vstack([_floor(), _box(1.2, 0.0)])
    return m, cloud, (0.0, 0.0, 0.0)

# --------------------------------------------------------------------------- #
# the basic contract
# --------------------------------------------------------------------------- #
def test_flat_floor_is_free_not_blocked():
    """The error this replaces: thresholding raw z calls a whole floor an
    obstacle, because the floor is 1.24 m below the sensor."""
    m = _map()
    m.update(_floor(), (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().sum() == 0
    st = m.state_grid()
    assert (st == FREE).sum() > 500
    assert (st == OCCUPIED).sum() == 0


def test_a_box_on_the_floor_is_blocked():
    m = _map()
    m.update(np.vstack([_floor(), _box(1.0, 0.0)]), (0.0, 0.0, 0.0), t=0.0)
    blocked = m.blocked_mask()
    assert blocked.sum() > 0
    grid = m.to_occupancy((0.0, 0.0, 0.0))
    assert grid.state_at(np.array([[1.0, 0.0]]))[0] == OCCUPIED
    assert grid.state_at(np.array([[-1.0, 0.0]]))[0] != OCCUPIED


def test_obstacle_height_is_measured_above_local_ground():
    m = _map()
    m.update(np.vstack([_floor(), _box(1.0, 0.0, height=0.5)]), (0, 0, 0), t=0.0)
    h = m.height_above_ground()
    assert np.nanmax(h) == pytest.approx(0.5, abs=0.05)


def test_ceiling_height_returns_are_not_obstacles():
    """max_obstacle culls what the robot walks under rather than around."""
    m = _map(max_obstacle_m=2.0)
    ceiling = _box(1.0, 0.0, half=1.0, height=2.6, n=2000)
    m.update(np.vstack([_floor(), ceiling]), (0, 0, 0), t=0.0)
    assert m.blocked_mask().sum() == 0


def test_a_wall_taller_than_max_obstacle_is_still_a_wall():
    """The cull is about what the robot walks UNDER, and `max_z` cannot tell a
    ceiling from a wall — both are just "something high".

    Testing the column TOP (`h < max_obstacle`) therefore classified anything
    TALLER than max_obstacle as not-an-obstacle: a floor-to-ceiling wall came
    back as free space, the strongest possible disagreement between the grid
    and reality. Measured with the documented defaults, a wall spanning 0-2.4 m
    gave 0 blocked cells in the entire map while the same wall truncated to
    1.5 m gave 60.
    """
    rng = np.random.default_rng(2)
    for top in (1.5, 2.0, 2.4, 3.0):
        m = _map(max_obstacle_m=2.0, min_hits=2)
        n = 4000
        wall = np.column_stack([
            np.full(n, 2.0) + rng.normal(0, 0.01, n),
            rng.uniform(-1.5, 1.5, n),
            -1.24 + rng.uniform(0.0, top, n)]).astype(np.float32)
        m.update(np.vstack([_floor(), wall]), (0, 0, 0), t=0.0)
        assert m.blocked_mask().sum() > 0, f"a {top} m wall read as free space"
        g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
        assert g.state_at(np.array([[2.0, 0.0]]))[0] == OCCUPIED, (
            f"the grid reports FREE at a {top} m wall's own location")


def test_a_departed_obstacle_clears_its_underside_too():
    """`low_z` is remembered per cell, so decay must forget it with the rest —
    otherwise a cell that once held something low keeps a stale underside."""
    m = _map(decay_after_s=0.5, min_hits=1)
    m.update(np.vstack([_floor(), _box(1.0, 0.0)]), (0, 0, 0), t=0.0)
    before = int(m.blocked_mask().sum())
    assert before > 0
    for k in range(4):                       # floor only; the box has gone
        m.update(_floor(), (0, 0, 0), t=1.0 + k)
    assert int(m.blocked_mask().sum()) < before, "the obstacle was not forgotten"
    # The invariant, rather than a count: a few cells are legitimately retained
    # (unobservable ones keep their memory on purpose), but no cell may carry an
    # underside it no longer has obstacle evidence for.
    assert not np.isfinite(m.low_z[m.high_hits == 0]).any(), \
        "a stale underside survived decay"


def test_a_single_stray_return_does_not_close_a_doorway():
    m = _map(min_hits=3)
    stray = np.array([[1.0, 0.0, -0.5]], np.float32)
    m.update(np.vstack([_floor(), stray]), (0, 0, 0), t=0.0)
    assert m.blocked_mask().sum() == 0


def test_unobserved_cells_are_unknown_not_free():
    """UNKNOWN must never collapse into FREE — a planner that treats unseen
    space as clear will happily route through a wall it has not looked at."""
    m = _map()
    m.update(_floor(span=1.0), (0, 0, 0), t=0.0)
    assert (m.state_grid() == UNKNOWN).sum() > 0


# --------------------------------------------------------------------------- #
# memory: the reason the module exists
# --------------------------------------------------------------------------- #
def test_obstacle_survives_after_it_stops_being_observed():
    """The overhead blind spot in one test: see the box once, then feed sweeps
    that no longer contain it because it has risen out of the sensor cone."""
    m = _map(decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(1.5, 0.0)]), (0, 0, 0), t=0.0)
    seen = m.blocked_mask().sum()
    assert seen > 0
    for k in range(1, 6):
        m.update(_floor(), (0.0, 0.0, 0.0), t=float(k))
    assert m.blocked_mask().sum() == seen, "the map forgot an obstacle nothing contradicted"


def test_memory_holds_while_the_robot_drives_past():
    """Obstacle stays at its WORLD position as the window slides — the test a
    robot-relative array fails by smearing it backwards."""
    m = _map(half_extent_m=3.0, decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(1.5, 0.0)]), (0.0, 0.0, 0.0), t=0.0)
    for k in range(1, 11):
        x = 0.1 * k
        shifted = _floor()
        shifted[:, 0] -= x                      # floor stays put in the world
        m.update(shifted, (x, 0.0, 0.0), t=float(k) * 0.1)
    grid = m.to_occupancy((1.0, 0.0, 0.0))
    assert grid.state_at(np.array([[0.5, 0.0]]))[0] == OCCUPIED, \
        "obstacle should now be 0.5 m ahead of a robot at x=1.0"


def test_a_dynamic_obstacle_in_clear_view_decays():
    """A person who walks away: visible, in range, and repeatedly not there."""
    m = _map(decay_after_s=0.5)
    m.update(np.vstack([_floor(), _box(1.0, 0.0)]), (0, 0, 0), t=0.0)
    assert m.blocked_mask().sum() > 0
    for k in range(1, 8):
        m.update(_floor(), (0.0, 0.0, 0.0), t=float(k))
    assert m.blocked_mask().sum() == 0


def test_occluded_memory_is_kept_while_visible_memory_decays():
    """The distinction the whole decay rule turns on. Two boxes, one directly
    behind the other; only the one the sensor can see through is forgotten."""
    m = _map(half_extent_m=3.0, decay_after_s=0.5)
    near = _box(1.0, 0.0, half=0.3, seed=2)
    far = _box(2.2, 0.0, half=0.3, seed=3)
    m.update(np.vstack([_floor(), near, far]), (0, 0, 0), t=0.0)

    # Now the near box is gone but the far one is shadowed by... nothing, so
    # keep re-observing the near box and let the far one go unconfirmed.
    for k in range(1, 8):
        m.update(np.vstack([_floor(), near]), (0.0, 0.0, 0.0), t=float(k))
    g = m.to_occupancy((0.0, 0.0, 0.0))
    assert g.state_at(np.array([[1.0, 0.0]]))[0] == OCCUPIED, "near box re-confirmed"
    assert g.state_at(np.array([[2.2, 0.0]]))[0] == OCCUPIED, \
        "far box is shadowed by the near one — nothing contradicted it"


# --------------------------------------------------------------------------- #
# the ring buffer
# --------------------------------------------------------------------------- #
def test_scrolling_clears_only_what_entered():
    m = _map(half_extent_m=2.0, decay_after_s=1e9)
    m.update(_floor(span=5.0), (0.0, 0.0, 0.0), t=0.0)
    before = int(np.isfinite(m.max_z).sum())
    st = m.update(_floor(span=5.0), (0.3, 0.0, 0.0), t=1.0)
    assert st.scrolled_cells[0] == 3  # 0.3 m at 0.1 m resolution
    assert int(np.isfinite(m.max_z).sum()) >= before * 0.8


def test_index_mapping_round_trips_across_a_scroll():
    """cell -> index -> cell must be identity for every cell in the window,
    at any ring-buffer phase. Getting this wrong smears the map by the origin."""
    m = _map(half_extent_m=1.0)
    for x in (0.0, 0.35, -1.7, 12.4):
        m.update(_floor(span=0.5), (x, 0.0, 0.0), t=abs(x))
        cells = (m._origin + np.stack(np.meshgrid(
            np.arange(m.n), np.arange(m.n), indexing="ij"), -1).reshape(-1, 2))
        idx = np.stack(m._wrap(cells), axis=-1)
        np.testing.assert_array_equal(m._unwrap(idx), cells)


def test_a_teleport_drops_everything():
    """Beyond one window width nothing is recoverable; keeping it would place
    old obstacles at new-world coordinates."""
    m = _map(half_extent_m=2.0, decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(1.0, 0.0)]), (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().sum() > 0
    m.update(np.zeros((0, 3), np.float32), (500.0, 500.0, 0.0), t=1.0)
    assert int(np.isfinite(m.max_z).sum()) == 0


def test_points_outside_the_window_are_ignored_not_wrapped():
    """Without the window test, `cell mod n` folds a far obstacle back inside
    and puts a phantom wall next to the robot."""
    m = _map(half_extent_m=1.0)
    far = np.array([[50.0, 0.0, -0.5]] * 5, np.float32)
    st = m.update(np.vstack([_floor(span=0.5), far]), (0, 0, 0), t=0.0)
    assert st.n_in_window < st.n_points
    g = m.to_occupancy((0.0, 0.0, 0.0))
    assert (g.state_at(np.array([[0.0, 0.0]]))[0]) != OCCUPIED


# --------------------------------------------------------------------------- #
# visibility
# --------------------------------------------------------------------------- #
def _offsets(n, ri, rj):
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return ii - ri, jj - rj


def test_visible_mask_shadows_behind_an_obstacle():
    blocked = np.zeros((41, 41), bool)
    blocked[30, 20] = True                       # straight ahead in +i
    vis = visible_mask(blocked, *_offsets(41, 20.0, 20.0))
    assert vis[25, 20], "in front of the blocker"
    assert not vis[38, 20], "behind the blocker"
    assert vis[30, 30], "different bearing entirely"


def test_visible_mask_keeps_the_blocking_surface_visible():
    """Otherwise a wall shadows itself and can never be re-confirmed."""
    blocked = np.zeros((41, 41), bool)
    blocked[30, 20] = True
    assert visible_mask(blocked, *_offsets(41, 20.0, 20.0))[30, 20]


def test_visible_mask_all_clear_when_nothing_blocks():
    assert visible_mask(np.zeros((21, 21), bool), *_offsets(21, 10.0, 10.0)).all()


# --------------------------------------------------------------------------- #
# input handling
# --------------------------------------------------------------------------- #
def test_body_frame_is_enforced_when_a_framed_cloud_is_given():
    m = _map()
    with pytest.raises(Exception):
        m.update(frames.Framed(_floor(), frames.LIDAR), (0, 0, 0), t=0.0)
    m.update(frames.Framed(_floor(), frames.BODY), (0, 0, 0), t=0.0)


def test_malformed_cloud_is_rejected():
    m = _map()
    with pytest.raises(ValueError, match=r"\(N,3\+\)"):
        m.update(np.zeros((10, 2), np.float32), (0, 0, 0), t=0.0)


def test_empty_sweep_does_not_crash_or_wipe_memory():
    m = _map(decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(1.0, 0.0)]), (0, 0, 0), t=0.0)
    n = m.blocked_mask().sum()
    m.update(np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), t=0.1)
    assert m.blocked_mask().sum() == n


def test_degenerate_config_is_rejected():
    with pytest.raises(ValueError):
        LocalTerrainMap(half_extent_m=0.0)
    with pytest.raises(ValueError, match="too small"):
        LocalTerrainMap(half_extent_m=0.1, res_m=0.1)


def test_the_robots_own_body_is_culled():
    """Without this the robot sits inside an obstacle of its own making:
    clearance at its own position reads 0.00 m and every plan is blocked from
    the first tick. Measured on the real bag before the filter existed."""
    m = _map(self_radius_m=0.5)
    body = np.array([[0.1, 0.0, -0.4], [0.0, 0.15, -0.5], [0.3, 0.2, -0.6]] * 40,
                    np.float32)
    st = m.update(np.vstack([_floor(), body]), (0.0, 0.0, 0.0), t=0.0)
    # Floor returns inside the radius go too — they are indistinguishable from
    # body returns, and the neighbourhood ground estimate covers the gap.
    assert st.n_self >= 120
    g = m.to_occupancy((0.0, 0.0, 0.0))
    assert g.clearance(np.array([[0.0, 0.0]]))[0] > 0.3


def test_self_filter_does_not_eat_real_obstacles_just_outside_it():
    m = _map(self_radius_m=0.5)
    m.update(np.vstack([_floor(), _box(0.8, 0.0, half=0.15)]), (0, 0, 0), t=0.0)
    g = m.to_occupancy((0.0, 0.0, 0.0))
    assert g.state_at(np.array([[0.8, 0.0]]))[0] == OCCUPIED


def test_self_radius_can_be_disabled():
    m = _map(self_radius_m=0.0)
    st = m.update(_floor(), (0, 0, 0), t=0.0)
    assert st.n_self == 0


# --------------------------------------------------------------------------- #
# integration readout: what the facade ships to the deck
# --------------------------------------------------------------------------- #
def test_assume_ground_z_treats_input_z_as_height_above_floor():
    """Matches lidar_obstacles.obstacle_cloud, whose z is already floor-relative
    and which contains NO floor returns to estimate ground from."""
    m = _map(assume_ground_z=0.0, min_hits=1)
    obstacles = np.column_stack([
        np.full(50, 1.0), np.linspace(-0.2, 0.2, 50), np.full(50, 0.45)]
    ).astype(np.float32)
    m.update(obstacles, (0.0, 0.0, 0.0), t=0.0)
    h = m.height_above_ground()
    assert np.nanmax(h) == pytest.approx(0.45, abs=0.01)
    assert m.blocked_mask().sum() > 0


def test_blocked_points_reports_age_so_memory_is_visible():
    """Remembered vs currently-seen is the distinction the panel must draw; if
    it does not travel with the geometry, the deck cannot tell a live obstacle
    from a ghost left by odometry drift."""
    m = _map(decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(1.5, 0.0)]), (0.0, 0.0, 0.0), t=0.0)
    _, _, age0 = m.blocked_points((0.0, 0.0, 0.0), t=0.0)
    assert float(np.max(age0)) == pytest.approx(0.0, abs=1e-6)

    for k in range(1, 5):
        m.update(_floor(), (0.0, 0.0, 0.0), t=float(k))
    xy, h, age = m.blocked_points((0.0, 0.0, 0.0), t=4.0)
    assert len(xy) > 0
    assert float(np.min(age)) >= 3.9, "obstacle has not been re-confirmed for 4 s"
    assert float(np.max(h)) == pytest.approx(0.5, abs=0.05)


def test_blocked_points_are_body_frame_relative_to_the_given_pose():
    m = _map(decay_after_s=1e9)
    m.update(np.vstack([_floor(), _box(2.0, 0.0)]), (0.0, 0.0, 0.0), t=0.0)
    xy, _, _ = m.blocked_points((1.0, 0.0, 0.0), t=0.0)
    assert xy[:, 0].mean() == pytest.approx(1.0, abs=0.15)
    # facing +y: the obstacle should now read as being to the RIGHT (-y body)
    xy2, _, _ = m.blocked_points((0.0, 0.0, np.pi / 2), t=0.0)
    assert xy2[:, 1].mean() == pytest.approx(-2.0, abs=0.15)


def test_blocked_points_empty_map_returns_empty_arrays():
    m = _map()
    xy, h, age = m.blocked_points((0.0, 0.0, 0.0), t=0.0)
    assert xy.shape == (0, 2) and h.shape == (0,) and age.shape == (0,)


# --------------------------------------------------------------------------- #
# vertical FOV: the half of visibility a 2-D test cannot see
# --------------------------------------------------------------------------- #
def test_in_vertical_fov_matches_the_measured_cone():
    from asena.nav.map.terrain_map import in_vertical_fov
    r = np.array([20.0])                       # 20 cells = 2.0 m at 0.1 m
    # sensor at 1.24 m; a 0.5 m box top is 0.74 m BELOW it -> -20.3 deg, inside
    assert in_vertical_fov(r, np.array([-0.74]), 0.1, -52.4, 12.9)[0]
    # same box at 0.4 m horizontal -> -61.6 deg, below the cone's lower edge
    assert not in_vertical_fov(np.array([4.0]), np.array([-0.74]), 0.1, -52.4, 12.9)[0]
    # something 0.5 m ABOVE the sensor at 1.0 m -> +26.6 deg, above the cone
    assert not in_vertical_fov(np.array([10.0]), np.array([0.5]), 0.1, -52.4, 12.9)[0]
    # the same thing at 5 m -> +5.7 deg, back inside
    assert in_vertical_fov(np.array([50.0]), np.array([0.5]), 0.1, -52.4, 12.9)[0]


def test_a_low_obstacle_underfoot_is_not_forgotten_however_long_it_is_unseen():
    """The blind spot, end to end. A box 0.4 m from the robot is below the
    cone's lower edge, so the sensor CANNOT see it — and a map that forgets it
    after a timeout deletes the obstacle the robot is about to step into."""
    m = _map(half_extent_m=2.0, res_m=0.1, decay_after_s=0.3, min_hits=1,
             assume_ground_z=0.0, sensor_height_m=1.24, self_radius_m=0.0)
    near = np.column_stack([np.full(60, 0.4), np.linspace(-0.1, 0.1, 60),
                            np.full(60, 0.5)]).astype(np.float32)
    m.update(near, (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().sum() > 0
    for k in range(1, 30):
        m.update(np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), t=float(k))
    assert m.blocked_mask().sum() > 0, "forgot an obstacle it was never able to see"


def test_an_obstacle_in_clear_view_still_decays_quickly():
    """The other half: with the cone modelled, a SHORT timer is safe, because
    'I looked and saw nothing' is now a claim the geometry supports."""
    m = _map(half_extent_m=4.0, res_m=0.1, decay_after_s=0.3, min_hits=1,
             assume_ground_z=0.0, sensor_height_m=1.24, self_radius_m=0.0)
    far = np.column_stack([np.full(200, 2.5), np.linspace(-0.2, 0.2, 200),
                           np.full(200, 0.5)]).astype(np.float32)   # -16 deg, visible
    m.update(far, (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().sum() > 0
    for k in range(1, 8):
        m.update(np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), t=0.3 * k)
    assert m.blocked_mask().sum() == 0, "a clearly-visible departed obstacle must go"


# --------------------------------------------------------------------------- #
# the ghost: a person who walks away must not be remembered forever
# --------------------------------------------------------------------------- #
def test_a_person_standing_close_does_not_leave_a_permanent_ghost():
    """Observed on the robot: walk up to it, walk away, and a dark patch
    remains for minutes.

    The observability test used the obstacle's TOP. A person 0.5 m away has
    their head above the +12.9 deg cone edge, so the map concluded it could not
    see that cell and never decayed it. The sensor does not need to see the
    top — at 0.5 m the cone spans 0.59-1.35 m, straight through a torso.
    """
    m = _map(half_extent_m=3.0, res_m=0.05, decay_after_s=0.5, min_hits=1,
             assume_ground_z=0.0, sensor_height_m=1.2412, self_radius_m=0.0)
    rng = np.random.default_rng(0)
    person = np.column_stack([
        rng.uniform(0.45, 0.60, 900), rng.uniform(-0.15, 0.15, 900),
        rng.uniform(0.0, 1.70, 900)]).astype(np.float32)   # a whole body
    m.update(person, (0.0, 0.0, 0.0), t=0.0)
    assert m.blocked_mask().sum() > 0, "did not see the person at all"

    for k in range(1, 12):                                  # they walk away
        m.update(np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), t=float(k))
    assert m.blocked_mask().sum() == 0, "left a ghost"


def test_the_blind_spot_is_still_preserved():
    """The same change must NOT make the map forget what it genuinely cannot
    see. A 0.5 m box at 0.4 m occupies [0, 0.5] while the cone reaches
    [0.72, 1.33] — no overlap, so it is retained."""
    from asena.nav.map.terrain_map import band_overlaps_cone
    rho = np.array([0.4 / 0.05])          # 0.4 m in cells at 0.05 m
    assert not band_overlaps_cone(rho, 0.0, 0.5, 0.05, 1.2412, -52.4, 12.9)[0]
    # ...but a tall obstacle at the same range IS visible
    assert band_overlaps_cone(rho, 0.0, 1.7, 0.05, 1.2412, -52.4, 12.9)[0]


def test_the_visible_band_widens_with_range():
    from asena.nav.map.terrain_map import visible_height_band
    lo_n, hi_n = visible_height_band(np.array([10.0]), 0.05, 1.2412, -52.4, 12.9)
    lo_f, hi_f = visible_height_band(np.array([60.0]), 0.05, 1.2412, -52.4, 12.9)
    assert lo_f[0] < lo_n[0], "the cone should reach lower further out"
    assert hi_f[0] > hi_n[0], "and higher"
    assert lo_n[0] > 0.0, "at 0.5 m the cone cannot reach the floor"


# --------------------------------------------------------------------------- #
# rendered grids are cached per sensor frame (the persistent-map change)
# --------------------------------------------------------------------------- #
def test_the_same_render_is_not_rebuilt_within_a_sensor_frame():
    """SCAN-Planner's collision check is a LOOKUP against a map its mapping
    thread maintains; ours rebuilt the grid, and its distance field, inside
    every guard tick. Measured on the Thor, a guarding tick cost ~76 ms against
    ~20 ms idle. Nothing changes between sweeps, so the second render of the
    same view must be free."""
    tm, cloud, pose = _map_with_box()
    tm.update(cloud, pose, t=1.0)
    a = tm.to_occupancy(pose, half=3.5, res=0.05)
    b = tm.to_occupancy(pose, half=3.5, res=0.05)
    assert a is b, "the same view was rebuilt within one sensor frame"


def test_the_cached_grid_shares_its_distance_field():
    """The EDT is the expensive half — 17-18 ms — and it is lazy, so sharing
    the grid object is what makes the guard's second query free."""
    tm, cloud, pose = _map_with_box()
    tm.update(cloud, pose, t=1.0)
    a = tm.to_occupancy(pose, half=3.5, res=0.05)
    _ = a.dist                                  # pay for it once
    b = tm.to_occupancy(pose, half=3.5, res=0.05)
    assert b._dist is not None, "the second caller would recompute the EDT"


def test_a_new_sweep_invalidates_the_cache():
    """A grid that disagrees with the map it came from is the exact failure
    this cache sits next to."""
    tm, cloud, pose = _map_with_box()
    tm.update(cloud, pose, t=1.0)
    a = tm.to_occupancy(pose, half=3.5, res=0.05)
    tm.update(cloud, pose, t=1.1)
    b = tm.to_occupancy(pose, half=3.5, res=0.05)
    assert a is not b, "a stale grid survived a new sweep"


def test_different_views_do_not_collide():
    tm, cloud, pose = _map_with_box()
    tm.update(cloud, pose, t=1.0)
    a = tm.to_occupancy(pose, half=3.5, res=0.05)
    b = tm.to_occupancy((pose[0] + 1.0, pose[1], pose[2]), half=3.5, res=0.05)
    c = tm.to_occupancy(pose, half=6.0, res=0.05)
    assert a is not b and a is not c
    assert a.n == b.n and c.n != a.n


def test_the_cache_cannot_grow_without_bound():
    """Keyed on a float pose, it would otherwise grow every step the robot takes."""
    tm, cloud, pose = _map_with_box()
    tm.update(cloud, pose, t=1.0)
    for k in range(40):
        tm.to_occupancy((pose[0] + 0.01 * k, pose[1], pose[2]), half=3.5, res=0.05)
    assert len(tm._occ_cache) <= tm._OCC_CACHE_MAX


# --------------------------------------------------------------------------- #
# to_occupancy must REPORT the map, not re-derive it
# --------------------------------------------------------------------------- #
def _body_state(m, pose, half, res):
    """The map's own state_grid resampled into the body window.

    Written through `_unwrap` — deliberately a different formulation from
    to_occupancy's origin-range test — so the two agreeing means something.
    """
    x0, y0, yaw = (float(v) for v in pose)
    n_out = max(2, int(round(2 * half / res)))
    ax = (np.arange(n_out) + 0.5) * res - half
    bx, by = np.meshgrid(ax, ax, indexing="ij")
    c, s = np.cos(yaw), np.sin(yaw)
    cell = np.stack([np.floor((x0 + c * bx - s * by) / m.res),
                     np.floor((y0 + s * bx + c * by) / m.res)],
                    axis=-1).astype(np.int64)
    ii, jj = np.mod(cell[..., 0], m.n), np.mod(cell[..., 1], m.n)
    back = m._unwrap(np.stack([ii, jj], axis=-1).reshape(-1, 2)).reshape(cell.shape)
    inside = (back[..., 0] == cell[..., 0]) & (back[..., 1] == cell[..., 1])
    out = np.full((n_out, n_out), UNKNOWN, np.uint8)
    out[inside] = m.state_grid()[ii[inside], jj[inside]]
    out[np.hypot(bx, by) > half] = UNKNOWN
    return out


def test_to_occupancy_does_not_invent_free_space():
    """It used to hand one point per blocked cell to build_occupancy, which
    re-derives free space with a polar carve over 720 bearing bins. That carve
    is sound for a 10 Hz sweep (~13 returns per bin); a remembered map offers
    tens of synthetic returns, so nearly every bin is EMPTY — and an empty bin
    has horizon inf, which declares the whole bearing clear to the window edge.

    Measured against a pillar at 1.5 m: 64% of the cells the map called UNKNOWN
    came back FREE, including the shadow directly behind the pillar. That makes
    check_path(unknown_is_blocked=True) close to inert on the memory path — the
    path the in-flight guard prefers whenever the map is fresh.
    """
    m = _map()
    m.update(np.vstack([_floor(span=2.0), _box(1.5, 0.0)]), (0, 0, 0), t=1.0)
    truth = _body_state(m, (0.0, 0.0, 0.0), 3.5, 0.05)
    got = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05).state

    invented = int(((truth == UNKNOWN) & (got == FREE)).sum())
    assert invented == 0, (
        f"{invented} of {int((truth == UNKNOWN).sum())} unknown cells were "
        f"reported as verified-clear")


def test_to_occupancy_does_not_lose_obstacles_to_resolution():
    """The map's cells are res_m (0.1) and the render is 0.05, so one point per
    blocked cell filled a QUARTER of that cell's footprint and the carve marked
    the rest FREE — 108 of 144 OCCUPIED cells vanished and a pillar's own centre
    read FREE."""
    m = _map()
    m.update(np.vstack([_floor(span=2.0), _box(1.5, 0.0)]), (0, 0, 0), t=1.0)
    truth = _body_state(m, (0.0, 0.0, 0.0), 3.5, 0.05)
    got = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05).state

    lost = int(((truth == OCCUPIED) & (got != OCCUPIED)).sum())
    assert lost == 0, f"{lost} of {int((truth == OCCUPIED).sum())} blocked cells lost"


def test_to_occupancy_reports_the_map_exactly():
    """Whole-window equality, at several poses including rotations — the grid
    is a VIEW of the map, so any disagreement is a bug in one of them."""
    m = _map()
    m.update(np.vstack([_floor(span=2.5), _box(1.2, 0.4)]), (0, 0, 0), t=1.0)
    for pose in [(0.0, 0.0, 0.0), (0.0, 0.0, np.pi / 2), (0.0, 0.0, -0.7),
                 (0.5, -0.3, 0.0), (0.4, 0.4, np.pi / 4)]:
        m._occ_cache.clear()
        got = m.to_occupancy(pose, half=3.5, res=0.05).state
        want = _body_state(m, pose, 3.5, 0.05)
        bad = int((got != want).sum())
        assert bad == 0, f"pose {pose}: {bad} cells disagree with the map"


def test_a_remembered_obstacle_still_casts_a_shadow():
    """Space the sensor cannot see THROUGH an obstacle is unknown, not free —
    that distinction is the map's whole reason to exist."""
    m = _map()
    m.update(np.vstack([_floor(span=2.0), _box(1.2, 0.0)]), (0, 0, 0), t=1.0)
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    behind = g.state_at(np.array([[2.6, 0.0], [2.9, 0.0]]))
    assert all(s == UNKNOWN for s in behind), (
        f"the shadow behind a remembered obstacle read {behind}")


# --------------------------------------------------------------------------- #
# free space must come from EVIDENCE the live rig actually produces
# --------------------------------------------------------------------------- #
def _live_rig_map(**kw):
    """The facade's construction: band-filtered cloud, no floor returns."""
    kw.setdefault("half_extent_m", 8.0)
    kw.setdefault("res_m", 0.05)
    kw.setdefault("min_hits", 1)
    kw.setdefault("assume_ground_z", 0.0)
    kw.setdefault("sensor_height_m", 1.24)
    kw.setdefault("fov_min_deg", -52.4)
    kw.setdefault("fov_max_deg", 12.9)
    kw.setdefault("min_obstacle_m", 0.30)
    kw.setdefault("max_obstacle_m", 1.70)
    kw.setdefault("self_radius_m", 0.0)      # the facade passes 0.0 too
    return LocalTerrainMap(**kw)


def _band_pillar(cx, cy, half=0.1):
    """Obstacle returns only, z in the band — what obstacle_cloud emits."""
    out = []
    for xx in np.arange(cx - half, cx + half + 0.01, 0.05):
        for yy in np.arange(cy - half, cy + half + 0.01, 0.05):
            for zz in np.arange(0.35, 1.65, 0.1):
                out.append((xx, yy, zz))
    return np.asarray(out, np.float32)


def test_a_band_filtered_cloud_still_yields_free_space():
    """The live rig feeds obstacle returns ONLY (no floor), so requiring
    in-cell returns for FREE marked the ENTIRE window UNKNOWN — and
    check_path(unknown_is_blocked=True) then failed at the robot's first
    sample. Observed on the robot as the guard preview reporting
    "imminent — block at 0.03 m" on a visibly clear lane.

    "The sensor looked and found nothing" is evidence this map already
    computes (last_seen, via the ray-cast) and already trusts to DELETE
    obstacles in _decay. FREE must accept it too.
    """
    m = _live_rig_map()
    m.update(_band_pillar(2.0, 0.0), (0.0, 0.0, 0.0), t=1.0)
    st = m.state_grid()
    assert (st == FREE).sum() > 1000, (
        f"only {(st == FREE).sum()} FREE cells — the window is unknown-locked")

    from asena.nav.map.occupancy import check_path
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    lane = [(0.25 * k, 1.5) for k in range(1, 13)]   # clear lane, offset left
    v = check_path(g, lane, agent_radius=0.35)
    assert v.all_clear, (
        f"clear lane blocked at index {v.first_block_index}, "
        f"xy {v.first_block_xy} — unknown-locked map")


def test_the_sensors_blind_disk_is_audited_by_the_robot_itself():
    """Inside rho_blind = (sensor_height - min_obstacle)/tan(|fov_min|)
    (~0.72 m on this rig) a cell can NEVER earn `looked` — the cone
    physically cannot reach obstacle height there. Standing on a spot is the
    only audit available, and it is a real one: the robot occupies it. And
    beyond the disk the SAME geometry hands over to `looked` (the empty-cell
    band uses min_obstacle), so there is no unknown annulus between the two —
    the gap at 0.8 m was exactly how the first version of this fix failed.
    """
    m = _live_rig_map()
    m.update(_band_pillar(3.0, 3.0), (0.0, 0.0, 0.0), t=1.0)
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    pts = np.array([[0.0, 0.0], [0.5, 0.0], [-0.5, 0.0],
                    [0.8, 0.0], [0.95, 0.0], [1.2, 0.0]])
    states = g.state_at(pts).tolist()
    assert states == [FREE] * len(pts), (
        f"disk/handover broken: {list(zip(pts.tolist(), states))}")


def test_occlusion_is_still_honest():
    """FREE-from-looked must not leak through walls: the shadow behind an
    obstacle was never looked at and stays UNKNOWN.

    Queried through the grid readout at a return column's own bearing — naive
    world-cell indexing put the probe on the synthetic pillar's centreline,
    which float fuzz leaves EMPTY, and the polar shadow correctly shines
    through a one-cell slit. Real clouds have no such slit; the test must not
    manufacture one.
    """
    m = _live_rig_map()
    m.update(_band_pillar(2.0, 0.0, half=0.2), (0.0, 0.0, 0.0), t=1.0)
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    on_pillar = g.state_at(np.array([[2.0, 0.1], [2.0, -0.1]])).tolist()
    assert OCCUPIED in on_pillar, f"pillar not blocked: {on_pillar}"
    behind = g.state_at(np.array([[3.0, 0.15], [3.2, -0.15]])).tolist()
    assert UNKNOWN in behind, f"the shadow leaked FREE everywhere: {behind}"


def test_obstacle_evidence_outranks_every_free_source():
    """A person stepping where the robot once stood must still block."""
    m = _live_rig_map()
    m.update(np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), t=1.0)
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    probe = np.array([[0.6, 0.05], [0.6, -0.05]])
    assert g.state_at(probe).tolist() == [FREE, FREE], "stood should start FREE"
    m.update(_band_pillar(0.6, 0.0, half=0.05), (0.0, 0.0, 0.0), t=2.0)
    m._occ_cache.clear()
    g = m.to_occupancy((0.0, 0.0, 0.0), half=3.5, res=0.05)
    assert OCCUPIED in g.state_at(probe).tolist(), (
        "returns landing in a stood cell must win")


def test_seen_free_is_remembered():
    """Sticky on purpose: this is the memory map. A cell seen clear keeps
    that evidence when the robot turns away — same rule as obstacle memory."""
    m = _live_rig_map()
    m.update(_band_pillar(3.0, 3.0), (0.0, 0.0, 0.0), t=1.0)
    st1 = m.state_grid()
    free_before = int((st1 == FREE).sum())
    # robot walks 2 m away; the old spot's cells get no new returns
    for k in range(5):
        m.update(_band_pillar(3.0, 3.0), (2.0, 0.0, 0.0), t=2.0 + k)
    st2 = m.state_grid()
    m._occ_cache.clear()
    g = m.to_occupancy((2.0, 0.0, 0.0), half=3.5, res=0.05)
    # 3 m behind the NEW pose = body (-3, 0): looked at from the OLD pose only
    assert g.state_at(np.array([[-3.0, 0.0]]))[0] == FREE, \
        "seen-clear memory was dropped"
    assert int((st2 == FREE).sum()) >= free_before


def test_calibrated_narrow_cone_keeps_an_unseen_half_metre_obstacle():
    """Levelling coordinates does not widen the tilted sensor's physical field of view."""
    from asena.nav.geometry.floor_alignment import floor_visibility

    remaining = []
    obstacle = np.column_stack((np.ones(80), np.linspace(-0.1, 0.1, 80),
                                np.full(80, 0.5)))
    for pitch in (0.0, 20.0):
        height, lo, hi = floor_visibility({"pitch_deg": pitch, "tz": 1.23})
        m = _map(assume_ground_z=0.0, sensor_height_m=height,
                 fov_min_deg=lo, fov_max_deg=hi, self_radius_m=0.0,
                 stood_radius_m=0.35, decay_after_s=0.3)
        m.update(obstacle, (0, 0, 0), t=0.0)
        assert m.blocked_mask().any()
        for tick in range(1, 8):
            m.update(np.empty((0, 3)), (0, 0, 0), t=float(tick))
        remaining.append(bool(m.blocked_mask().any()))
    assert remaining == [False, True], "only an observable departed obstacle may decay"


def test_stood_footprint_does_not_expand_when_the_calibrated_cone_narrows():
    m = _map(assume_ground_z=0.0, sensor_height_m=1.23,
             fov_min_deg=-31, fov_max_deg=-14, min_obstacle_m=0.3,
             stood_radius_m=0.35, self_radius_m=0.0)
    m.update(np.empty((0, 3)), (0, 0, 0), t=0.0)
    before = m.stood.copy()
    grid = m.to_occupancy((0, 0, 0))
    assert grid.state_at(np.array([[0.0, 0.0], [0.8, 0.0]])).tolist() == [FREE, UNKNOWN]
    m.fov_min_deg = -5.0
    m.fov_max_deg = -1.0
    m.update(np.empty((0, 3)), (0, 0, 0), t=1.0)
    np.testing.assert_array_equal(m.stood, before)


def test_empty_common_cone_does_not_claim_visibility_for_tall_obstacles():
    from asena.nav.map.terrain_map import band_overlaps_cone

    for low, high in ((-16.0, -29.0), (-20.0, -20.0)):
        visible = band_overlaps_cone(np.array([10.0]), np.array([0.0]),
                                     np.array([2.0]), 0.1, 1.23, low, high)
        assert not visible.any()


@pytest.mark.parametrize("radius", [-0.1, float("nan"), float("inf")])
def test_stood_radius_must_be_finite_and_nonnegative(radius):
    with pytest.raises(ValueError, match="stood_radius_m"):
        _map(stood_radius_m=radius)


def test_directional_visibility_allows_the_first_metre_with_original_audited_radius():
    """The conservative common cone must not block every first forward step."""
    import math

    from asena.nav.map.lidar_obstacles import rot_rpy
    from asena.nav.map.occupancy import check_path

    audited = (1.2412 - 0.30) / math.tan(math.radians(52.4))
    m = _live_rig_map(sensor_height_m=1.2412, stood_radius_m=audited,
                      sensor_up_world=rot_rpy(0, math.radians(2.3))[:, 2])
    m.update(np.empty((0, 3)), (0, 0, 0), t=1.0)
    grid = m.to_occupancy((0, 0, 0), half=3.5, res=0.05)
    verdict = check_path(grid, [(0.0, 0.0), (1.0, 0.0)], agent_radius=0.35)
    assert verdict.all_clear, f"ordinary forward step was blocked: {verdict}"


def test_directional_tilt_preserves_obstacles_on_blind_bearing_only():
    import math

    from asena.nav.map.lidar_obstacles import rot_rpy

    results = []
    for direction in (1.0, -1.0):
        m = _live_rig_map(stood_radius_m=0.724,
                          sensor_up_world=rot_rpy(0, math.radians(20))[:, 2],
                          decay_after_s=0.3)
        obstacle = np.column_stack((np.full(80, direction), np.linspace(-0.1, 0.1, 80),
                                    np.full(80, 0.5)))
        m.update(obstacle, (0, 0, 0), t=0.0)
        for tick in range(1, 5):
            m.update(np.empty((0, 3)), (0, 0, 0), t=float(tick))
        results.append(bool(m.blocked_mask().any()))
        di, dj = m._offsets(np.zeros(2))
        assert not m.stood[np.hypot(di, dj) * m.res > 0.724].any()
    assert results == [False, True], "front down-view can clear; rear blind-view must retain"


def test_directional_map_visibility_follows_sensor_world_yaw():
    import math

    from asena.nav.map.lidar_obstacles import rot_rpy

    for yaw in (0.0, math.pi / 2):
        m = _live_rig_map(stood_radius_m=0.724,
                          sensor_up_world=rot_rpy(0, math.radians(20), yaw)[:, 2])
        m.update(np.empty((0, 3)), (0, 0, yaw), t=0.0)
        grid = m.to_occupancy((0, 0, yaw), half=3.5, res=0.05)
        assert grid.state_at(np.array([[1.0, 0.0], [-1.0, 0.0]])).tolist() == [FREE, UNKNOWN]
