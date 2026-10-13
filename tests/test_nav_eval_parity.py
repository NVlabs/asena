"""Does our DEFAULT drive config still match nav_eval, branch for branch?

Pinned against `groot/rl/nav_eval/run_nav_real_manual.py` of the reference
navigation stack — two independently validated real-robot deployments share
that command path, so it is the reference.

    idle / hold  :672   MODE_IDLE, movement=0, facing,      NO upper_body
    move / walk  :697   mode by speed, movement, facing, speed, upper_body + velocity
    rot          :728   MODE_IDLE, movement=0, facing,      NO upper_body

Parity took THREE separate fixes and neither of the first two was sufficient
alone — ROTATE_MODE without the idle release still pinned the torso through
turns, and the idle release without ROTATE_MODE still walked-in-place while
re-facing. That is exactly the kind of thing that silently regresses, so it is
asserted rather than remembered.

NOT covered here, because no profile can express it: nav_eval is OPEN-LOOP on
heading (":665 No robot_yaw feedback") while we servo IMU yaw, and it never
sends stop=true.
"""
import importlib
import sys
import time
from pathlib import Path

import pytest

_SONIC = Path(__file__).resolve().parents[1] / "backends" / "g1_real" / "sonic"
sys.path.insert(0, str(_SONIC))

import drive_server as ds  # noqa: E402
import sonic_wire as sw  # noqa: E402

PROFILES = _SONIC / "profiles"


def _load(profile: str):
    importlib.reload(ds)
    ds.apply_profile(str(PROFILES / f"{profile}.json"))
    # the robot always has fresh lowstate; without it the drive defers the arms
    # and a frame carries no upper body. Here the arms stand at the pinned pose.
    q = [0.0] * 29
    for slot, joint in enumerate(ds.UB_FROM_BODY):
        q[joint] = ds.UPPER_BODY_POSE[slot]
    ds.UB_MEASURED["read"] = lambda: {"t": time.time(), "q": list(q)}
    return ds


def _fields(mod, mode, movement=(1.0, 0.0, 0.0), facing=(1.0, 0.0, 0.0),
            speed=0.3):
    _, f = sw.decode_packed(mod._frame(mode, movement, facing, speed))
    return f


#: `real` is what drive_server loads with no --profile, i.e. what
#: `just groot-drive` runs. Parity is asserted on the DEFAULT, not on an
#: opt-in profile, because the default is what actually reaches the robot.
DEFAULT = "real"


class TestDefaultIsTheParityConfig:
    def test_walk_pins_the_upper_body(self):
        f = _fields(_load(DEFAULT), sw.MODE_SLOW_WALK)
        assert "upper_body_position" in f          # nav_eval :697
        assert len(f["upper_body_position"]) == 17

    def test_walk_sends_zero_velocities_too(self):
        """nav_eval always emits BOTH fields (_normalize_upper_body :264)."""
        f = _fields(_load(DEFAULT), sw.MODE_SLOW_WALK)
        assert len(f["upper_body_velocity"]) == 17
        assert all(v == 0.0 for v in f["upper_body_velocity"])

    def test_idle_RELEASES_the_upper_body(self):
        """nav_eval :672 sends no upper_body — the planner drives the torso.

        Holding it here is what made our robot rigid where the reference moves.
        """
        f = _fields(_load(DEFAULT), sw.MODE_IDLE, movement=(0.0, 0.0, 0.0))
        assert "upper_body_position" not in f

    def test_turn_in_place_uses_MODE_IDLE(self):
        """nav_eval :728 rotates with MODE_IDLE, not a walk mode.

        MODE_SLOW_WALK with a zero movement vector asks the planner to WALK
        while re-facing — the stepping-in-place seen on the robot.
        """
        assert _load(DEFAULT).ROTATE_MODE == sw.MODE_IDLE

    def test_rotation_frames_therefore_also_release(self):
        """The two settings compose: ROTATE_MODE=IDLE + release => parity."""
        mod = _load(DEFAULT)
        f = _fields(mod, mod.ROTATE_MODE, movement=(0.0, 0.0, 0.0))
        assert "upper_body_position" not in f

    def test_the_pinned_pose_is_nav_evals_verbatim(self):
        """UPPER_BODY_DEFAULT from zmq_vel_streamer.py:73, incl. waist at 0."""
        assert list(_load(DEFAULT).UPPER_BODY_POSE) == [
            0.0, 0.0, 0.0, 0.2, 0.2, 0.2, -0.2, 0.0, 0.0,
            0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def test_waist_is_pinned_to_zero_while_walking(self):
        """Indices 0-2 are waist yaw/roll/pitch — this is why walking looks
        rigid and idle does not."""
        f = _fields(_load(DEFAULT), sw.MODE_SLOW_WALK)
        assert f["upper_body_position"][:3] == [0.0, 0.0, 0.0]

    def test_no_online_anchor_estimator(self):
        """nav_eval has none; it re-inits the planner instead."""
        mod = _load(DEFAULT)
        assert mod.ANCHOR_CAL_GAIN_MOVE == 0.0
        assert mod.ANCHOR_CAL_GAIN_FACE == 0.0

    def test_command_rate_matches(self):
        assert _load(DEFAULT).PUB_HZ == 10.0      # nav_eval COMMAND_HZ


class TestVariantsStillDiffer:
    """The documented hardware fallback (real-upperlock, `just groot-drive-upperlock`)
    must keep differing from the default, or the fallback is vacuous."""

    def test_upperlock_holds_across_idle(self):
        f = _fields(_load("real-upperlock"), sw.MODE_IDLE,
                    movement=(0.0, 0.0, 0.0))
        assert "upper_body_position" in f

    @pytest.mark.parametrize("prof", ["real", "real-upperlock"])
    def test_every_profile_actually_loads(self, prof):
        """A profile once shipped with NULL gains and would have crashed
        apply_profile — no profile should be un-loadable."""
        _load(prof)
