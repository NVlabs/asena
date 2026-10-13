"""Arriving should not end in a pirouette.

Two paths ended a leg by turning a few degrees after the walk had visibly
finished — "smoothly straight, then a weird stop and a sudden slight turn at
the goal". Neither turn was asked for by anyone: the navigation tools name a PLACE — a
pixel, a room, a coordinate — and never an end yaw.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "backends/g1_real/sonic"))

import drive_server as ds  # noqa: E402


def _odom(x=0.0, y=0.0, yaw=0.0):
    return {"position": [x, y, 0.0], "yaw": yaw, "yaw_speed": 0.0,
            "velocity": [0.0, 0.0, 0.0]}


def test_a_translation_is_not_a_heading_request() -> None:
    """`p.get("dtheta_deg", 0)` cannot tell "face straight ahead" from "I did
    not mention facing", and the difference is a pirouette at the end of every
    leg: the walk drifts a few degrees, then the job rotates back to a
    heading nobody commanded."""
    job = ds.MoveDeltaJob(_odom(), 1.0, 0.0, 0.0, enforce_yaw=False)
    assert job.enforce_yaw is False
    assert ds.MoveDeltaJob(_odom(), 1.0, 0.0, 0.0).enforce_yaw is True


def test_the_handler_distinguishes_omitted_from_zero() -> None:
    src = (Path(__file__).resolve().parents[1]
           / "backends/g1_real/sonic/drive_server.py").read_text()
    assert 'p.get("dtheta_deg") is not None' in src
    assert 'float(p.get("dtheta_deg") or 0.0)' in src


def test_an_explicit_turn_still_enforces_its_heading() -> None:
    """The fix must not make `turn` stop turning.

    (turn_by re-enters move_delta through the _reenter helper now — it must
    re-attach the auth token, or the inner move_delta refuses its own
    request on the gated stack. See tests/test_authority.py.)"""
    src = (Path(__file__).resolve().parents[1]
           / "backends/g1_real/sonic/drive_server.py").read_text()
    i = src.index('if action == "turn_by":')
    body = src[i:i + 160]
    assert "dtheta_deg" in body and "degrees" in body, \
        "turn must still send dtheta_deg from its degrees argument"


def test_facing_is_frozen_once_the_endpoint_is_within_the_lookahead() -> None:
    """Facing is travel direction, and travel direction is the bearing to a
    carrot that has clamped to the path's end — so as the remaining distance
    goes to zero it stops describing the path and starts describing centimetres
    of cross-track error. Past the lookahead there is no path following left to do."""
    src = (Path(__file__).resolve().parents[1]
           / "backends/g1_real/sonic/drive_server.py").read_text()
    i = src.index("carrot = self._point_at(")
    body = src[i:i + 1600]
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.strip().startswith("#"))
    assert "remaining <= PATH_LOOKAHEAD_M" in code
    assert "_approach_dir" in code


def test_the_latched_direction_is_released_when_path_following_resumes() -> None:
    """A spliced chunk extends the path, so the endpoint is far again and the
    robot must follow the path again rather than hold a stale heading forever."""
    src = (Path(__file__).resolve().parents[1]
           / "backends/g1_real/sonic/drive_server.py").read_text()
    i = src.index("carrot = self._point_at(")
    body = src[i:i + 1600]
    assert "self._approach_dir = None" in body


def test_follow_path_never_rotates_without_a_commanded_yaw() -> None:
    """The 2-element waypoints the planner emits carry no yaw, so
    yaw_target stays None and settle must FINISH rather than rotate. This is
    the behaviour move_delta was brought into line with."""
    job = ds.FollowPathJob(_odom(), [(1.0, 0.0)], tag="t")
    assert job.yaw_target is None
    src = (Path(__file__).resolve().parents[1]
           / "backends/g1_real/sonic/drive_server.py").read_text()
    assert "if (self.yaw_target is not None" in src


def test_a_commanded_waypoint_yaw_is_still_honoured() -> None:
    """A caller that DOES specify an end heading (a 3-element waypoint, the yaw
    AT the goal) keeps it — this change must not touch it."""
    job = ds.FollowPathJob(_odom(), [(1.0, 0.0)], tag="t",
                           yaw_target=math.radians(30))
    assert job.yaw_target == pytest.approx(math.radians(30))
