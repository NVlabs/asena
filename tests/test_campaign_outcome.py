"""A campaign's terminal state belongs to its runner, and a campaign
ends beside an object that holds its goal instead of routing around it.

In a recorded bag: the return to the person reached 1.7 m of the goal
(the robot's own start spot, now occupied); the local planner's transient stop
was stamped as the walk's outcome and the model was told 'guard emergency
stop' at 210.7 s, while the campaign runner kept walking a 5.8 m corridor
AROUND the obstacle for 40 s with nothing pending on the deck, until HALT."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FACADE = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()


def test_nav_tick_never_stamps_a_campaign():
    i = FACADE.index('if (self._pixel_proposal.get("state") == "approved"\n'
                     '                    and not self._pixel_proposal.get("campaign")):')
    assert i > 0
    assert "guard emergency stop en route" not in FACADE, "the guard is never on"
    assert "local planner stop en route" in FACADE


def test_the_campaign_ends_beside_an_object_before_replanning_around_it():
    sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))
    from nav_facade import NavFacade  # noqa: PLC0415
    assert NavFacade.CAMPAIGN_BESIDE_M == 2.0 >= NavFacade.BESIDE_M
    i_beside = FACADE.index("if (remaining <= self.CAMPAIGN_BESIDE_M")
    i_plan = FACADE.index("grid = self._slam_grid() if self._pose_src == \"slam\" else None",
                          i_beside)
    assert i_beside < i_plan, "the beside test runs before the next corridor is planned"
    assert 'return "done_arrived", self._beside_text("arrived", remaining, facing)' in FACADE
    assert "seq0 = int(self._halt_seq)" in FACADE, "the face turn runs under the walk's halt epoch"
    assert "if rem_m > max(self.BESIDE_M, self.CAMPAIGN_BESIDE_M)" in FACADE
