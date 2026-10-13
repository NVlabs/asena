"""narrate() — the planner's verdict as a sentence the agent can act on.

The property: every status the planner can emit maps to words that change the
model's NEXT pick — and healthy verdicts narrate too, so the model also learns
what a good target reads like. A bare "goal_unreachable" is the bug this
exists to prevent.
"""

from __future__ import annotations

from capra.nav.planner.astar import narrate


def test_clear_route_narrates_length():
    s = narrate("planned", length_m=3.2, min_clearance_m=0.4)
    assert "CLEAR" in s and "3.2 m" in s
    assert "REJECTED" not in s


def test_goal_unreachable_says_on_an_obstacle():
    s = narrate("goal_unreachable")
    assert s.startswith("REJECTED")
    assert "ON an obstacle" in s and "open floor" in s


def test_blocked_says_walled_off_and_suggests_direction():
    s = narrate("blocked")
    assert s.startswith("REJECTED")
    assert "different direction" in s


def test_snapped_explains_the_safety_margin():
    s = narrate("snapped", length_m=2.0)
    assert "safety margin" in s and "REJECTED" not in s


def test_clamped_explains_the_horizon():
    s = narrate("clamped", length_m=5.5)
    assert "beyond the local map" in s and "replanning" in s


def test_pull_in_suffix_is_stripped_and_narrated():
    # nav_plan_goal appends " (aim pulled in 1.0 m)" to the status string;
    # narrate() must not mistake the compound for an unknown status.
    s = narrate("snapped (aim pulled in 1.0 m)", length_m=2.0, pulled_m=1.0)
    assert "safety margin" in s
    assert "pulled 1.0 m short" in s and "true goal" in s


def test_truncation_reports_committed_vs_full():
    s = narrate("planned", length_m=2.0, full_length_m=4.3, truncated=True)
    assert "2.0 of 4.3 m" in s


def test_tight_clearance_is_called_out():
    s = narrate("planned", length_m=1.5, min_clearance_m=0.08)
    assert "TIGHT" in s and "0.08" in s


def test_ample_clearance_is_not_called_out():
    assert "TIGHT" not in narrate("planned", length_m=1.5, min_clearance_m=0.5)


def test_empty_status_is_a_rejection_not_a_crash():
    assert narrate("").startswith("REJECTED")
