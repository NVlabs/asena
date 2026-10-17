"""The G1's physical extent, in one place.

This module is the single source of every radius the navigation stack uses,
and each constant carries the measurement it came from.

TWO RADII, DIFFERENT QUESTIONS. They are easy to confuse:

    SELF_RADIUS_M   a FILTER on incoming lidar returns — "anything this close
                    to the sensor is my own body, discard it". Too small and
                    the robot maps itself as an obstacle at its own position
                    (measured: clearance 0.00 m at the robot, every plan
                    blocked from the first tick). Too large and it deletes real
                    obstacles that happen to be close.

    AGENT_RADIUS_M  an INFLATION applied when planning — "a path is valid only
                    if every obstacle is at least this far from its centreline".
                    Too small and the robot clips corners. Too large and it
                    refuses doorways it would fit through.

THE ANNULUS BETWEEN THEM IS DELIBERATE AND IS NOT A HOLE. Returns inside
SELF_RADIUS are discarded, so the region from AGENT_RADIUS to SELF_RADIUS is
blind *in the current sweep*. It is not blind in the map: an obstacle now 0.4 m
away was observed at 2 m and is remembered (asena.nav.map.terrain_map). The vertical
cone test helps here too — cells that close usually fall outside the sensor's
-52..+13 deg coverage, so they are explicitly not decay-eligible.

The tempting fix, requiring AGENT_RADIUS >= SELF_RADIUS, is unusable: it would
demand 1.0 m of clearance either side, and a standard doorway is 0.76-0.81 m.
The robot could never go through a door.

RESIDUAL RISK, stated because it is real: something that APPEARS inside the
annulus without ever being approached — a person stepping in beside a standing
robot — is invisible until it leaves SELF_RADIUS. The mitigation is speed limit
and stop margin, not geometry.
"""

from __future__ import annotations

#: Half-width the planner must keep clear around the path centreline.
#:
#: Measured from the G1 URDF
#: (sim2mujoco/resources/robots/g1/g1.urdf, forward kinematics over 59 links):
#:
#:     shoulders          y = +/-0.147 m   (link origins)
#:     legs, q=0          radius 0.169 m
#:     legs, full stride  radius 0.294 m
#:
#: Link origins are not surfaces, so add shell thickness: shoulders plus arm
#: give roughly 0.21 m of true half-width. 0.35 m covers that with margin and
#: covers a moderate stride.
#:
#: NOT 0.18 m: a 0.36 m disk for a robot 0.42 m across the shoulders clears
#: paths for something roughly half the width of the actual robot.
#:
#: Doorway budget: 0.70 m needed against 0.76-0.81 m openings, so 3-5 cm a side.
#: Tight, and worth knowing it is only ~1 grid cell at 0.05 m resolution.
#:
#: THE GRIPPERS. With the YAM grippers on the wrists the MuJoCo model is
#: 0.58 m across at SONIC's resting arms and 0.66 m at the pinned walking pose
#: (straight wrists point the jaws sideways): a 0.33 m half-width, still inside
#: 0.35 m but with 2 cm to spare instead of ~14. Model numbers, not
#: tape-measured; re-check this radius against a tape measure.
AGENT_RADIUS_M = 0.35

#: Lidar returns closer than this to the sensor are the robot itself.
#:
#: 0.50 m on URDF evidence, NOT 0.70 m. The near-field profile shows returns
#: out to 0.60-0.65 m, which look like arms — but the URDF puts the body at
#: 0.40 m in nominal pose and 0.53 m only with the arms straight out, which the
#: real SONIC profile prevents by pinning the upper body. Those returns are the
#: test stand, the support rope and a person standing nearby.
#:
#: 0.70 m would therefore delete genuine obstacles out to 0.70 m:
#: fail-dangerous, and worse than the problem it would fix.
#:
#: Still worth confirming with a clear-space capture (nothing within ~1.5 m,
#: 20 s, standing) — see docs/G1_PERCEPTION_RUNBOOK.md §5.
SELF_RADIUS_M = 0.50


def annulus_m() -> float:
    """Width of the region blind in-sweep but covered by map memory."""
    return max(0.0, SELF_RADIUS_M - AGENT_RADIUS_M)


def signed_clearance(edt_m, agent_radius_m: float = AGENT_RADIUS_M):
    """Margin BEYOND the body: distance-to-obstacle minus the robot's radius.

    The EDT answers "how far is the nearest obstacle from this point", which is
    not directly actionable — an operator wants to know how much room is left
    once the robot is in it. Negative means the body is already intersecting.
    """
    return edt_m - agent_radius_m
