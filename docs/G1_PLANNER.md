<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The G1 local planner

`asena/nav` is the local planner of the G1. The facade (`backends/g1_mujoco/nav_facade.py`) runs it
in-process on the Thor, on a terrain map from the built-in Livox Mid-360 lidar and the SLAM pose.
The lidar procedures are in `docs/G1_PERCEPTION_RUNBOOK.md`.

## 1. What this is

This is one planner with two entry points. Both return cumulative body-frame `(x, y)` waypoints
(+x forward, +y left). Both use the same map, the same collision test (`check_path`) and the same
fail-safe rule: **if no candidate survives the check, nothing moves.**

```python
plan_to_goal(grid, goal_xy)            # a goal          -> waypoints
repair_trajectory(poses, grid)         # a proposed path -> a safe path
```

`goto(x, y)` and `walk(waypoints)` propose a `nav_campaign` card. After GO, the facade cuts the route
(from `planner/global_route.py` on the SLAM map for `goto`, the agent's line for `walk`) into legs of
at most 2 m (`CAMPAIGN_LEG_M_AGENT`). Each leg after the first is its own card. For each leg, `NavFSM`
holds the goal and `plan_to_goal` plans a chunk. The chunk ladder (§5) checks each chunk before the
drive's `follow_path` walks it.

## 2. Relation to other planners

CMU's autonomy stack (vendored by SysNav) and SCAN-Planner run as ROS 2 graphs and take no proposed
path. This planner runs in-process on numpy and repairs proposed paths. It takes CMU's fail-safe rule
and SCAN-Planner's ground-robot parts (§6d). It leaves the dynamics to SONIC, so it has no
trajectory optimiser.

## 3. The map

`LocalTerrainMap` (`map/terrain_map.py`) is a rolling 2.5D grid around the robot. Its cells are
anchored to the world in a ring buffer: motion re-indexes the grid and does not copy it.

- **Blocked:** the height above the ground is more than the step height, the underside is below
  `max_obstacle_m`, and at least `min_hits` returns are high. The map never thresholds raw z.
- **Free:** a cell with returns but no block, a cell that the sensor saw empty, or a cell that the
  robot stood on. A block overrides all three.
- **Memory:** a blocked cell decays only if the sensor can observe it now (in range, not shadowed in
  a 720-bin polar sweep, inside the vertical cone) and no return confirms it for `decay_after_s`.
- **Pose:** the SLAM pose (`/laser_odometry`) while it is at most 1.0 s old, else the drive odometry.
- **Clear:** a change of the pose source and `reset_map` clear the map. A new floor calibration
  clears it beyond 1.5 m of the robot.

The facade feeds a floor-referenced cloud of the obstacle band only, so the ground is at z = 0:

| parameter (facade) | value |
|---|---|
| resolution, half extent, sensor range | 0.05 m, 3.5 m, 3.5 m (140 × 140 cells) |
| obstacle band above the floor | 0.30 m (+0.04 m per metre of range) to 1.70 m |
| step height, `min_hits`, decay (`MEM_DECAY_S`) | 0.06 m, 1, 0.8 s |
| sensor height, vertical cone | 1.2412 m, −52.4° to +12.9°. After ALIGN FLOOR: the fitted height, and the native −52° to +7° less 1° per edge, rotated per bearing |

**The memory is mandatory.** The lidar sits inverted on the head, dome down. Its cone reaches at most
+12.9° above the horizontal and −52.4° below it. So an obstacle Δh above the sensor is out of view
nearer than Δh / tan 12.9° ≈ 4.4·Δh at best, and an obstacle 0.30 m tall is out of view within about
0.72 m. During the approach, only the memory holds such an obstacle.

## 4. Split by layer

The SLAM lane (`livox_ros_driver2`, `arise_slam_mid360` and the bridge in `backends/g1_real/slam/`)
runs on the native ROS 2 Jazzy of the Thor, as the `slamlane` unit. Everything from the terrain map
up is numpy in `asena/nav`, in-process in the `facade` unit. It needs no C++ (§6a), and its tests run
without ROS. Two rules follow (`docs/G1_PERCEPTION_RUNBOOK.md` §0). First, one unit owns the lidar.
Second, only the ROS nodes source `/opt/ros/jazzy`. Its `libddsc.so.0` wins over RPATH, so SONIC and
the drive never source it, and `stack_supervisor.dds_env()` strips the ROS library path for them.

## 5. Contract

`plan_to_goal` returns a frozen `PlanResult` (`planner/astar.py`): `waypoints`, `status`, `length_m`,
`min_clearance_m`, `nodes_expanded`, `goal_xy` (after the clamp), `goal_yaw` (the heading into the
last waypoint), `smoothed`, `repair`, `truncated` (cut at the horizon) and `full_length_m` (uncut).
`ok` is true if `status` is `planned`, `clamped` or `snapped`. The other states are `blocked`,
`start_blocked` and `goal_unreachable` (§6c).

The planner **plans only**: it makes no drive calls. Before `follow_path`, the facade runs the
**chunk ladder** (`_plan_chunk`) on each chunk, and sends at most 16 waypoints and 6 m:

1. Render the grid from the map (0.05 m, half 3.5 m), or from the current sweep if the map is more
   than 1.0 s old (`MAP_MAX_AGE_S`).
2. If `check_path` passes, send the chunk. Near the robot, the check asks only for the clearance that
   the robot has now, and ramps to the full radius within 1 m (`CLEARANCE_RAMP`).
3. Else, if the frame of the chunk is registered, send a repair that passes the check. Send its
   smoothed form if that form passes too.
4. Else send the clear prefix. An empty prefix is `blocked`: nothing moves.

## 6. The parts

### 6a. Rates

| item | value | constant |
|---|---|---|
| lidar frames on `:5561` | 10 Hz batches | `--publish-hz` (bridge), `--lidar-hz` (`lidar` unit) |
| SLAM pose | 10 Hz | `/laser_odometry` |
| map update and live plan frame | 10 Hz, paced by a deadline | `LIVE_PLAN_HZ` |
| in-flight guard; campaign tick | 20 Hz; 0.3 s | `GUARD_HZ`; `_campaign_loop` |
| cloud for a check: max age, min returns | 0.5 s, 1000 | `CLOUD_MAX_AGE_S`, `MIN_RAW_RETURNS` |
| guard trip; STOP, not REPLAN, if the block is nearer than | 2 ticks; 0.8 s at 0.35 m/s | `TRIP_TICKS`; `EMERGENCY_TIME_S` |
| guard STOP when blind | 5 ticks | `BLIND_TICKS` |
| map update cost (100 × 100 grid, 8.6k points) | about 2.4 ms median, 6.5 ms max | `LocalTerrainMap.update` |
| guard tick cost on the Thor | about 0.3 ms on a cached grid, 20 ms after a new sweep | `to_occupancy` cache |

Keep the lidar batch at 10 Hz. `build_occupancy` reads a bearing bin (of 720) with no return as free
out to the window edge. So smaller batches (a higher rate) turn unseen cells into free cells.

### 6b. Radii

| constant (`map/footprint.py`, the one place for every radius) | value | job |
|---|---|---|
| `AGENT_RADIUS_M` | 0.35 m | inflation: every obstacle is at least this far from the path. The URDF half-width with the shell is about 0.21 m. A 0.76 m to 0.81 m doorway leaves 3 cm to 5 cm per side |
| `SELF_RADIUS_M` | 0.50 m | self filter: nearer returns are the robot's own body |

**WARNING:** Do not raise `SELF_RADIUS_M` to 0.70 m. The URDF puts the body within 0.40 m of the
sensor axis, and within 0.53 m with the arms straight out. Returns at 0.60 m to 0.65 m are a stand,
a rope or a person. A 0.70 m filter deletes real obstacles. This is fail-dangerous.

The annulus from 0.35 m to 0.50 m is blind in the current sweep, and the memory covers it. An object
that appears in it without an approach stays invisible. `AGENT_RADIUS_M >= SELF_RADIUS_M` would need
about 1.0 m of clearance, and no doorway would pass.

### 6c. A* + repair

- **A\*** (`planner/astar.py`) is 8-connected. A cell is traversable if the disk fits (not OCCUPIED,
  `dist >= AGENT_RADIUS_M`). The step cost rises inside `COMFORT_M = 0.25` m beyond the radius and
  triples on UNKNOWN cells (`UNKNOWN_COST`). For A*, UNKNOWN is never free and never blocked. A search
  takes about 0.4 ms to 2.4 ms on a cluttered 140 × 140 grid. A* escapes a U-shaped obstacle that
  traps a primitive library, which picks the 2.5 m end point nearest the goal (`tests/test_astar.py`).
- **Goal:** a goal beyond the grid is **clamped** to `half − 2·res` along its bearing. A goal where
  the disk does not fit **snaps** to the nearest cell within 0.5 m where it fits, else the status is
  `goal_unreachable`. `start_blocked` means that the search cannot leave the robot's cell.
- **Receding horizon:** the loop belongs to the caller. `NavFSM` (`planner/nav_fsm.py`) holds the
  goal and re-plans at each chunk end. It arrives within 0.25 m. It abandons the goal after 5 failed
  plans or 3 chunks with less than 0.08 m of progress. After an emergency stop, it needs a new goal.
- **Output:** A*, a line-of-sight shortcut over the exact cells of each chord, and a resample to
  waypoints at most `STEP_M = 0.25` m apart, by default at most `MAX_WP = 8` (`HORIZON_M = 2.0` m).
  The last segment can be shorter, so the robot arrives at the goal. A longer route is cut, not
  compressed (`truncated`). Every chunk producer uses this spacing. An A* path is clear by
  construction, so it needs no repair.
- **Repair** (`planner/repair.py`): a CHOMP-style descent on the distance field (40 iterations,
  `d_safe` 0.55 m, at most 0.35 m of shift). It moves positions only and treats UNKNOWN as blocked.
  If its result fails `check_path`, the caller truncates.
- **Smoother** (`planner/bspline.py`): a clamped uniform cubic B-spline that keeps both end points.
  It cuts inside corners, toward the obstacle. So `smooth_path` returns the input if the clearance
  drops below the radius, or if the end point moves more than 0.10 m.
- **`_reroute`** (A*, then the smoother) must end within 0.25 m of the end of the approved chunk and
  stray at most 1.0 m from it. The guard is observe-only (§7), so `_reroute` only feeds the deck.
- **Yaw:** `goal_yaw` is the heading into the last waypoint. `follow_path` faces the travel
  direction and enforces only the terminal yaw.

### 6d. What the planner takes from SCAN-Planner

SCAN-Planner is a quadruped planner on the machinery of the aerial EGO-Planner. This planner takes
its replan before stop with the emergency-time rule (0.8 s here, 1.0 s there), its replan FSM with
goal persistence and `WAIT_TARGET`, its goal snap (`adjustGlobalTargetIfOccupied`, here `_snap`), and
its `UniformBspline` smoother, here with a clearance check. It leaves 3-D A*, B-spline trajectories as
the plan, ROG-Map, the controller and C++.

### 6e. Extraction: `asena/nav` as a standalone planner

A move and a pyproject can lift `asena/nav` out as a `g1_planner` distribution. The public API is in
`asena/nav/__init__.py`. Keep these rules. No test enforces them:

- Import nothing from outside `asena.nav`.
- Keep the third-party set to `{numpy}`. A new dependency is a decision, not a side effect.
  `plan_route` and `corridor_clearance` (`planner/global_route.py`) and `carve` (`map/walls.py`)
  break this rule: they import `scipy.ndimage` lazily.
- Import optional readers lazily, as `offline/flightbag.py` imports `mcap` (the `bags` extra).

## 7. Limitations

- The in-flight guard is observe-only: it records and draws its verdicts and stops nothing
  (`refs/safety.md`). Nothing automatic stops the robot for an obstacle that enters a walking chunk.
- The map holds only what the sensor saw, out to 3.5 m. The blind zone (§3) and the annulus (§6b)
  hide objects that the robot did not see on its approach.
- The chunk check treats UNKNOWN as blocked, so the robot walks only the known part of a chunk.
- No lidar publisher sets `rpy` in the frame metadata. So `lidar_to_body` applies the mount rotation
  and the height, and does not level each sweep with the body attitude.
- The step height (0.06 m) is an assumption, not a measurement.
