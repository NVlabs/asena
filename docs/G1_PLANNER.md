# The G1 local planner: a planner on the built-in lidar of the robot

This document describes the design of the local planner that the facade runs (`asena/nav`). The
robot is a Unitree G1 EDU. The lidar is its built-in Livox Mid-360. The planner makes local plans
only, within 10 m. Its map is robot-centric. The SLAM lane gives the pose. The goals come from the
caller: the coding agent's `goto` and `walk`, or a person.

---

## 1. What this is

This is one planner with two entry points:

```python
plan_to_goal(grid, goal_xy)            # a goal         → waypoints
repair_trajectory(poses, grid)         # a proposed path → a safe path
```

Both return body-frame cumulative `(x, y)` waypoints. So each result goes into `follow_path` and
the existing check, truncate and gate ladder without changes. Both use the same map, the same
collision test, the same fallback and the same failure semantics.

## 2. Why not adopt an existing one

| | CMU ADE (what SysNav runs) | SCAN-Planner | this |
|---|---|---|---|
| lineage | DARPA SubT, about 10 years of field use | EGO-Planner / ROG-Map (aerial) | none |
| candidates | precomputed motion-primitive library | gradient-optimised B-spline | A* over the terrain map, plus a gradient repair |
| collision | cell-to-path correspondence table, *lookup* | ESDF-free gradient pushes | a distance field (EDT), *lookup* |
| motion model | differential drive | quadrotor / quadruped | **omnidirectional + decoupled yaw** |
| reference-path input | none | none | **yes** (`repair_trajectory`) |
| runtime | ROS 2 + NUC + base station | ROS 2 | in-process numpy |

SysNav's base autonomy is CMU's stack, vendored without changes. SysNav's own contribution is the
semantic layer above it. So "use SysNav's planner" and "use CMU ADE" are the same choice.

From CMU's stack, the planner takes the fail-safe rule: if no candidate survives the check, nothing
moves. From SCAN-Planner, it takes the ground-robot machinery (§6d). It does not take
SCAN-Planner's optimiser, because that optimiser solves a dynamics problem that SONIC already owns.
At 0.35 m/s over a 10 m horizon, there is no trajectory-smoothness problem left to solve.

Neither stack provides two things. These two things are the reason to build and not to port:

1. **Omnidirectional motion with decoupled yaw.** SONIC takes `(vx, vy, vyaw)` independently. A
   path can strafe around an obstacle and keep the camera on the target at the same time. A
   differential-drive library cannot express this.
2. **A reference-path entry point.** Neither stack accepts a proposed path and makes it safe.

## 3. The map is the hard part

`LocalTerrainMap` is a robot-centric 2.5D grid that moves with the robot. It covers about 10 m at
0.1 m. It is ring-buffered, so motion re-indexes the grid and does not reallocate it.

Each cell holds a ground-z estimate, a max-z, a hit count and a last-seen tick.

- **Traversability** compares `max_z − ground_z` with a step threshold. It does not use the raw
  z. The height above the sensor cannot separate a sub-metre obstacle from a floor: a raw-z
  threshold counts ground returns in a corridor as obstacles. Only the height above the local
  ground can separate them.
- **Occlusion memory**: the map keeps the cells outside the current FOV. The map clears the cells
  inside the FOV that stay unconfirmed for N ticks. This one rule gives both the dynamic-obstacle
  handling and the fail-open fix.

### Why memory is mandatory on this robot

Measured with the robot near-standing, feet loaded, over 60 sweeps: the lidar sits **inverted** on
its mount, dome down, with the sensor +z toward the floor and 6.4° off vertical.

| quantity | rope-supported | **standing (SONIC, feet loaded)** |
|---|---|---|
| up vector (sensor frame) | `[+0.063 −0.091 −0.994]` | `[−0.126 −0.065 −0.990]` |
| body-frame elevation (p1/p99) | −52.3° / +8.3° | **−52.4° / +12.9°** |
| floor height below sensor | 1.258 m | **1.2412 m** |
| floor normal vs IMU up | 0.22° | **0.48°** |
| accel σ | 0.018 | 0.122 (active balance) |

The decomposition of the standing measurement against `lowstate.imu_state.rpy` (body roll +2.23°,
pitch −0.93°) separates the stance from the mount:

| | roll | pitch |
|---|---|---|
| sensor vs gravity | +3.74° | −7.26° |
| body vs gravity | +2.23° | −0.93° |
| **mount vs body** | **+1.51°** | **−6.33°** |

The **−6.33° pitch is the mount constant**. The lidar sits nose-down on the head by about 6°. This
shifts the whole coverage cone. A sensor-vs-gravity fit alone cannot recover this constant. The
subtraction of the body attitude makes the number pose-independent. Without this subtraction, the
stance of the day becomes part of the constant.

Two independent sensors, the accelerometer and the point cloud, agree on the vertical to 0.22°.
This agreement makes the rest of this section trustworthy.

So the blind spot is **overhead**, not underfoot. The lidar sees only +8° above the horizontal. An
obstacle at a height `Δh` above the sensor is invisible inside a range of `Δh/tan 8° ≈ 7·Δh`. A
shelf edge 0.5 m above the lidar disappears within 3.6 m. It stays invisible for the whole approach.

The robot is 1.3 m tall. So this blind zone is exactly at the height of the torso and the head.
This is the collision surface that matters most. So the planner cannot see the objects that are
most likely to hit the upper body of the robot. **Occlusion memory is the only thing that can see
them.** It is not an optional feature.

*Corollary: the extrinsic is not a constant.* The lidar sits on the head. So its height and tilt
change with the posture and the gait phase. A fixed transform is wrong as soon as the robot walks.
Level each sweep with the gravity vector of the IMU instead. The IMU runs at 200 Hz, and the
measurement above checked it to 0.22°.

*Sign convention.* An accelerometer at rest measures the **specific force**, not gravity. The mean
reading points along **+up**. A negated reading flips the frame. The flipped frame reads as "mounted
upright", inverts the FOV, turns the floor into a ceiling, and lets a wall pass as the ground. The
floor fit (`asena/nav/geometry/floor_alignment.py`) derives gravity first and checks the
horizontality, so this error cannot recur.

### Why the pose quality is critical

The memory is only as good as the pose that you fuse with it. SONIC's odometry integrates the leg
kinematics and the foot contacts, and it drifts. Every second of retained map multiplies this drift
into a smeared obstacle field. So the map consumes **LOAM odometry** (`arise_slam_mid360`), not leg
odometry. This is the only component that the planner adopts from SysNav's stack, and it is the
reason that the SLAM lane uses ROS 2.

*Corollary: a robot that hangs on a rope has no foot load.* So its leg odometry is wrong in a way
that is not visible on the screen. Develop against a robot that walks, or against LOAM.

## 4. Split by layer

The SLAM lane is ROS. It runs `livox_ros_driver2` and `arise_slam_mid360` on the Thor's native
ROS 2 Jazzy, behind the ROS-to-ZMQ bridge of `backends/g1_real/slam/` (the `slamlane` unit).
Everything from the terrain map up is pure numpy inside `asena/nav`: the map, the footprint, A* +
repair, the B-spline and the in-flight check. This code runs in-process in the facade
(`backends/g1_mujoco/nav_facade.py`, the `facade` unit). Its unit tests run on the Mac without ROS.

Two hard constraints follow from this split:

- **DDS separation.** ROS Jazzy includes its own `libddsc.so.0`, and this library beats RPATH. So
  the ROS nodes source `/opt/ros/jazzy`, and SONIC and the drive never do.
  `stack_supervisor.dds_env()` strips it at the point of use. See
  `backends/g1_real/SONIC_NATIVE.md`, "THE ONE GOTCHA".
- **One lidar owner.** The lidar unicasts to a single `host:port`. The `slamlane` and `lidar` units
  exclude each other in the supervisor. `slam_lane.sh` refuses to start while another process holds
  the port. See `docs/G1_PERCEPTION_RUNBOOK.md`.

Measured for `LocalTerrainMap.update` on a 100×100 grid at 0.1 m with real 8.6k-point sweeps:
median 2.4 ms, p95 2.6 ms, max 6.5 ms. This is 42× headroom against the 100 ms budget at 10 Hz. So
there is no C++.

## 5. Contract

```python
@dataclass(frozen=True)
class PlanResult:
    waypoints: list[tuple[float, float]]   # cumulative body-frame metres
    goal_yaw: float | None                 # terminal only
    status: str    # planned | clamped | snapped | blocked | goal_unreachable
    length_m: float
    min_clearance_m: float
    n_candidates: int
```

Pinned semantics:

1. If the goal is beyond the horizon, the planner **clamps** it to the boundary along its bearing.
   The caller re-plans at the next tick. The receding-horizon loop belongs to the caller.
2. If the goal is inside an obstacle, the planner **snaps** it to the nearest free cell within
   about 0.5 m. If there is no free cell in that range, the status is `goal_unreachable`.
3. UNKNOWN cells are traversable at a high cost. They are never free and never blocked.
4. The planner **plans only**. It makes no drive calls. The caller still runs `check_path`, and
   the operator's approval gate still applies.

## 6. The parts, measured

### 6a. Rates, and why 50 Hz is wrong

SONIC runs its gait at 50 Hz. So a perception loop at the same rate looks natural. It is not. A
test of it produced a map that was almost empty.

**Measured, same scene, robot at a standstill:**

| sensor rate | obstacles in the map | cloud age |
|---|---|---|
| 10 Hz | mean **470** (413-565) | 24 ms mean, 101 max |
| 50 Hz | mean **46**, min **0** | 10 ms mean, 20 max |

The lidar emits points continuously, about 96k valid points per second. The batch rate of this
stack is 10 Hz. A 50 Hz batch rate delivers the identical throughput in sweeps of one fifth the
size: 1976 points per sweep instead of 9700. The measured rate is 97.6k pts/s in both cases. The
transit loses no information. `build_occupancy` loses it.

**The mechanism.** A polar shadow map with 720 bearing bins carves the free space. A cell nearer
than the first return on its bearing is FREE. With 9700 points, most bins hold a return. With 1976
points, they do not. An empty bin has the horizon `inf`. So the map declares every cell on that
bearing FREE, and the terrain map then clears the remembered obstacles as *contradicted*. Sparser
sweeps do not only add less. They erase.

This is a safety regression that looks like a latency improvement. It is invisible unless you count
the obstacles. The panel still draws, the loop still runs, and the numbers on the screen still move.

**The required rates, until the free-space carve has a fix:**

* **Sensor 10 Hz, loop 10 Hz.** The loop pace must come from a deadline, not from
  `sleep(period)`. See "Loop timing" below.
* A higher sensor rate ALONE is otherwise the good trade: fresher data at no compute cost. Revisit
  it when the free-space carve requires a minimum bin population, or accumulates bins across
  sweeps, before it declares a cell free.

#### The persistent map

The planner adopts SCAN-Planner's architecture, not its numbers. `LocalTerrainMap` caches a
rendered grid per `(pose, half, res)` and clears it on `update()`. So a view stays valid exactly as
long as the sweep that it came from. `OccupancyGrid.dist` is lazy, so the callers share the
distance field too.

Measured on the Thor, for one guard tick:

| | cost |
|---|---|
| new sweep (cold) | **20.49 ms** |
| same sweep (warm) | **0.27 ms** |

0.27 ms is `check_path` alone. The guard tick is a lookup, not a rebuild. So `GUARD_HZ` is 20, to
match SCAN-Planner. Against a 10 Hz sensor, every other tick is free. So 20 Hz costs 208 ms of CPU
per second. An uncached 20 Hz costs 410 ms.

A guard that runs faster than the sensor is useful, although the MAP cannot be fresher. The other
input of the guard is the progress along the chunk. This progress changes continuously while the
robot walks. So the guard notices sooner that the robot has advanced into a blockage that the map
already knew. In this release the in-flight guard only observes: it records and draws its verdicts,
and it stops nothing (`refs/safety.md`).

#### The timer rates of SCAN-Planner

These values come from the source of `wuyi2121/SCAN-Planner`:

| timer | period | rate |
|---|---|---|
| `exec_timer_` -> `execFSMCallback` | 0.01 s | **100 Hz** |
| `safety_timer_` -> `checkCollisionCallback` | 0.05 s | **20 Hz** |
| `fsm/emergency_time_` | none | **1.0 s** |

**SCAN-Planner does not run the map fast. It runs the CHEAP things fast.** The state machine ticks
at 100 Hz because it is pure state logic. The collision check is SCAN-Planner's equivalent of the
in-flight guard of this planner. It runs at 20 Hz and is a sequence of LOOKUPS. It samples the
trajectory at 0.01 s intervals and queries an occupancy grid that the mapping thread maintains
separately.

**The rate is not what differs. The work per tick is.** A guard that rebuilds the occupancy and its
EDT in every tick costs about 76 ms. A request for 50 Hz then gives 13.2 Hz. So the way to a faster
guard is not a faster sensor and not Cython. It is to keep the occupancy and its distance field ON
the terrain map, with one update per sensor frame. Then a guard tick is near the 0.3 ms that
`check_path` measures, and 20 Hz to 50 Hz is free.

SCAN-Planner's `emergency_time_` is 1.0 s. This planner's value is 0.8 s, on purpose. A Go2 moves
much faster than the 0.35 m/s of this robot, so the same window gives the Go2 more metres. Revisit
this value when the speed profile rises.

`TRIP_TICKS` is a COUNT. So the reaction time of the guard swings with the tick rate, and the swing
depends on whether there is anything to react to. A stable 10 Hz is worth more than a nominal 50 Hz
that collapses exactly when it does its job.

**Loop timing.** `time.sleep(period)` at the top of a loop makes the period `period + work`.
Measured: 72 ms of work gave 5.8 Hz, and 16 ms gave 8.7 Hz. Both are exactly `100 + work`. A
deadline-based loop gives 10.1 Hz (p95 101.9 ms). This matters for safety, not for throughput: with
`sleep(period)`, `TRIP_TICKS = 2` meant 344 ms, not 200 ms.

### 6b. Radii

`AGENT_RADIUS_M = 0.35` and `SELF_RADIUS_M = 0.50` live in `asena/nav/map/footprint.py`, the one
place for both. Keep every radius there: a number that appears in several files gets revisited in
some of them only.

From the URDF (59 links, FK on the Thor): the shoulders are at ±0.147 m at the origins. The true
half-width with the shell is about 0.21 m. The legs are at 0.169 m in the standing pose, and at
0.294 m at full stride. Doorway budget: the robot needs 0.70 m against a doorway width of 0.76 m to
0.81 m. This leaves 3 cm to 5 cm on each side, about one grid cell at 0.05 m.

**WARNING:** Do not raise `SELF_RADIUS_M` to 0.70. It stays at 0.50.

Near-field returns at 0.60 m to 0.65 m look like the arms. They are not. The URDF puts the body at
0.40 m nominal, and at 0.53 m only with the arms straight out. The drive pins the upper body while
the robot walks, which prevents that pose. So those returns are the test stand, a support rope or a
person nearby. A radius of 0.70 m deletes genuine obstacles out to 0.70 m. This is fail-dangerous.

The annulus from 0.35 m to 0.50 m is blind *in-sweep*. The memory of the terrain map covers it. The
alternative, `agent ≥ self`, demands about 1.0 m of clearance, and then no doorway passes. Residual
risk: an object that appears inside the annulus without an approach is invisible until it leaves the
annulus.

### 6c. A* + repair, and why not a primitive library

#### Why not a primitive library

A CMU-style motion primitive library has about 256 arcs generated offline. A bitmask
correspondence table rejects the collisions, and the planner selects the best survivor. The
library has a constant runtime and no solver, and it fails safe. This planner does not use one, for
two reasons:

**The optimiser half already exists.** `repair_trajectory` is a CHOMP-style gradient refinement of
a path against a distance field. This IS the core idea of EGO-Planner and SCAN-Planner. For a path
that something else proposes, the repair does the rest. Primitives add machinery to a pipeline that
is complete.

**Primitives are GREEDY for a goal search, and worse than A\*.** A primitive reaches 2.5 m. So a
plan to a goal picks the endpoint with the best alignment to the goal. Put a U-shaped obstacle
between the robot and the goal. The obstacle blocks every primitive that reduces the goal distance.
The primitives that help go backwards first. So the robot walks into the mouth of the U and stops.
A\* searches the whole 10 m map and goes around.

CMU does NOT use the library for the goal search. CMU pairs it with `route_planner` (a visibility
graph) and `far_planner` above it. The library is reactive avoidance UNDERNEATH a route planner.
The bottom half without the top half combines the disadvantages of both. The benefits of
primitives are a constant runtime and kinodynamic feasibility by construction. These benefits are
worth little here: SONIC owns the dynamics, and the robot walks at 0.35 m/s.

#### The design

Both entry points share a map and a checker, but NOT a back half:

    repair_trajectory:  a proposed path -----------------> repair -> smooth -> waypoints
    plan_to_goal:       goal -> A* -> shortcut -> resample -----------> waypoints
    _reroute (guard):   goal -> A* -> shortcut -> resample -> smooth -> waypoints

**`plan_to_goal` has no repair hop.** Across five scenes (gap, slalom, U-trap, clutter, open), a
repair hop after A\* did not apply one time:

    slalom, U-trap   ok=False  "repaired into unknown space"
    clutter          ok=False  "still blocked after descent"
    gap, open        skipped, fewer than 3 waypoints

A\* and `repair_trajectory` disagree about UNKNOWN, and for this use the disagreement has no
resolution. A\* must treat UNKNOWN as traversable at a cost, or the search fails before the robot
leaves its own footprint. The repair treats UNKNOWN as blocked. This is correct for its own job:
the rescue of a proposed path that already collides. In a map that is only partly explored, most
generated paths cross unknown space. So the repair rejects them all.

This loses nothing. The A\* path is collision-free by construction. It prefers clearance through
the comfort term: the measured clearance is 0.70 m through clutter, where a shortest-path A\* gives
0.35 m. The shortcut already removes the staircase that a repair hop smooths.

**A\*** runs over the occupancy of the terrain map. It is 8-connected and EDT-weighted, so it
prefers clearance and does not follow the walls closely. A cell is traversable if the disk of the
robot fits: `dist >= AGENT_RADIUS_M`.

**UNKNOWN is traversable at a high cost, never blocked.** `check_path` treats UNKNOWN as blocked.
This is right for the check of a proposed path, and fatal for the generation of one.

**Shortcut** by line of sight before the resample step. A\* on a grid produces staircase paths. A
repair of those paths asks a smoother to undo discretisation artefacts, not to avoid obstacles.

**Latency.** A pure-Python A\* on a 200×200 grid (40k cells) can take 50 ms to 200 ms, against the
4 ms that the terrain map costs. If it is slow, search on a coarser grid (0.2 m: 2500 cells) and
repair at the full resolution.

#### The output contract: 8 waypoints, at most 0.25 m apart

`plan_to_goal` emits **8 cumulative body-frame waypoints, at most 0.25 m apart**. The constants
are `STEP_M`, `MAX_WP` and `HORIZON_M = 2.0` in `asena/nav/planner/astar.py`. The whole stack below
the planner counts in waypoints of this size:

* `travelled_fraction` and the splice threshold both count in waypoints. A count means a different
  thing if a waypoint can be 3 m or 0.2 m.
* The in-flight guard re-checks the **remaining** waypoints. It has a far coarser handle on a path
  of three long segments than on a path of eight short segments.
* The progress tracking of the drive, and every panel that reads it, count in waypoints too.

So every producer emits this spacing, and **no consumer downstream can tell which producer made a
chunk.**

Two details change the behaviour:

* **The arclength starts at the robot, not at the centre of its cell.** The two differ by up to
  half a cell diagonal (3.5 cm at res 0.05), and the whole error lands in hop one.
* **The final segment can be shorter than the quantum.** A planner that quantises the final segment
  away stops the robot up to 24 cm short of every goal. The bound is a maximum, not a grid.

Beyond `HORIZON_M`, the planner **cuts** the path. It does not compress it. A subsample to fit
restores the coarse spacing that this contract exists to remove. A cut plan comes back with
`truncated` set, and `full_length_m` carries the real distance. So a 2 m chunk toward a 4.3 m goal
never reads as an arrival. The FSM holds the goal and re-plans (`nav_fsm.py`).

**The one exception is `_reroute`.** Its contract is to end where the approved chunk was going. A
chunk can exceed 2 m, so `_reroute` sizes its own horizon to that endpoint. The spacing does not
change: a detour is denser than the standard chunk, never coarser. The approved chunk bounds the
open-loop commitment, not the horizon.

#### The B-spline smoother, and why the planner checks its output

A searched path has hard corners. Measured on a real detour around a person:

    turn angles   0.5  0.1  0.1  0.0  52.9  30.5  0.2  0.0  46.6  45.3   (deg)
    max 52.9, four of ten past 30

The robot takes a corner like this in three steps: it stops, it yaws, and it starts again. So the
detour and the repaired path both get a clamped uniform cubic B-spline. This is SCAN-Planner's last
stage, `UniformBspline` / `evaluateDeBoorT`, and it exists there for the same reason (§6d).
Measured effect: 79° -> 46° on a detour, and 13° -> 8° on a repair, in about 1 ms.

**A B-spline lies INSIDE its corners.** This is exactly the direction that moves a path toward the
object that the corner avoids. The same measured detour had a minimum clearance of 0.350 m against
an agent radius of 0.350 m: no margin at all. So the smoother can silently turn a collision-free
path into one that collides. This happens exactly in the tight spots, where the corner was sharp
*because* the gap was narrow. Measured: a person 0.2 m off-centre gives a curve that cuts to
0.335 m, under the radius.

So `smooth_path` re-checks the clearance and RETURNS THE ORIGINAL if the clearance falls under the
radius. Three more rules follow:

* **Clamped knots**, so that the curve interpolates its first and last control points. The
  contract of `_reroute` is to end where the chunk was going. An unclamped spline falls short, and
  the check rejects it every time.
* **The bounds apply AFTER the smoother.** The endpoint bound and the deviation bound keep a detour
  inside the approval of the operator. So the check must run on the path that the function returns.
  A smoother that runs after the check can move the curve outside a bound that already passed.
* **The cap comes from the length of the curve, not from the input count.** A cap at the input
  count truncates, and the truncation drops the LAST point, the endpoint. Then the check refuses
  the curve, and the smoother never applies to a path that fills its horizon.

The criterion is "the robot still fits", not "the clearance never drops". The second criterion
refuses almost everything. A searched route through a gap sits AT the radius by construction. The
comfort term of A\* is a preference, not a guarantee. The margin exists for the planner to use. A
collision is never acceptable.

The repaired path also re-runs `check_path` after the smoother, because the robot FOLLOWS this
path. `check_path` treats UNKNOWN as blocked, and `clearance` does not. Example: a person 0.3 m
off-centre made the smoother move the path into unknown space, and the planner kept the unsmoothed
repair.

#### Yaw policies

The yaw policies define how the robot FOLLOWS the waypoints, not how the planner chooses them:
`along` (face the travel direction), `hold` (strafe), and `face` (hold a bearing). `face` matters
when the robot sidesteps an obstacle and must keep the object of the task in view.

### 6d. What the planner takes from SCAN-Planner, and what it does not

SCAN-Planner targets quadrupeds: `go2_gait_publisher`, `go2_description`, `go2_kinematic_sim`. But
**its machinery comes from an aerial planner.** Evidence, all from its own tree:

| | |
|---|---|
| `dyn_a_star.cpp` | fully 3D: `Vector3i index`, `dz`, sqrt(3) diagonals, and it interpolates z along the search segments. A quadruped cannot use that axis. |
| `odom_visualization/meshes/` | still contains `hummingbird.mesh`, a quadrotor model |
| `UniformBspline`, `evaluateDeBoorT(t)` | EGO-Planner's time-parameterised spline core |
| FSM state names | EGO-Planner's, verbatim |

So the useful split is **inherited-from-flight** versus **written-for-the-ground**. This split maps
cleanly onto what to adopt:

| adopt: their ground-robot work | decline: the aerial core |
|---|---|
| replan-before-stop, and the `emergency_time_` urgency rule | 3-D A* (this planner is 2-D) |
| the replan FSM and goal persistence | B-spline trajectories as the plan itself |
| `WAIT_TARGET` after an emergency stop | ROG-Map |
| a check of only the first 2/3 of the trajectory | their controller (SONIC owns locomotion) |
| `adjustGlobalTargetIfOccupied` (this planner's `_snap`) | C++ (measured, no benefit at these rates) |

**On iteration.** This planner is not iteration-free: `repair_trajectory` is a CHOMP-style gradient
descent with 40 iterations. The distinction is where the iteration is useful:

- SEARCH if you author the path. A* computes the optimum on the discretisation directly, with no
  convergence test.
- OPTIMISE if you inherit a path whose shape must stay, such as a path that something else
  proposed.

EGO-Planner always inherits, and it must satisfy the thrust and acceleration limits that a
quadrotor has. SONIC owns the dynamics of this robot.

### 6e. Extraction: `asena/nav` as a standalone planner

The package is self-contained: **it has no imports outside `asena.nav`, and numpy is its only
third-party dependency**. To lift the directory out as a `g1_planner` distribution is a move and a
pyproject, not a refactor.

One careless import can end this property, and the failure is silent: the code still works here,
but it is no longer liftable. So `tests/test_nav_boundary.py` enforces the property:

- No foreign imports, and no `from asena.<anything-but-nav>`.
- The mcap import is lazy, so that an extracted package installs without the dependencies of the
  bag reader.
- The test pins the third-party set to exactly `{numpy}`, so that growth of the set is a decision
  and not a side effect.

The public API is in `asena/nav/__init__.py`. The two entry points are
`plan_to_goal(grid, (x, y))` and `repair_trajectory(poses, grid)`. Both return body-frame
cumulative waypoints.

Every comparable planner needs a ROS graph. SysNav vendors CMU's stack and wants a NUC plus a base
station. SCAN-Planner is a colcon workspace. This planner runs from `(N,3) points plus an SE(2)
pose`.

## 7. Open questions

- The return range indoors: median 2.19 m, p95 10.70 m, max 51.2 m. So a 10 m horizon captures
  about 95 % of the returns. Today there are two grids: 10 m @ 0.1 m for the terrain map, and
  3.5 m @ 0.05 m for the final footprint check. One grid for both is not measured yet.
- Return density: 52 % of the beams come back empty indoors. So budget about 96k valid pts/s, not
  the 200k that the spec sheet implies.
- The step-over height of the robot. The assumed value is a conservative 0.05 m until a measurement
  exists.
- The lidar mount height comes from the floor fit (1.24 m standing), not from a tape. The ground
  segmentation uses this height as its reference.
