# Tests

This document tells you how to run the tests. Everything here runs on the Mac with no robot and no
GPU. The robot-side checks (`just groot-preflight`, `just groot-drift`, the sensor probes) are in
`docs/DEPLOYMENT_G1_THOR.md`.

```bash
just install-g1      # one time: the robot model assets that the model tests need
just test            # uv run pytest tests/ -v     — the unit suite
just lint            # uv run ruff check .
just fmt             # uv run ruff format .
```

## What the suite pins

- `tests/device/` covers the device server that the coding agent talks to. It covers the `raw`
  toolset and its 17 tools (26 with the twin), and the names that the agent must never see. It also
  covers the head camera, the grippers, the grasp lane and the twin tools.
- `tests/coding_agent/` covers the agent harness, the preamble, the agent's workspace, the mode check
  and the bring-up recipes.
- `tests/test_mode_units.py`, `tests/coding_agent/test_mode_check.py`,
  `tests/coding_agent/test_bring_up_recipes.py` and `tests/test_mode_surfaces.py` pin the mode
  contract. The supervisor's unit table, the two recipes and `scripts/g1/mode_check.py` must agree
  on the states (`down`, `platform`, `coding_agent`, `MIXED`). They must also agree on the one guarded
  unit, `device`.
- The facade tests pin the motion authority: the token gate, the proposal and card lifecycle, the
  halt epoch, the walk legs and the lane gate for arm and jaw cards. Examples:
  `tests/test_facade_*.py`, `tests/test_campaign*.py`, `tests/test_authority.py`,
  `tests/test_leg_go.py`.
- The drive tests (`tests/test_drive_*.py`, `tests/test_battery_floor.py`) pin the drive's stop
  tiers, the keep window, the battery floor and the gripper gateway.
- `tests/test_grasp_*.py` and `tests/test_grasp_thor_install.py` cover the grasp planner, the poster,
  the agent's grasp tools and the installer offline. They run against recorded looks under
  `data/grasp_debug/` where present. Otherwise those tests skip.
- `tests/twin/` and `tests/test_twin_*.py` cover the twin.

## Tests that read the documents

These tests assert phrases in the documents. If you change a document, run them:

- `tests/test_refs.py`, `tests/test_refs_grasp.py`, `tests/test_refs_head_camera.py`,
  `tests/test_refs_tracking_guidance.py`: the files under `refs/` (what the coding agent reads), the
  cookbook and `docs/WIRE.md`.
- `tests/device/test_no_tool_name_leaks.py`: no file under `refs/` names a tool that the agent does
  not have.
- `tests/test_yam_gripper_model.py`, `tests/test_model_floor.py`: the numbers in `refs/robot.md` and
  `refs/robot/` that the robot model computes.
- `tests/test_gripper_can_tooling.py`: `backends/g1_real/grippers/README.md`.
- `tests/test_head_oak_units.py`: the head-camera sections of `docs/WIRE.md`.
- `tests/test_mode_surfaces.py`: `refs/attendant_protocol.md`.
- `tests/coding_agent/test_bring_up_recipes.py`: the bring-up steps in `CLAUDE.md`.
- `tests/test_grasp_thor_install.py`: `docs/GRASP_PERCEPTION.md`.

## The MuJoCo model

Tests that use the MuJoCo model need the G1 assets: GR00T's public g1 assets and Menagerie's
`unitree_g1`. Both are in `.gitignore`. `mujoco` itself is in the `dev` extra.

```bash
just install-g1                       # fetches both into backends/g1_mujoco/assets
uv run pytest -q tests/device/test_head_look.py
```

Without the assets, the model tests fail with `g1_with_yam.xml is missing`.

The head-camera test files run one per process when you run them alone. The command is
`uv run --no-sync python -m pytest -q -p no:cacheprovider <file>`:

- `tests/test_oak_geometry.py`, `tests/test_head_oak_calib.py`, `tests/test_head_calib.py`,
  `tests/test_head_calib_install.py`, `tests/test_head_oak_server.py`, `tests/test_head_oak_units.py`
- `tests/device/test_raw_oak.py`, `tests/device/test_head_look.py`, `tests/device/test_point_to_3d.py`,
  `tests/device/test_gripper_overlay.py`, `tests/device/test_grasp_preview.py`
- `tests/test_deck_head_camera.py`, `tests/test_facade_grasp_picture.py`,
  `tests/test_flight_recorder.py`

Four test files are timing-sensitive under heavy parallel load and pass when you run them alone:
`tests/test_stack_client.py`, `tests/test_head_calib_web.py`, `tests/test_deck_head_camera.py` and
`tests/test_floor_alignment_edge_cases.py`.

## Lint

The `ruff` configuration is in `pyproject.toml`: the rule sets E, F, I and UP, and a line length of
100. The tree carries long-line debt in some files. The rule for new code is zero new F-class
findings (`uv run ruff check . --select F`).
