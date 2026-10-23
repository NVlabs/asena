<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tests

This document tells you how to run the tests. The suite runs on the Mac with no robot and no GPU.
The robot-side checks (`just groot-preflight`, `just groot-drift`, the sensor probes) are in
`docs/DEPLOYMENT_G1_THOR.md`.

```bash
just install-g1      # one time: the robot model assets that the validator tests need
just test            # uv run pytest tests/ -v
just lint            # uv run ruff check .
just fmt             # uv run ruff format .
```

## The core suite

The suite is small on purpose. It pins the promises of the safety model and the tool surface that
the documents describe.

| Area | Tests |
|---|---|
| Motion authority: the token gate, HALT, the escalation verbs, the fault table | `test_authority.py`, `test_facade_enforcement.py`, `test_facade_threads_and_halt.py`, `test_fault_injection.py` |
| The drive: the battery floor, no SONIC start from the stack, the keep window, the way home of the arms, the gripper gateway | `test_battery_floor.py`, `test_drive_external_sonic.py`, `test_drive_keep_window.py`, `test_drive_arm_recover.py`, `test_drive_gripper_gateway.py` |
| The modes and the one guarded unit, `device` | `test_mode_units.py` |
| The agent jail and its egress | `test_jail_script.py`, `test_jail_launch.py`, `test_jail_probe.py`, `test_jail_agent_exec.py`, `test_api_proxy.py` |
| The agent's surface: the device server, the tools, the upper-body validator, the two harnesses | `device/test_server.py`, `device/test_toolbox.py`, `device/test_upper_body_validate.py`, `coding_agent/test_coding_agent_harness.py`, `test_codex_harness.py` |
| Core parts: the gripper model, the planner, the SONIC wire, the map frame | `test_gripper_core.py`, `test_astar.py`, `test_sonic_wire.py`, `test_agent_frame.py` |
| The agent's references in `refs/` | `test_refs.py` |
| ASENA-VLN without the model: the frames, the prompt, the decoding, the walker | `test_asena_vln.py` |

`tests/test_jail_agent_exec.py` builds the seccomp wrapper in a Docker container. Without Docker,
it skips. The validator tests need the robot model: without `just install-g1`, they skip.

If you change a behaviour on purpose, change its test in the same commit.

## Lint

The `ruff` configuration is in `pyproject.toml`: the rule sets E, F, I and UP, and a line length of
100. The tree carries long-line debt in some files. The rule for new code is zero new F-class
findings (`uv run ruff check . --select F`).
