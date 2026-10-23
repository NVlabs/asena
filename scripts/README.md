<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# scripts/

This document lists the scripts of the repository. The installers are at the root. The tool
directories group the tools by job. `just groot-sync-all` syncs everything that the robot needs to the
Thor. The recipe lists exactly which directories travel.

## Installers and shared tools

| Script | What | Run by |
| --- | --- | --- |
| `install_g1.sh` | The robot model assets: GR00T's public g1 assets and Menagerie's `unitree_g1`, both in `.gitignore`. The upper-body validator, the head calibration and the twin need them | `just install-g1` |
| `install_gear_sonic.sh` | The pinned GR00T-WholeBodyControl clone and its sim venv. `scripts/g1/twin_install.sh` uses the same pin for the twin on the Thor | by hand (`just groot-twin-install` runs `twin_install.sh`) |
| `groot_preflight.sh` | The read-only readiness check of the Thor: the link, the SONIC deploy tree and its DDS filter, the venv dependencies, ports 5556/5557, the live processes, the 360 camera, the disk | `just groot-preflight` |
| `g1_real_sync.sh` | The rsync primitive behind `just groot-sync*` | the recipes |

## g1/: the real robot (synced to the Thor)

The sidecars of the stack and the tools of the operator:

| Script | What |
| --- | --- |
| `stack_ctl.py` | Start, stop, restart, tail or status of any supervisor unit (the deck's STACK tab uses the same supervisor API) |
| `mode_check.py` | Derives the mode (`down`, `platform`, `coding_agent`, `MIXED`) from what runs. `just groot-mode` and the deck's MODE pill read it |
| `deploy_check.py`, `stamp_sync.py` | The deployment evidence: whether the Thor runs this checkout and whether the processes restarted after the sync (`just groot-drift`) |
| `drive_ctl.py` | The deck's ARM, START, STOP and HALT buttons, typed from a terminal on the Thor, with the gate token that a person holds |
| `thor_agent_jail.sh`, `jail/` | The agent jail: the jailed users, the seccomp exec wrapper (`jail/asena_agent_exec.c`), the egress firewall and the shared root `/srv/asena_agent` (sudo, one time). `jail/agent_jail_probe.py` is the hostile probe (`just groot-agent-jail-probe`) |
| `flight_recorder.py` | The bag recorder behind the deck's REC button |
| `stt_service.py`, `mic_capture.py` | Speech to text (the `stt` unit) and the microphone capture behind the `listen` tool |
| `net_status.py`, `wire_check.py`, `camera_check.py`, `map_health.py`, `slam_pose_watch.py`, `slam_reset.py`, `rerun_deck.py` | Diagnostics and tools that the recipes run |
| `facade_soak.py` | The soak test of the facade after any change to threads or sockets (`just groot-soak`) |
| `twin_*.py`, `twin_install.sh` | The physics twin on the Thor |
| `grasp_sync.sh`, `install_grasp_thor.sh` | The models and the venvs of the grasp lane on the Thor (SAM, GraspGenX) |

## coding_agent/: the agent harness (synced to the Thor)

`run_agent.py` is the program that START TASK on the deck starts. It builds the preamble with
`preamble.py`: the brief, the agent's notes and its skills. It runs the Claude Agent SDK session
inside the jail (`harness.py`). It relays verdicts and notes from the deck. When the task ends, it
commits the agent's workspace (`workspace_git.py`).

`run_agent_codex.py` is the same harness on Codex. `api_proxy.py` is the allow-listed proxy that is
the jailed agent's only route to its model API, and `codex_jail_login.sh` logs the jailed user in to
Codex. `measure_robot.py` measures the MuJoCo model. The design is in `docs/CODING_AGENT.md`. The
instructions to run it are in `docs/CODING_AGENT_COOKBOOK.md`.

## eval/: the offline scorer and the fault gate (synced to the Thor)

`bag_eval.py` scores a recorded bag. `fault_injection.py` is the refusal gate (`just faults`).
`campaign_latency.py` reads the bag of a coding-agent task and reports where the time went per
`goto` card: thinking, GO, drive jobs, arrival.

## motion_library/: saved upper-body motions

This directory holds the tools that build the clips that the drive can replay, test them in the
MuJoCo model and render them. The clips are in `refs/robot/motions/`.
