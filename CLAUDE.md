<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CLAUDE.md

This file gives guidance to Claude Code for work in this repository: the real-robot system of
ASENA (<https://research.nvidia.com/labs/gear/asena/>), in which a jailed coding agent operates a Unitree G1 humanoid
with a Jetson AGX Thor. Every motion is a card that a person approves on the deck.

## Read first

- `README.md`: what the repo is, how it works, the layout
- `docs/DEPLOYMENT_G1_THOR.md`: the Thor, the network, the deck, the troubleshooting. Its §1 is the
  safety model
- `docs/CODING_AGENT_COOKBOOK.md`, `docs/CODING_AGENT.md`: running the coding agent, and its design
- `docs/GRASP_PERCEPTION.md`: the grasp lane
- `docs/WIRE.md`: the ZMQ port and topic map. Change a format there first
- `docs/TESTING.md`: `just test`, `just lint`, and what the core suite covers
- `refs/README.md`: what the coding agent reads at run time, and the rule for what belongs there

## Layout

- `asena/`: the installable package (Python 3.12). `device/` holds the device server and the coding
  agent's tools. `web/` holds the deck (`g1_real_viewer.py`, `static/g1_agent_deck.html`) and the
  bag replay. `nav/` holds the terrain map and the planners. Also `sensors/`, `twin/`, `eval/`,
  `utils/`.
- `backends/g1_real/`: what runs on the Thor. `stack_supervisor.py` holds the unit allowlist.
  `sonic/` holds the drive and the safety chain. Also `stream/`, `slam/`, `grippers/`, `head_calib/`,
  `grasp/` (planner, poster, corrections), `SONIC_NATIVE.md`.
- `backends/g1_mujoco/`: `nav_facade.py` (planning, guard, cards, the token gate), the joint map and
  the robot model assets (`just install-g1`).
- `scripts/g1/`: the tools on the Thor (`stack_ctl.py`, `mode_check.py`, `thor_agent_jail.sh`, the
  recorder, the twin tools). `scripts/coding_agent/`: the agent harness (`run_agent.py`,
  `run_agent_codex.py`). Also `scripts/eval/` and `scripts/motion_library/`. See `scripts/README.md`.
- `asena_vln/`: ASENA-VLN inference (the model wrapper, the walker, `run_r2r_episode.py`). It runs
  in its own Python 3.9 env with Habitat-sim 0.2.4, not in the `asena` venv. See its README.
- `refs/`: the frozen facts that the coding agent reads. Its day-zero workspace is
  `refs/workspace_template/`.
- `just/g1-real.just`: the `groot-*` recipes. `just/g1.just`: the robot model. `justfile`: the core.

## Setup and commands

```bash
just fly-sync          # uv venv with every extra (dev web viz bags mcp)
just install-g1        # the robot model assets: GR00T's g1 + Menagerie unitree_g1
just test · just lint · just fmt
just --list            # every recipe; each groot-* recipe prints the command it runs
```

The recipes reach the Thor through environment variables: `ASENA_THOR_HOST` (the ssh alias, default
`thor`), `ASENA_THOR_IP` (default `192.168.123.166`), `ASENA_HOME` (default `/home/unitree/asena`),
`ASENA_ROOT`, `ASENA_PY`, `ASENA_DDS_PY`. `docs/DEPLOYMENT_G1_THOR.md` §2.2 lists them all.

## The robot

- The Thor runs the code of the last rsync. After a change, run `just groot-sync-all`. Then restart the
  unit that carries the change (`uv run python scripts/g1/stack_ctl.py restart <unit>`). Then run
  `just groot-drift`.
- Modes: `just groot-mode coding_agent | none`. `coding_agent` starts the unit `device` (toolset
  `raw`). `none` stops it and leaves the platform.
- Start the stack after a reboot:
  1. Run `just groot-up none`.
  2. Run `just groot-mode coding_agent`. (`just groot-up` alone does both.)
  3. For a grasp, run `just groot-oak-up stereo`, `just groot-gripper-service motion [left]`,
     `just groot-gripper home <side>` and `just groot-gripper open <side> --width-mm 26`.
  4. Open the deck: `just groot-deck-open`.

  A person starts SONIC. The robot moves only if ARM is on at the deck.
- Approve the coding agent's cards on the deck. GO is a 250 ms hold. A chain card lives 30 s.
- **WARNING:** Never override the 20 % battery floor. Never return the arm to idle without consent.
  The jaws open only inside a grasp. They rest at 26 mm. A width of 20 mm freezes the motor.
- Never commit a key, the gate token (`~/.asena/gate_token` on the Thor, pulled with
  `just groot-token-pull`, passed as `ASENA_TOK`), a wifi passphrase or a sudo password. The operator
  runs sudo on the Thor by hand (`ssh -t <thor> 'sudo …'`).

## Conventions

- The tests pin the behaviour. If you change a behaviour on purpose, change its test in the same
  commit and say why.
- `refs/` is agent-facing: keep it frozen, short and factual. `tests/test_refs.py` checks it.
- Reviews: prefer an independent read-only review before you merge anything that touches motion
  authority (the drive, the facade's token gate and guard, the supervisor's guarded unit).
