# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The device layer: one toolbox, two surfaces, zero authority.

The coding agent (Claude Code over MCP) and its workspace skills
(`from asena.device.client import Robot`, over HTTP) call the SAME tool
implementations through one long-running server on the Thor (the `device`
unit in coding_agent mode). Every call:

  - reaches the robot only through the facade sockets it wraps —
    proposals carry no authority (a person's GO executes), stops are always
    allowed, and the escalation verbs it never sends are token-gated at the
    facade anyway;
  - is emitted on the `/operator/events` PUB lane the flight recorder taps —
    the record a human reads after the task, unforgeable by the callers;
  - returns backend refusal prose VERBATIM — the honest feedback the agent
    learns from.
"""
from asena.device.config import DeviceConfig

__all__ = ["DeviceConfig"]
