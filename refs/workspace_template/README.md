<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# workspace/: the agent's own files

This directory holds the files of the coding agent. The agent can only read
the platform code and `refs/`. The directory is under git, with the git
directory kept OUTSIDE it (`scripts/coding_agent/workspace_git.py`). So the
agent can edit files freely, but it cannot rewrite history. Day zero is the
`day0` tag.

- `notes.md`: lessons to keep.
- `normal.md`: the model of what this floor looks like if nothing is wrong.
- `skills/`: compiled procedures (Python that imports `asena.device.client`).
- `proposals/`: platform bugs for a person.
- `scratch/`: disposable files.
