# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import 'just/g1.just'
import 'just/g1-real.just'

# Show the available recipes
default:
    @just --list

# The Mac's uv venv with every extra (dev, web, viz, bags, mcp); run it after a pull
fly-sync:
    uv sync --extra dev --extra web --extra viz --extra bags --extra mcp

# Run all unit tests
test:
    uv run pytest tests/ -v

# Run the fault-injection tests
faults *ARGS:
    uv run python scripts/eval/fault_injection.py {{ARGS}}

# Lint
lint:
    uv run ruff check .

# Format
fmt:
    uv run ruff format .

# Lint and auto-fix
fix:
    uv run ruff check --fix .
