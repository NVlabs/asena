# Capra: command runner for the G1 + Jetson Thor coding-agent stack.
# Usage: just <recipe>       List all: just --list
#
# Organization: the laptop-side core recipes live here (install, test, lint);
# the robot recipes are imported from just/ (imports share one namespace —
# `just <recipe>` works the same for all):
#   just/g1.just        install-g1: the G1 MuJoCo model assets (GR00T's g1 +
#                       Menagerie's unitree_g1) the upper-body validator and the
#                       twin need
#   just/g1-real.just   The real G1 + Jetson Thor: bring-up (groot-up), sync,
#                       operator modes (groot-mode), deck, recordings, diagnostics
# The robot side is installed on the Thor: docs/DEPLOYMENT_G1_THOR.md.
# First: `just fly-sync`, then `just install-g1`.

import 'just/g1.just'
import 'just/g1-real.just'

# Default: show available recipes
default:
    @just --list

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------

# THE laptop venv: every extra a robot session touches (dev, web for the deck,
# viz for rerun, bags for the recorder/replay, mcp for the MCP endpoint). Run
# after a pull.
fly-sync:
    uv sync --extra dev --extra web --extra viz --extra bags --extra mcp

# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

# Run all unit tests
test:
    uv run pytest tests/ -v

# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

# Fault injection — the gate a platform tag must pass.
# Offline half runs anywhere and is also a test; --live induces refusals
# against a running stack (motion-free: it asks the drive to refuse).
faults *ARGS:
    uv run python scripts/eval/fault_injection.py {{ARGS}}

# ---------------------------------------------------------------------------
# Lint / Format
# ---------------------------------------------------------------------------

# Lint
lint:
    uv run ruff check .

# Format
fmt:
    uv run ruff format .

# Lint + auto-fix
fix:
    uv run ruff check --fix .
