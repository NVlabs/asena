"""Locate unitree_sdk2_python and the robot's DDS interface, per machine.

Neither is the same on every robot: the SDK checkout lives under different
roots (SDK_CANDIDATES), and the NIC name differs between Thors (enP8p1s0 on
one, enP2p1s0 on another).

Rather than hardcode either, resolve: env override first, then the known
layouts, then give up with a message that names what was searched.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#: Checked in order. ASENA_UNITREE_SDK wins if set. "~/asena" is the default ASENA_HOME of the
#: robot's user; the second is the GR00T-WholeBodyControl clone that the twin installer makes.
SDK_CANDIDATES = (
    "~/asena/unitree_sdk2_python",
    "~/asena/asena/backends/gear_sonic/GR00T-WholeBodyControl/external_dependencies/unitree_sdk2_python",
    "~/GR00T-WholeBodyControl/external_dependencies/unitree_sdk2_python",
    "~/unitree_sdk2_python",
)

#: The G1's internal wired switch. deploy.sh resolves "real" the same way.
ROBOT_SUBNET = "192.168.123."


def resolve_sdk() -> str:
    """Absolute path to unitree_sdk2_python, or raise with what was tried."""
    env = os.environ.get("ASENA_UNITREE_SDK")
    cands = ([env] if env else []) + list(SDK_CANDIDATES)
    for c in cands:
        p = Path(c).expanduser()
        if (p / "unitree_sdk2py").is_dir():
            return str(p)
    raise FileNotFoundError(
        "unitree_sdk2_python not found. Set ASENA_UNITREE_SDK, or place it at "
        "one of: " + ", ".join(cands))


def add_sdk_to_path() -> str:
    """Put the SDK on sys.path (idempotent) and return where it was found."""
    sdk = resolve_sdk()
    if sdk not in sys.path:
        sys.path.insert(0, sdk)
    return sdk


def resolve_iface(explicit: str = "") -> str:
    """The NIC on the robot's 192.168.123.x switch.

    A hardcoded name (enP8p1s0 on one Thor) silently fails on a Thor whose NIC
    is named differently (enP2p1s0) — DDS then binds an interface with no robot
    on it and simply never receives, which looks like a dead robot rather than a
    misconfiguration.
    """
    if explicit:
        return explicit
    try:
        out = subprocess.run(["ip", "-br", "addr"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001 — fall through to the error below
        out = ""
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and any(a.startswith(ROBOT_SUBNET) for a in parts[2:]):
            return parts[0]
    raise RuntimeError(
        f"no interface found on {ROBOT_SUBNET}0/24 — is the robot link up? "
        "Pass --iface to override.")


if __name__ == "__main__":
    # Self-test: run this ON a robot to confirm the DDS prerequisites resolve
    # before drive_server tries to use them at startup.
    ok = True
    try:
        print("  sdk:  ", add_sdk_to_path())
    except Exception as e:  # noqa: BLE001
        print("  sdk:   FAIL —", e)
        ok = False
    try:
        print("  iface:", resolve_iface())
    except Exception as e:  # noqa: BLE001
        print("  iface: FAIL —", e)
        ok = False
    for mod in ("unitree_sdk2py", "cyclonedds"):
        try:
            __import__(mod)
            print(f"  {mod}: OK")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod}: FAIL — {type(e).__name__}: {e}")
            ok = False
    raise SystemExit(0 if ok else 1)
