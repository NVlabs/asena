"""D19: only processes ON the robot may propose motion. The facade's
full-authority agent socket binds loopback by default; the write path stays the
token-gated nav socket, which also serves reset_map for RESET WORLD
(`just groot-slam-reset`)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))


def _src() -> str:
    return (REPO / "backends/g1_mujoco/nav_facade.py").read_text()


def test_agent_socket_binds_loopback_by_default():
    src = _src()
    m = re.search(r'add_argument\("--socket-tcp-bind",\s*default="([^"]+)"', src)
    assert m and m.group(1) == "127.0.0.1", "the proposer socket must default to loopback"
    assert 'sock.bind(f"tcp://0.0.0.0:{args.socket_tcp}")' not in src
    assert 'sock.bind(f"tcp://{args.socket_tcp_bind}:{args.socket_tcp}")' in src


def test_a_network_bind_is_logged_as_the_exception_it_is():
    assert "NETWORK-EXPOSED full-authority socket" in _src()


def test_reset_map_is_a_nav_write_and_still_token_gated():
    import nav_facade as nf
    assert "reset_map" in nf.NAV_WRITE
    assert "reset_map" in nf.TOKEN_REQUIRED
    # the read-only probe must NOT have gained a write
    assert "reset_map" not in nf.PROBE_OK


def test_probe_and_nav_sockets_stay_network_bound():
    """The deck (a browser on the Mac) reaches the robot through these two;
    loopback-only applies to the full-authority socket alone."""
    src = _src()
    assert 'probe.bind(f"tcp://0.0.0.0:{args.probe_port}")' in src
    assert 'nav_sock.bind(f"tcp://0.0.0.0:{args.nav_port}")' in src


def test_the_reset_path_uses_the_nav_socket():
    """RESET WORLD is scripts/g1/slam_reset.py: the token-gated reset_map on the nav socket.
    The deck relays no reset of its own."""
    sr = (REPO / "scripts/g1/slam_reset.py").read_text()
    assert 'default=5568' in sr and '"token": _token()' in sr
    assert '{"action": "reset_map", "params": {"token": _token()}}' in sr
    from asena.web.g1_real_viewer import _NAV_ACTIONS
    assert "reset_map" not in _NAV_ACTIONS
