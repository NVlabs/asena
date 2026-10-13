"""The allow-listed CONNECT proxy — tunnels only to allowed hosts on 443, refuses the
rest."""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/coding_agent"))
import api_proxy  # noqa: E402


def test_host_allowlist_is_suffix_exact():
    assert api_proxy.host_allowed("api.openai.com")
    assert api_proxy.host_allowed("chatgpt.com") and api_proxy.host_allowed("Auth.OpenAI.com")
    assert not api_proxy.host_allowed("evil-openai.com")
    assert not api_proxy.host_allowed("openai.com.attacker.net")
    assert not api_proxy.host_allowed("127.0.0.1") and not api_proxy.host_allowed("192.168.123.166")


def _connect_via(proxy_port: int, target: str) -> bytes:
    s = socket.create_connection(("127.0.0.1", proxy_port), timeout=5)
    s.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = s.recv(4096)
        if not chunk:
            break
        head += chunk
    return head, s


def test_proxy_tunnels_allowed_hosts_and_refuses_others():
    # an echo server standing in for the model API, allowed under the name 'localhost'
    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(b"echo:" + data)
        await writer.drain()
        writer.close()

    loop = asyncio.new_event_loop()
    echo_srv = loop.run_until_complete(asyncio.start_server(echo, "127.0.0.1", 0))
    echo_port = echo_srv.sockets[0].getsockname()[1]
    import threading

    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    api_proxy.ALLOWED_PORTS = (443, echo_port)  # the test's stand-in port
    px = api_proxy.start_in_thread("127.0.0.1", 0, allow=("localhost",))
    try:
        head, s = _connect_via(px.port, f"localhost:{echo_port}")
        assert head.startswith(b"HTTP/1.1 200")
        s.sendall(b"hello")
        assert s.recv(100) == b"echo:hello"
        s.close()
        head, s = _connect_via(px.port, "api.openai.com:443")  # not on this test's list
        assert head.startswith(b"HTTP/1.1 403")
        s.close()
        head, s = _connect_via(px.port, f"localhost:{echo_port + 1}")  # allowed host, wrong port
        assert head.startswith(b"HTTP/1.1 403")
        s.close()
        assert px.proxy.tunnels == 1 and len(px.proxy.refused) == 2
    finally:
        px.close()
        loop.call_soon_threadsafe(loop.stop)
        api_proxy.ALLOWED_PORTS = (443,)


def test_start_refuses_to_look_alive_when_the_port_is_taken():
    """Another harness still in its reflection holds 3128: the new one must FAIL, not hand its
    jailed Codex a proxy address that is somebody else's (or nobody's)."""
    import pytest

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match="could not bind"):
            api_proxy.start_in_thread("127.0.0.1", port)
    finally:
        s.close()
