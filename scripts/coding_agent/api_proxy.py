#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An allow-listed HTTPS CONNECT proxy on loopback — the jailed user's only road to the model API.
The nftables jail lets `asena-agent` reach 127.0.0.1:5580 (the device) and,
with this, 127.0.0.1:3128; nothing else. The proxy runs as the OPERATOR user (unitree), which has
the network, and only tunnels `CONNECT host:443` for hosts on the allow list. Every refusal is
logged with the host asked for. No request bodies are inspected: TLS stays end to end.

    python api_proxy.py [--port 3128] [--allow chatgpt.com --allow openai.com ...]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import threading

log = logging.getLogger("api-proxy")
DEFAULT_ALLOW: tuple[str, ...] = (
    "chatgpt.com",
    "openai.com",
    "oaistatic.com",
    "oaiusercontent.com",
)
ALLOWED_PORTS = (443,)


def host_allowed(host: str, allow=DEFAULT_ALLOW) -> bool:
    """`api.openai.com` matches `openai.com`; `evil-openai.com` does not."""
    h = host.lower().strip(".")
    return any(h == a or h.endswith("." + a) for a in allow)


class AllowlistProxy:
    def __init__(self, host: str = "127.0.0.1", port: int = 3128, allow=DEFAULT_ALLOW) -> None:
        self.host, self.port, self.allow = host, port, tuple(allow)
        self.server: asyncio.AbstractServer | None = None
        self.refused: list[str] = []
        self.tunnels = 0

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:  # noqa: BLE001
            writer.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin1", "replace")
        parts = line.split()
        if len(parts) < 2 or parts[0].upper() != "CONNECT" or ":" not in parts[1]:
            writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            log.warning("refused non-CONNECT %r from %s", line[:80], peer)
            return
        host, _, port_s = parts[1].rpartition(":")
        try:
            port = int(port_s)
        except ValueError:
            port = -1
        if port not in ALLOWED_PORTS or not host_allowed(host, self.allow):
            self.refused.append(f"{host}:{port}")
            writer.write(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            log.warning("refused CONNECT %s:%s from %s", host, port, peer)
            return
        try:
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            log.warning("upstream %s:%s failed: %s", host, port, exc)
            return
        self.tunnels += 1
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()

        async def pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while True:
                    chunk = await src.read(65536)
                    if not chunk:
                        break
                    dst.write(chunk)
                    await dst.drain()
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    dst.close()
                except Exception:  # noqa: BLE001
                    pass

        await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer))

    async def serve(self) -> None:
        self.server = await asyncio.start_server(self._handle, self.host, self.port)
        async with self.server:
            await self.server.serve_forever()


class ProxyThread:
    """The proxy on its own event loop in a daemon thread; `close()` stops it."""

    def __init__(self, host: str, port: int, allow=DEFAULT_ALLOW) -> None:
        self.proxy = AllowlistProxy(host, port, allow)
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="api-proxy")

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)

        async def main() -> None:
            self.proxy.server = await asyncio.start_server(
                self.proxy._handle, self.proxy.host, self.proxy.port
            )
            self.ready.set()
            async with self.proxy.server:
                await self.proxy.server.serve_forever()

        try:
            self.loop.run_until_complete(main())
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            self.error = exc
            log.error("proxy stopped: %s", exc)
            self.ready.set()

    def start(self) -> ProxyThread:
        """Start, and REFUSE to look alive when the bind failed: an EADDRINUSE (another harness
        still in its reflection) must not return a live-looking object whose port points at the
        other process's proxy, or at nobody."""
        self.thread.start()
        self.ready.wait(5.0)
        if self.proxy.server is None:
            raise RuntimeError(
                f"model API proxy could not bind {self.proxy.host}:{self.proxy.port}: "
                f"{self.error or 'no answer from the proxy thread in 5 s'}"
            )
        return self

    @property
    def port(self) -> int:
        srv = self.proxy.server
        return srv.sockets[0].getsockname()[1] if srv and srv.sockets else self.proxy.port

    def close(self) -> None:
        def _stop() -> None:
            if self.proxy.server is not None:
                self.proxy.server.close()
            for t in asyncio.all_tasks(self.loop):
                t.cancel()

        try:
            self.loop.call_soon_threadsafe(_stop)
        except RuntimeError:
            pass


def start_in_thread(host: str = "127.0.0.1", port: int = 3128, allow=DEFAULT_ALLOW) -> ProxyThread:
    return ProxyThread(host, port, allow).start()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3128)
    ap.add_argument(
        "--allow", action="append", default=None, help="allowed host suffix (repeatable)"
    )
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    allow = tuple(a.allow) if a.allow else DEFAULT_ALLOW
    log.info("allow-listed CONNECT proxy on %s:%d for %s", a.host, a.port, ", ".join(allow))
    asyncio.run(AllowlistProxy(a.host, a.port, allow).serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
