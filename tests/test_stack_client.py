"""StackClient must fail FAST when the supervisor is not running.

The failure this pins: a 20 s RCVTIMEO, a serialising lock, and the deck's
5 s poll turned a merely-absent supervisor into an unbounded queue of pinned
asyncio.to_thread workers — after a few minutes every threaded endpoint in
the viewer waited behind dead stack polls and the deck reported "signal
timed out" on whatever the operator clicked. Measured live at 120-215 s per
/api/stack request, growing by one poll interval per poll.
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("zmq")

from capra.web.g1_real_viewer import StackClient  # noqa: E402

#: A localhost port with nothing bound — connect() succeeds (ZMQ connects
#: lazily) and recv blocks until RCVTIMEO, exactly like the dead supervisor.
_DEAD = "tcp://127.0.0.1:59999"


def test_a_dead_supervisor_costs_a_bounded_probe_not_a_queue():
    c = StackClient(_DEAD)
    t0 = time.monotonic()
    r = c.call({"action": "status"})
    first = time.monotonic() - t0
    assert r["status"] == "error"
    bound = StackClient._POLL_TIMEOUT_MS / 1000 + 1.5
    assert first < bound, f"poll against a dead port took {first:.1f}s"

    # Inside the backoff window the next poll must not touch ZMQ at all.
    t0 = time.monotonic()
    r = c.call({"action": "status"})
    assert r["status"] == "error" and "backoff" in r["message"]
    assert time.monotonic() - t0 < 0.05, "backoff still hit the socket"


def test_operator_commands_ignore_the_backoff():
    """A deliberate start/stop click must always get a real attempt — but the
    attempt itself is what proves the supervisor is down, so drive it with a
    short-timeout socket via the poll path first."""
    c = StackClient(_DEAD)
    c.call({"action": "status"})                    # arm the backoff
    assert time.monotonic() < c._down_until
    # Not asserting on a real op here (20 s timeout by design); assert the
    # ROUTING: ops are not in the poll set, so the backoff gate does not
    # apply to them.
    assert "start" not in StackClient._POLL_ACTIONS
    assert "stop" not in StackClient._POLL_ACTIONS
    # And the poll set must be REAL names the deck sends — the first version
    # guarded "list"/"log", which exist nowhere, so the 5 s status poll still
    # took the 20 s path and the queue came straight back.
    from capra.web.g1_real_viewer import _STACK_ACTIONS
    for a in StackClient._POLL_ACTIONS:
        assert a in _STACK_ACTIONS, f"poll action '{a}' is not a deck action"
    assert "status" in StackClient._POLL_ACTIONS, "the 5 s poll is 'status'"


def test_polls_do_not_serialise():
    """No shared socket, no lock: concurrent polls each pay their own bounded
    timeout instead of queueing behind one another. The queue was the killer:
    wall clock for N concurrent polls must be ~one timeout, not N of them."""
    import threading

    c = StackClient(_DEAD)
    done = []

    def poll():
        c.call({"action": "tail"})
        done.append(time.monotonic())

    t0 = time.monotonic()
    ts = [threading.Thread(target=poll) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)
    assert len(done) == 4
    assert max(done) - t0 < 4.0, (
        f"4 concurrent polls took {max(done) - t0:.1f}s — they serialised")
