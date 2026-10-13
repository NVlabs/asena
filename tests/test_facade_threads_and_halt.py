"""The facade's serving threads and its halt epoch.

1. The facade serves the deck's write port, the read-only probe and the agent's
   socket each on its own thread and dispatches there, so a slow action on one
   port never starves a stop on another.
2. A halt that lands while a leg is planned, or while it is being submitted,
   drops the leg (the halt epoch); the halt's own drive stop never waits on a
   lock another thread holds across I/O.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))


# ── 1. the facade: three ports, three threads ──────────────────────────────


def test_the_facade_serves_each_port_on_its_own_thread():
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    assert 'threading.Thread(target=_serve_nav, name="nav-write", daemon=True).start()' in src
    assert 'threading.Thread(target=_serve_rep, args=(probe, "probe", PROBE_OK),' in src
    assert '_serve_rep(sock, "action", None)' in src
    # the deadman mark and the token check survive on every branch
    assert src.count("_mark_link(params)") == 2
    assert src.count("check_auth(action, params") >= 2


# ── 2. the halt epoch ───────────────────────────────────────────────────────


def test_a_halt_during_planning_drops_the_leg():
    """The three-thread split's one new race: an agent-socket nav_halt between
    a nav-thread leg's planning and its follow_path. The halt epoch closes it."""
    import nav_facade as nf

    f = nf.NavFacade.__new__(nf.NavFacade)
    f._pixel_proposal = {}
    submitted = []
    # the leg executor is internal: _submit_leg calls it directly, no socket dispatches it
    f.vln_traj_execute = lambda p: submitted.append(p) or {"status": "ok"}
    seq0 = f._halt_seq
    # no halt in between: the leg goes, whole, as the final chunk
    assert f._submit_leg([[0.5, 0.0]], seq0)["status"] == "ok"
    assert submitted == [{"waypoints": [[0.5, 0.0]], "final": True}]
    # a halt landed while the leg was planned: the leg is dropped, not sent
    with f._go_lock:
        f._halt_seq += 1
    submitted.clear()
    r = f._submit_leg([[0.5, 0.0]], seq0)
    assert r["status"] == "error" and r.get("halted") and not submitted
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    assert src.count("self._submit_leg(") == 2, "nav_leg AND nav_tick submit through the gate"
    assert (
        'self._submit_motion(\n                    seq0, lambda: self.drive.call("turn_by"' in src
    ), "the pure turn goes through the gate too"
    leg = src[src.index('if action == "nav_leg":'):]
    next_branch = 'if action in ("nav_set_goal", "nav_state", "nav_abandon", "nav_tick"):'
    leg = leg[: leg.index(next_branch)]
    assert 'r = self.drive.call("turn_by"' not in leg, "nav_leg's turn bypasses the gate"
    assert '{"waypoints": leg.waypoints, "final": True,' not in src, "nav_leg bypasses the gate"
    i = src.index("def _halt_everything")
    body = src[i : i + 4000]
    assert "self._halt_seq += 1" in body and body.index("with self._go_lock:") < body.index(
        "self._halt_seq += 1"
    )


def test_the_halt_stops_the_drive_before_taking_any_lock():
    """Review of the fix: the submit gate held _go_lock across the drive
    round trips and the halt took that lock BEFORE its drive stop."""
    import nav_facade as nf

    f = nf.NavFacade.__new__(nf.NavFacade)
    f._pixel_proposal = {}
    order = []

    class _Drive:
        def call(self, a, p=None):
            order.append(("drive", a, getattr(f, "_stopped_campaign", False)))
            return {"status": "ok"}

    f.drive = _Drive()
    f._stop_campaign = lambda why: setattr(f, "_stopped_campaign", True)
    out = f._halt_everything("test")
    stops = [o for o in order if o[1] == "stop"]
    assert len(stops) == 2, out
    assert stops[0][2] is False, "the first drive stop must precede the locked section"
    assert stops[1][2] is True, "and a second stop follows it"
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    i = src.index("def _halt_everything")
    body = src[i : i + 5000]
    assert body.index('dr0 = self.drive.call("stop")') < body.index("with self._go_lock:")


def test_a_halt_during_the_submission_itself_stops_the_drive_again():
    import nav_facade as nf

    f = nf.NavFacade.__new__(nf.NavFacade)
    f._pixel_proposal = {}
    calls = []
    f.drive = type("D", (), {"call": lambda self, a, p=None: calls.append(a) or {"status": "ok"}})()
    seq0 = f._halt_seq

    def submit():
        # a halt lands WHILE the drive is being talked to
        with f._go_lock:
            f._halt_seq += 1
        calls.append("follow_path")
        return {"status": "ok"}

    r = f._submit_motion(seq0, submit)
    assert r["status"] == "error" and r.get("halted") and calls == ["follow_path", "stop"]
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    i = src.index("def _submit_motion")
    body = src[i : src.index("def _submit_leg")]
    # the lock is never held across the I/O: fn() sits between two lock blocks
    assert (
        body.index("with self._go_lock:")
        < body.index("r = fn()")
        < body.rindex("with self._go_lock:")
    )


def test_a_leg_that_never_started_ends_only_an_approved_slot():
    """An approved slot whose leg never started is stamped terminal by nav_leg's
    own path; the helper only touches an 'approved' slot, never a pending card."""
    import nav_facade as nf

    f = nf.NavFacade.__new__(nf.NavFacade)
    f._pixel_proposal = {"t": 9.0, "state": "approved"}
    f._stamp_terminal("denied", denied_by="nav_halt", outcome="halted before submit")
    assert f._pixel_proposal["state"] == "denied"
    assert f._pixel_proposal["denied_by"] == "nav_halt"
    f._pixel_proposal = {"t": 9.0, "state": "proposed"}
    f._stamp_terminal("done_stopped", outcome="x")
    assert f._pixel_proposal["state"] == "proposed", "a person's pending card is not touched"


def test_the_rep_loops_decode_inside_the_replying_try():
    src = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    i = src.index("def _serve_rep")
    body = src[i : i + 3000]
    assert "raw = cur.recv()" in body and "req = json.loads(raw)" in body
    assert body.index("raw = cur.recv()") < body.index("req = json.loads(raw)")
    assert 'isinstance(req.get("action", ""), str)' in body
    i = src.index("def _serve_nav")
    body = src[i : src.index("def _serve_rep")]
    assert 'isinstance(req.get("action", ""), str)' in body
    assert 'reply = _dispatch(action, params, "nav")' in body
