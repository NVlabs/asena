"""Authority contracts: the composite stop (`nav_halt` / `_halt_everything`),
the Thor-side ext-deadman and the capability-token boundary. Every card waits
for a person's GO; no server-side approval path exists.

Why the composite stop exists: nav_abandon retired the campaign and FSM but
never sent a drive stop — the in-flight leg FINISHED (≤4 m of motion after
the 'stop') — and nothing denied the pending proposal, so a stale GO could
approve motion after the halt. One verb, one implementation, three callers
(nav_halt action, ext-deadman, watchdog), tokenless forever: de-escalation
is always open.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backends", "g1_mujoco")))

from nav_facade import NAV_WRITE, PROBE_OK, NavFacade  # noqa: E402


class _Drive:
    def __init__(self):
        self.calls = []

    def call(self, action, params=None, rcv_ms=None):
        self.calls.append(action)
        return {"status": "ok"}


class _Fsm:
    def __init__(self):
        self.abandoned = None

    def abandon(self, why):
        self.abandoned = why


class _Keeper:
    def __init__(self):
        self.cleared = False

    def clear(self):
        self.cleared = True


def _facade(proposed=True):
    f = NavFacade.__new__(NavFacade)
    f._campaign_stop = threading.Event()
    f._fsm = _Fsm()
    f._route_keeper = _Keeper()
    f.drive = _Drive()
    f._pixel_proposal = ({"state": "proposed", "t": time.time()}
                         if proposed else {})
    return f


def test_halt_everything_is_the_composite_stop():
    f = _facade()
    r = f._halt_everything("test halt")
    assert r["status"] == "ok"
    assert f._campaign_stop.is_set(), "campaign not retired"
    assert f._fsm.abandoned == "test halt"
    assert f._route_keeper.cleared
    assert "stop" in f.drive.calls, "the DRIVE stop is the missing piece " \
        "nav_abandon never sent — it must be here"
    assert f._pixel_proposal["state"] == "denied"
    assert f._pixel_proposal["denied_by"] == "nav_halt"
    assert set(r["did"]) == {"campaign", "fsm", "route", "drive_stop", "drive_stop2",
                             "proposal_denied"}


def test_halt_survives_a_bare_facade():
    """No campaign, no FSM, no keeper, no proposal: the drive still stops.
    A stop verb that can crash on missing state is not a stop verb."""
    f = NavFacade.__new__(NavFacade)
    f._campaign_stop = None
    f._fsm = None
    f.drive = _Drive()
    f._pixel_proposal = {}
    r = f._halt_everything("bare")
    assert r["status"] == "ok" and "drive_stop" in r["did"]
    assert "proposal_denied" not in r["did"]


def test_nav_halt_dispatches_and_lives_on_the_write_port_only():
    f = _facade()
    r = f.dispatch("nav_halt", {"why": "watchdog: session dead"})
    assert r["status"] == "ok" and r["why"] == "watchdog: session dead"
    assert "nav_halt" in NAV_WRITE
    assert "nav_halt" not in PROBE_OK, \
        "nav_halt changes state — it must not ride the read-only probe"


def test_ext_deadman_predicate():
    f = NavFacade.__new__(NavFacade)
    f._ext_last_req = time.monotonic() - 3600
    f.EXT_DEADMAN_S = 0.0
    assert not f._ext_deadman_tripped(), "0 disables (the sim default)"
    f.EXT_DEADMAN_S = 5.0
    assert f._ext_deadman_tripped(), "an hour of silence must trip 5 s"
    f._ext_last_req = time.monotonic()
    assert not f._ext_deadman_tripped()


def test_campaign_loop_halts_on_deadman_without_commanding():
    """Wi-Fi gone mid-campaign: the loop must halt-everything and exit
    BEFORE issuing any further nav write."""
    f = _facade()
    f.EXT_DEADMAN_S = 0.01
    f._ext_last_req = time.monotonic() - 60
    f._base_pose = lambda: (0.0, 0.0, 0.0, 0.0)
    f._slam_grid = lambda: None
    f.lidar = None
    writes = []

    def call(action, params):
        writes.append(action)
        return {"status": "ok", "fsm": {}}

    state, why = f._campaign_loop(10.0, 10.0, call, threading.Event())
    assert state == "done_stopped" and "deadman" in why
    assert writes == [], "the halted loop must not issue nav writes"
    assert "stop" in f.drive.calls, "the deadman halt must cut the drive"


# ---- the capability-token boundary (the critical-finding fix) -------------

from nav_facade import TOKEN_REQUIRED, DriveMotion, check_auth  # noqa: E402

_SONIC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backends", "g1_real", "sonic"))
sys.path.insert(0, _SONIC)
from drive_server import DRIVE_TOKEN_REQUIRED, check_drive_auth  # noqa: E402

TOK = "a" * 32


def test_no_token_configured_means_gating_off():
    """Sim/dev unchanged: with no token loaded, even escalation is open."""
    for a in sorted(TOKEN_REQUIRED):
        assert check_auth(a, {"on": False}, None) is None


def test_every_escalation_verb_needs_the_token():
    for a in sorted(TOKEN_REQUIRED):
        assert check_auth(a, {}, TOK) is not None, f"{a} open without token"
        r = check_auth(a, {"token": "wrong"}, TOK)
        assert r is not None and r["error"] == "auth"
        assert check_auth(a, {"token": TOK}, TOK) is None


def test_de_escalation_is_always_open():
    """Stops, reads, and brake-ARMING never need the token — from anyone,
    on any socket, forever."""
    for a in ("nav_abandon", "nav_halt", "stop", "get_state", "nav_state",
              "pixel_proposal", "pixel_proposal_respond", "say", "pano", "set_lane"):
        assert check_auth(a, {}, TOK) is None, f"{a} must stay open"


def test_the_escalation_verbs_are_exactly_the_go_paths():
    """Every dispatchable verb that starts motion or changes the obstacle geometry needs the
    token; nothing is gated conditionally any more."""
    assert TOKEN_REQUIRED == frozenset({"nav_set_goal", "nav_tick", "nav_leg", "nav_campaign_go",
                                        "reset_map", "lidar_floor_align"})
    assert not TOKEN_REQUIRED & PROBE_OK, "the read-only probe serves no escalation verb"
    assert TOKEN_REQUIRED <= NAV_WRITE


def test_token_is_popped_before_dispatch():
    """The secret must never reach handlers, logs, or echoed replies."""
    p = {"x": 1.0, "token": TOK}
    assert check_auth("nav_set_goal", p, TOK) is None
    assert "token" not in p
    p2 = {"token": TOK}
    check_auth("get_state", p2, TOK)     # popped even on open verbs
    assert "token" not in p2


def test_drive_boundary_mirrors_the_rule():
    for a in sorted(DRIVE_TOKEN_REQUIRED):
        assert check_drive_auth(a, {}, TOK) is not None
        assert check_drive_auth(a, {"token": TOK}, TOK) is None
    for a in ("stop", "halt", "estop", "kill", "disarm", "get_state",
              "say", "listen", "sonic_stop"):
        assert check_drive_auth(a, {}, TOK) is None, f"{a} must stay open"
    assert check_drive_auth("arm", {}, None) is None   # no token = dev mode


def test_drive_client_attaches_the_token():
    """The facade's own relays are human-approved upstream — they must
    survive the boundary that stops everyone else."""
    sent = []

    class C:
        def call(self, action, params=None, rcv_ms=None):
            sent.append((action, params))
            return {"status": "ok"}

    d = DriveMotion.__new__(DriveMotion)
    d._c = C()
    d.token = TOK
    d.call("follow_path", {"waypoints": []})
    assert sent[0][1]["token"] == TOK
    d.token = None
    d.call("stop")
    assert "token" not in sent[1][1]


def test_deny_records_who_denied():
    f = NavFacade.__new__(NavFacade)
    f._pixel_proposal = {"state": "proposed", "t": time.time()}
    r = f.dispatch("pixel_proposal_respond",
                   {"decision": "deny", "denied_by": "deck_human"})
    assert r["proposal"]["denied_by"] == "deck_human"


def test_main_checks_auth_on_both_external_paths():
    """Structural: the recv loops (nav ROUTER + the shared main/probe
    block) must each consult check_auth — dispatch() deliberately does
    not, so a loop that forgets the call is an open socket."""
    import inspect

    import nav_facade as nf
    src = inspect.getsource(nf.main)
    assert src.count("check_auth(") >= 2


def test_the_leg_executor_is_not_a_verb():
    """vln_traj_execute walks the robot (follow_path), so it must never be a
    dispatchable verb without the token: no socket dispatches it at all —
    _submit_leg hands it each leg behind the halt epoch."""
    f = NavFacade.__new__(NavFacade)
    f.drive = _Drive()
    for params in ({"waypoints": [[1, 0]]}, {"waypoints": [[1, 0]], "token": TOK},
                   {"waypoints": [], "cancel": True}):
        r = f.dispatch("vln_traj_execute", dict(params))
        assert r["status"] == "error" and "unknown action" in r["message"], r
    assert f.drive.calls == [], "nothing reached the drive"
    assert "vln_traj_execute" not in PROBE_OK | NAV_WRITE | TOKEN_REQUIRED


# ---- the tape is not the agent's to end -------------------------


def test_rec_stop_is_an_escalation_verb_but_rec_start_is_not(monkeypatch,
                                                             tmp_path):
    """Stopping the recorder is the one unauthenticated HTTP call that can
    BLIND the frozen scorer. The demo's credibility rests on the agent being
    unable to write what scores it, so stop needs the token; start never
    does (more tape is always allowed — the de-escalation rule)."""
    from asena.web import g1_real_viewer as v

    monkeypatch.setattr(v, "_gate_token", lambda: TOK)
    assert v._record_auth({"cmd": "stop"}) is not None
    assert v._record_auth({"cmd": "stop", "token": "wrong"})["error"] == "auth"
    assert v._record_auth({"cmd": "stop", "token": TOK}) is None

    # a host with no token file gates nothing (dev/sim unchanged)
    monkeypatch.setattr(v, "_gate_token", lambda: None)
    assert v._record_auth({"cmd": "stop"}) is None


def test_the_deck_only_attaches_the_token_when_stopping():
    """A read of the deck source: start must not prompt for a token, or the
    first REC of every session becomes a password box."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "asena/web/static/g1_agent_deck.html").read_text()
    i = src.index("async function recToggle")
    body = src[i:i + 1200]
    assert "if (_recOn && gateToken())" in body, \
        "the token rides only the STOP direction"
    assert "d.error === 'auth'" in body, "and a refusal prompts once"


def test_turn_by_and_move_forward_survive_their_own_token_check():
    """CRITICAL: move_forward/turn_by re-enter handle('move_delta')
    and handle() pops the token at the TOP — so on the gated real stack a
    correctly-authenticated turn_by refused ITSELF at the inner move_delta.
    Every turn-in-place (pure-turn nav_leg, the deck jog buttons, a turn_only
    proposal) was dead; follow_path legs still worked, which would
    have masked it until the robot first needed to reorient.

    Runs the REAL handle() — the inner call must get past auth and be
    refused (if at all) by the motion guard instead."""
    import drive_server as ds

    class _Odom:
        def snapshot(self):
            return {"position": [0.0, 0.0, 0.8], "yaw": 0.0, "fresh": True}

    for verb, params in (("turn_by", {"degrees": 45}),
                         ("move_forward", {"distance_m": 0.3})):
        srv = ds.DriveServer.__new__(ds.DriveServer)
        srv._auth_token = TOK
        srv.last_request_t = 0.0
        srv._pl_last = None
        srv._path_len = 0.0
        srv.job = None
        srv.odom = _Odom()
        # stop the request at the motion guard: reaching it PROVES the auth
        # boundary let the re-entered move_delta through
        srv._guard_motion = lambda splice=False: "not armed"
        r = srv.handle(verb, {**params, "token": TOK})
        assert r.get("error") != "auth", \
            f"{verb} refused its own re-entered move_delta: {r}"
        assert "not armed" in str(r.get("message")), r

        # and without a token it must still be refused at the OUTER boundary
        srv2 = ds.DriveServer.__new__(ds.DriveServer)
        srv2._auth_token = TOK
        srv2.last_request_t = 0.0
        assert srv2.handle(verb, dict(params)).get("error") == "auth"


def test_a_configured_but_missing_token_fails_closed(tmp_path, monkeypatch):
    """Gating failed OPEN when the file was configured but
    absent — a fresh Thor (`stack_ctl start facade` before groot-up ever
    created the token) came up with every GO verb open to the LAN, traced
    only by a log line nobody reads. Asking for gating and silently not
    getting it is the worst of both."""
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]

    src = (root / "backends/g1_mujoco/nav_facade.py").read_text()
    body = src[src.index("if args.auth_token_file:"):][:1000]
    assert "REFUSING" in body and "SystemExit(2)" in body, \
        "an explicit --auth-token-file with no readable token must not start"

    dsrc = (root / "backends/g1_real/sonic/drive_server.py").read_text()
    dbody = dsrc[dsrc.index('if getattr(args, "auth_token_file", "")'):][:1000]
    assert "REFUSING" in dbody and "SystemExit" in dbody

    # ...and NO flag still means an ungated dev/sim run
    for text in (body, dbody):
        assert "drop the flag" in text, "the escape hatch must be documented"


def test_the_deadman_is_fed_only_by_mac_side_requests():
    """Stamping on ANY socket traffic was wrong. The deck viewer
    AND the device server both run ON THE THOR, so their own poll
    loops kept the deadman fed for ~40 s after a Mac lid closed and a
    campaign kept walking — the §8.4 'Thor stops itself in 5 s' promise did
    not hold in the exact scenario it was written for.

    The three ports run on three threads; the stamp lives in ONE
    helper (`_mark_link`), conditional on the Mac-side marker, and every
    serving branch calls it right after binding `params`."""
    import inspect

    import nav_facade as nf

    src = inspect.getsource(nf.main)
    # 2 = the seed during setup (unconditional on purpose) + the one stamp
    # inside _mark_link. A stamp anywhere else is a second, unguarded path.
    assert src.count("facade._ext_last_req = time.monotonic()") == 2
    i = src.rindex("facade._ext_last_req = time.monotonic()")
    guard = src[max(0, i - 300): i]
    assert "params.pop(LINK_MARK" in guard, \
        "the stamp must be conditional on the Mac-side marker"

    # ...AND IT MUST ACTUALLY RUN, on BOTH branches, after `params` exists.
    # (The first version of the fix read `params` before binding it and the
    # facade raised UnboundLocalError on its first request — deployed.)
    for fn in ("def _serve_nav", "def _serve_rep"):
        body = src[src.index(fn):]
        body = body[:body.index("def ", 10) if "def " in body[10:] else len(body)]
        i_params = body.index("params = req.get(")
        i_mark = body.index("_mark_link(params)")
        assert i_params < i_mark, f"{fn}: the mark reads params before it is assigned"

    # the ROUTER path strips the marker (via the helper) before the allowlist
    r = src.index('if action not in NAV_WRITE:')
    assert "_mark_link(params)" in src[max(0, r - 400):r]

    # and the viewer must mark ONLY its browser-driven relays
    from pathlib import Path
    v = (Path(__file__).resolve().parents[1]
         / "asena/web/g1_real_viewer.py").read_text()
    assert v.count('"_link": 1') == 3, \
        "only browser-driven probe, nav, and floor-alignment POST relays mark requests"


def test_the_router_branch_feeds_the_deadman_on_marked_traffic():
    """The viewer marks its /api/nav relays —
    where GO and every nav_leg arrive — but the ROUTER
    branch POPPED the mark without stamping, so with a live deck and a
    human present every campaign self-halted at 5 s. The stamp must exist
    on BOTH branches, conditional on the mark in both — by
    both branches calling the one guarded helper, and the ROUTER branch
    running on its own thread so the keepalive is never starved."""
    import inspect

    import nav_facade as nf
    src = inspect.getsource(nf.main)
    router = src[src.index("def _serve_nav"):src.index("def _serve_rep")]
    assert "_mark_link(params)" in router
    helper = src[src.index("def _mark_link"):src.index("def _dispatch")]
    assert "if params.pop(LINK_MARK, None):" in helper
    assert "facade._ext_last_req = time.monotonic()" in helper
    # the campaign's own loopback REQs carry no mark, so a walk cannot feed
    # its own deadman: nothing in the facade adds the mark
    assert "LINK_MARK: 1" not in src and '"_link": 1' not in src
    # three ports, three threads
    assert 'threading.Thread(target=_serve_nav, name="nav-write", daemon=True).start()' in src


def test_the_deck_has_an_unconditional_link_beat():
    """A GO'd campaign is subject to the ext-deadman, so the deck must feed it
    on its own: the proposal poll runs every second through the probe relay
    the viewer marks, and nothing gates it (not a hidden tab, not a pending card)."""
    from pathlib import Path
    html = (Path(__file__).resolve().parents[1]
            / "asena/web/static/g1_agent_deck.html").read_text()
    assert "setInterval(pollProp, 1000); pollProp();" in html
    body = html[html.index("async function pollProp()"):]
    body = body[:body.index("\n}\n")]
    assert "await probe('pixel_proposal'" in body
    beat = body[:body.index("await probe('pixel_proposal'")]
    for gate in ("document.hidden", "return"):
        assert gate not in beat, f"the link beat is gated on {gate}"
    relay = html[html.index("async function probe("):]
    relay = relay[:relay.index("\n}\n")]
    assert "post('/api/probe'" in relay


def test_deadman_semantics_fresh_vs_stale():
    """The predicate itself: fed → alive; starved past the window → trip."""
    import time as _t

    import nav_facade as nf
    f = nf.NavFacade.__new__(nf.NavFacade)
    f.EXT_DEADMAN_S = 0.2
    f._ext_last_req = _t.monotonic()
    assert not f._ext_deadman_tripped()
    f._ext_last_req = _t.monotonic() - 0.5
    assert f._ext_deadman_tripped()
