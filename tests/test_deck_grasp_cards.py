"""The deck and the viewer: the grasp cards and the jaws on the deck.

- The viewer relays the drive's TOKENLESS ``gripper_release`` (the deck's RELEASE R) and the
  facade's read-only ``get_state`` (the BEV overlay's map pose), and never
  ``gripper`` — a jaw MOTION verb the deck would send with the browser's gate token attached.
- The agent deck names a chain's stage cards (REACH 1/3 … RELEASE 2/2), the standalone gripper
  card and the sidestep; counts a kept arm's window down from the DRIVE's ``keep_left_s`` (the
  record's ``t_keep_until`` only says a keep is in play — no browser clock meets the facade's)
  and, while the deck's snapshot still shows the kept arm PLAYING, says
  the countdown is not in yet rather than 'over' (the job's stage tag must name the card's
  chain); shows what the jaws carry live, and drops every live line once the
  drive's snapshot is gone or stale; puts the HEAD CAM on every jaw card; draws no goal ring for
  a card that walks nowhere; has a one-tap RELEASE R; prints the drive's job phase, the keep and
  a gripper row; and ``?demo=<kind>`` renders each card, the kept ones counting down.

The deck's own JavaScript runs under node against the stub DOM of tests/test_deck_head_camera.py,
extended with the card's functions.
"""

# ruff: noqa: E501  — the embedded JavaScript keeps its own line lengths
from __future__ import annotations

import json
import threading
import types

import pytest

pytest.importorskip("fastapi")
zmq = pytest.importorskip("zmq")

from test_deck_head_camera import DECK, _fn, _free_port, _line, _run, _Tap  # noqa: E402


def _block(start: str, end: str) -> str:
    """The page text from `start` through the first `end` after it (an arrow const's body)."""
    i = DECK.index(start)
    return DECK[i : DECK.index(end, i) + len(end)]


# the harness's additions: children for the status panel's rows, the drive and log stubs
_EXTRA = r"""
El.prototype.appendChild = function (c) { (this.children || (this.children = [])).push(c); return c; };
El.prototype.append = function (...cs) { cs.forEach(c => this.appendChild(c)); };
El.prototype.prepend = El.prototype.appendChild;
{ const d = Object.getOwnPropertyDescriptor(El.prototype, 'innerHTML');
  Object.defineProperty(El.prototype, 'innerHTML', {get: d.get, set(v) { d.set.call(this, v); this.children = []; }}); }
const driveCalls = [], sysLines = [];
async function driveCall(action, params) { driveCalls.push([action, params]); return {status: 'ok', side: 'right', sent: 'release', seq: 3}; }
function sysLine(text) { sysLines.push(text); }
function renderChain() {}
const kvRows = () => { const c = $('statuskv').children || []; const o = {}; for (let i = 0; i + 1 < c.length; i += 2) o[c[i].textContent] = [c[i + 1].textContent, c[i + 1].className]; return o; };
// pollStatus off DEMO also asks /api/frame for the sensor ages: the poll's own request is the NEWEST queued
// fetch (a HEAD CAM snapshot request may be waiting ahead of it); answered, the poll can return
const poll = async () => { const p = pollStatus(); await tick(); pending.pop().res({ok: true, json: async () => ({ages: {}})}); await p; };
const keepingSt = left => ({status: 'ok', job_active: true, job: {type: 'upper_body', tag: 'stage:1:1:reach', phase: 'keeping', hold: false, elapsed_s: 5.6, keep_s: 15, keep_left_s: left}, grippers: {}});
const shown = id => $(id).style.display !== 'none';
const load = (w, h) => { const im = $('prevhead'); im.naturalWidth = w; im.naturalHeight = h; im.onload(); };
const marks = () => $('prevheadov')._ctx.calls.filter(c => c[0] === 'arc' || c[0] === 'fillText').length;
const stageCard = (stage, extra) => ({state: 'proposed', t: 1, x: 0, y: 0, range_m: 0, turn_deg: 0, src: 'upper_body',
  route: {status: 'upper_body', reason: 'r'}, stage, stage_pending: stage.k > 1, t_stage: 1, ...(extra || {})});
const CARDS = {
  reach: stageCard({k: 1, n: 3, name: 'reach', kind: 'arm', side: 'right'}),
  close: stageCard({k: 2, n: 3, name: 'close', kind: 'gripper', side: 'right', action: 'close', hold_nm: 0.5}),
  lift: stageCard({k: 3, n: 3, name: 'lift', kind: 'arm', side: 'right'}),
  present: stageCard({k: 1, n: 2, name: 'present', kind: 'arm'}),
  release: stageCard({k: 2, n: 2, name: 'release', kind: 'gripper', side: 'right', action: 'release'}),
  open: stageCard({k: 1, n: 2, name: 'open', kind: 'gripper', side: 'right', action: 'open', width_mm: 80}),
  gripper: {state: 'proposed', t: 5, x: 0, y: 0, range_m: 0, turn_deg: 0, src: 'gripper', route: {status: 'gripper', reason: 'r'},
    gripper: {side: 'right', action: 'close', width_mm: null, hold_nm: 0.5, expect_width_mm: 36}},
  sidestep: {state: 'proposed', t: 6, x: 0, y: 0, range_m: 0.2, turn_deg: 0, src: 'sidestep', sideways_m: 0.2, leg_target: [1.0, 1.0],
    route: {status: 'sidestep', reason: 'r', waypoints: [], length_m: 0.2}},
  turn: {state: 'proposed', t: 7, x: 0, y: 0, range_m: 0, turn_deg: 30, src: 'nudge', route: {status: 'turn_only', reason: 'r'}},
  walk: {state: 'proposed', t: 8, x: 1.8, y: 0.3, range_m: 1.83, turn_deg: 0, route: {status: 'planned', reason: 'r'}},
  arm: {state: 'proposed', t: 9, x: 0, y: 0, range_m: 0, turn_deg: 0, src: 'upper_body', route: {status: 'upper_body', reason: 'r'}},
};
"""


def _page() -> list[str]:
    """The card's functions and the lines they read, on top of the preview pieces."""
    return [
        _EXTRA,
        _line("const esc = "),
        _line("let _prop = null, _goT = null, demoProp = null;"),
        _block("const KIND = p => {", "\n};\n"),
        _fn("renderProp"),
        _fn("keepLine"),
        _fn("chainArmJob"),
        _fn("carryLine"),
        "async " + _fn("releaseTap"),  # _fn slices from `function`, dropping the async keyword
        _line("let demoSt = "),
        _fn("demoDrive"),
        _line("const DEMO_STAGE_KINDS = "),
        _fn("demoStageProp"),
        _line("const ageCls = "),
        _line("const isKeeping = "),
        _fn("jobRow"),
        _fn("armsRow"),
        _fn("resultRow"),
        _fn("gripRow"),
        _line("const gripCls = "),
        _line("let _demoTickMs = "),
        _fn("demoPoll"),
        "async " + _fn("pollStatus"),  # _fn slices from `function`, dropping the async keyword
    ]


def _deck(main: str) -> dict:
    return _run(main, more=_page())


# ---- the cards ---------------------------------------------------------------------------------


def test_stage_cards_name_the_stage():
    out = _deck(
        r"""
for (const k of ['reach', 'close', 'lift', 'present', 'release', 'open', 'arm']) out[k] = KIND(CARDS[k]);
out.left = KIND(stageCard({k: 2, n: 2, name: 'close', kind: 'gripper', side: 'left', action: 'close'}));
out.fully = KIND(stageCard({k: 1, n: 2, name: 'open', kind: 'gripper', side: 'right', action: 'open'}));
renderProp(stageCard({k: 1, n: 3, name: '<b>reach</b>', kind: 'arm'})); out.escaped = html[html.length - 1];
"""
    )
    assert out["reach"] == [
        "🦾",
        "REACH 1/3 · arm stage — the robot stands; arms and waist move — the arm stays out for the next card",
    ]
    assert out["close"] == [
        "🤏",
        "CLOSE 2/3 · right gripper — squeeze at most 0.5 Nm until the jaws stop, then hold",
    ]
    assert out["lift"] == ["🦾", "LIFT 3/3 · arm stage — the robot stands; arms and waist move"], (
        "the last stage: no keep after it"
    )
    assert out["present"] == [
        "🦾",
        "PRESENT 1/2 · arm stage — the robot stands; arms and waist move — the arm stays out for the next card",
    ]
    assert out["release"] == [
        "🖐",
        "RELEASE 2/2 · open the right gripper — GO only when the person holds it",
    ]
    assert out["open"] == ["🤏", "OPEN 1/2 · right gripper to 80 mm"]
    assert out["fully"] == ["🤏", "OPEN 1/2 · right gripper — open fully"]
    assert out["left"][1].startswith("CLOSE 2/2 · left gripper"), (
        "the record's side, not a constant"
    )
    assert out["arm"] == ["🦾", "UPPER-BODY MOTION — the robot stands; arms and waist move"], (
        "the stage-less arm card"
    )
    assert "<b>" not in out["escaped"] and "&lt;B&gt;REACH&lt;/B&gt;" in out["escaped"], (
        "the agent's stage name is text"
    )


def test_gripper_and_sidestep_cards():
    out = _deck(
        r"""
const g = (gripper) => KIND({...CARDS.gripper, gripper});
out.open = g({side: 'right', action: 'open', width_mm: 80});
out.openFully = g({side: 'right', action: 'open', width_mm: null});
out.close = g({side: 'right', action: 'close', hold_nm: 0.5, expect_width_mm: 36});
out.closeBlind = g({side: 'right', action: 'close', hold_nm: 0.5, expect_width_mm: null});
out.release = g({side: 'right', action: 'release'});
out.side = KIND({...CARDS.sidestep, sideways_m: 0.2});
out.sideR = KIND({...CARDS.sidestep, sideways_m: -0.12});
"""
    )
    assert out["open"] == ["🤏", "GRIPPER right · OPEN to 80 mm"]
    assert out["openFully"] == ["🤏", "GRIPPER right · OPEN fully"]
    assert out["close"] == [
        "🤏",
        "GRIPPER right · CLOSE — squeeze at most 0.5 Nm until the jaws stall (expect ~36 mm)",
    ]
    assert out["closeBlind"] == [
        "🤏",
        "GRIPPER right · CLOSE — squeeze at most 0.5 Nm until the jaws stall",
    ]
    assert out["release"] == ["🖐", "GRIPPER right · RELEASE — open fully"]
    assert out["side"] == ["⇔", "SIDESTEP 0.20 m to the robot's LEFT — heading held"]
    assert out["sideR"] == ["⇔", "SIDESTEP 0.12 m to the robot's RIGHT — heading held"]


def test_keep_countdown_and_carrying_line():
    """The keep line is the DRIVE's word: the record's t_keep_until says a
    keep is in play, the seconds are the fresh snapshot's keep_left_s — and a snapshot still showing
    the kept arm playing is the keep not reported yet, never 'over' (the second round); the carrying
    line is the fresh snapshot's grippers. Both land in textContent."""
    body = _fn("renderProp")
    assert "$('propwhy').textContent = " in body and "propwhy').innerHTML" not in body
    assert "keepLine(p), carryLine()" in body
    assert "p.t_stage || p.t_leg || p.t || 0" in body, (
        "the card's own clock (the waiting line)"
    )
    out = _deck(
        r"""
const flag = 1e9;   // the record's t_keep_until: the flag that a keep is in play — its value is never read as time
driveCall = async () => keepingSt(9.4); await poll();
out.left = keepLine({state: 'proposed', t_keep_until: flag});
out.approved = keepLine({state: 'approved', t_keep_until: flag});
out.denied = keepLine({state: 'denied', t_keep_until: flag});
out.noKeep = keepLine({state: 'proposed'});
out.junk = keepLine({state: 'proposed', t_keep_until: 'soon'});
out.none = keepLine(null);
driveCall = async () => keepingSt(0.3); await poll(); out.almost = keepLine({state: 'proposed', t_keep_until: flag});
driveCall = async () => keepingSt(0); await poll(); out.zero = keepLine({state: 'proposed', t_keep_until: flag});
driveCall = async () => keepingSt(null); await poll(); out.noSeconds = keepLine({state: 'proposed', t_keep_until: flag});
driveCall = async () => ({...keepingSt(null), job: {type: 'upper_body', tag: 'stage:1:1:reach', phase: 'playing', keep_left_s: null}}); await poll();
out.playing = keepLine({state: 'proposed', t_keep_until: flag});
// the carrying line off a snapshot just polled (the harness stamps a direct assignment's receipt too)
driveSt = {grippers: {right: {side: 'right', state: 'HOLDING', width_mm: 36.2, stale: false}}}; out.carry = carryLine();
driveSt = {grippers: {right: {side: 'right', state: 'EMPTY', width_mm: 3.1, stale: false}}}; out.empty = carryLine();
driveSt = {grippers: {right: {side: 'right', state: 'HOLDING', width_mm: 36.2, stale: true, age_s: 3.2}}}; out.stale = carryLine();
driveSt = {grippers: {}}; out.noGripper = carryLine();
driveSt = null; out.noDrive = carryLine();
driveSt = {grippers: {right: {state: 'HOLDING', width_mm: 36.2, stale: false}, left: {state: 'HOLDING', width_mm: 50, stale: false}}}; out.both = carryLine();
// on the card, through textContent, with the card's own clock for the waiting line; the drive tags the
// kept reach with the chain the card names (t - 40), as the facade's _stage_tag does
const HOLD = {right: {side: 'right', state: 'HOLDING', width_mm: 36.2, stale: false, age_s: 0.1}};
const t = Date.now() / 1000;
driveCall = async () => ({...keepingSt(9.4), job: {...keepingSt(9.4).job, tag: `stage:${t - 40}:1:reach`}, grippers: HOLD}); await poll();
renderProp({...CARDS.lift, t: t - 40, t_stage: t - 2, route: {status: 'upper_body', reason: 'LIFT 3/3 · upper body: 8 rows over 2.0 s'}, t_keep_until: t + 9.4});
out.why = $('propwhy').textContent;
out.leaked = html.filter(h => h.includes('arm held') || h.includes('carrying'));
driveCall = async () => ({status: 'ok', job_active: false, job: null, grippers: HOLD}); await poll();
renderProp({...CARDS.lift, t: t - 40, t_stage: t - 2, t_keep_until: t + 9.4}); out.whyOver = $('propwhy').textContent;
renderProp({...CARDS.walk, t: t - 3}); out.whyWalk = $('propwhy').textContent;
"""
    )
    assert (
        out["left"]
        == "arm held at the previous pose: GO within 9 s or it relaxes and the chain ends"
    )
    assert (
        out["almost"]
        == out["zero"]
        == "keep window over — the arm has relaxed; this card will be denied"
    ), "under a second left, or none: the drive's word"
    assert (
        out["playing"]
        == "arm held at the previous pose: GO soon — the keep countdown is unavailable (the drive has not reported the keep yet)"
    ), (
        "the kept arm still PLAYING in this deck's snapshot: the keep is coming, not over"
    )
    assert (
        out["noSeconds"]
        == "arm held at the previous pose: GO soon — the keep countdown is unavailable (the drive names no seconds)"
    )
    assert out["approved"] == out["denied"] == out["noKeep"] == out["junk"] == out["none"] == ""
    assert out["carry"] == "carrying: right HOLDING 36 mm"
    assert out["empty"] == out["stale"] == out["noGripper"] == out["noDrive"] == ""
    assert out["both"] == "carrying: right HOLDING 36 mm · left HOLDING 50 mm"
    lines = out["why"].split("\n")
    assert lines[0] == "LIFT 3/3 · upper body: 8 rows over 2.0 s"
    assert "waiting 2 s for you" in lines, "the stage's clock, not the chain's t 40 s ago"
    assert "arm held at the previous pose: GO within 9 s or it relaxes and the chain ends" in lines
    assert "carrying: right HOLDING 36 mm" in lines
    assert out["leaked"] == [], "the live lines never go through innerHTML"
    assert "keep window over — the arm has relaxed; this card will be denied" in out["whyOver"], (
        "the record still says 9 s: the drive's word (no keeping job) comes first"
    )
    assert "carrying: right HOLDING 36 mm" in out["whyWalk"], "live from the drive on any card"
    assert "arm held" not in out["whyWalk"]


def test_live_lines_drop_when_the_drive_goes_away():
    """pollStatus kept driveSt on a failed poll, so a HOLDING snapshot
    read 'carrying: right HOLDING 36 mm' and 'right jaw 36 mm' on the card for as long as the drive
    stayed unreachable, its stale:false never ageing. Now a failed poll drops the snapshot and re-renders
    the card at once, and a snapshot older than DRIVE_STALE_MS (three status polls) reads as no
    telemetry — the status panel's own rows still read the snapshot they were just given."""
    assert "let _driveAtMs = -Infinity;" in DECK and "const DRIVE_STALE_MS = 6000;" in DECK
    assert (
        "const driveFresh = () => driveSt != null && performance.now() - _driveAtMs <= DRIVE_STALE_MS;"
        in DECK
    )
    body = _fn("pollStatus")
    assert "driveSt = d; _driveAtMs = performance.now(); renderChain();" in body
    assert "driveSt = null; renderChain(); renderProp(_prop);" in body
    for fn in ("carryLine", "jawCaption"):
        assert "driveFresh()" in _fn(fn), fn
    out = _deck(
        r"""
const HOLD = {status: 'ok', armed: true, sonic_started: true, grippers: {right: {side: 'right', state: 'HOLDING', width_mm: 36.2, stale: false, age_s: 0.1}}};
const realNow = performance.now.bind(performance); let skew = 0; performance.now = () => realNow() + skew;
driveCall = async () => HOLD; await poll();
// a lift card on the deck, its HEAD CAM pane live (the card's render sends the snapshot request)
_prop = CARDS.lift; renderProp(_prop); respond({'X-Oak-Live': '1', 'X-Oak-Size': '1280x800'}); await tick(); load(640, 400);
out.fresh = {fresh: driveFresh(), carry: carryLine(), cap: $('prevheadcap').textContent, why: $('propwhy').textContent, rows: kvRows()};
// the drive stops answering: the very next poll drops the snapshot, and the card's live lines with it
driveCall = async () => ({status: 'error'}); await poll();
out.failed = {fresh: driveFresh(), drive: driveSt, carry: carryLine(), cap: $('prevheadcap').textContent, why: $('propwhy').textContent, rows: kvRows()};
// it answers again, then goes quiet without a failed poll (a throttled tab, a hung request): the snapshot ages out
driveCall = async () => HOLD; await poll(); out.again = {carry: carryLine(), cap: jawCaption('right')};
skew = DRIVE_STALE_MS - 500; out.within = {fresh: driveFresh(), carry: carryLine()};
skew = DRIVE_STALE_MS + 500; renderProp(_prop);
out.aged = {fresh: driveFresh(), kept: driveSt !== null, carry: carryLine(), cap: $('prevheadcap').textContent, why: $('propwhy').textContent};
// the status panel's rows read the snapshot they were just given (unchanged)
skew = 0; driveCall = async () => ({...HOLD, ...keepingSt(9.4), grippers: HOLD.grippers}); await poll(); out.arms = kvRows().arms;
"""
    )
    f = out["fresh"]
    assert f["fresh"] is True and f["carry"] == "carrying: right HOLDING 36 mm"
    assert f["cap"] == "HEAD CAM · live · right jaw 36 mm"
    assert "carrying: right HOLDING 36 mm" in f["why"] and "drive" not in f["rows"]
    f = out["failed"]
    assert f["fresh"] is False and f["drive"] is None and f["carry"] == ""
    assert f["cap"] == "HEAD CAM · live · right jaw: no telemetry"
    assert "carrying" not in f["why"], "the card re-rendered at once"
    assert f["rows"]["drive"] == ["unreachable", "bad"]
    assert out["again"] == {"carry": "carrying: right HOLDING 36 mm", "cap": "right jaw 36 mm"}
    assert out["within"] == {"fresh": True, "carry": "carrying: right HOLDING 36 mm"}
    a = out["aged"]
    assert a["fresh"] is False and a["kept"] is True and a["carry"] == ""
    assert a["cap"] == "HEAD CAM · live · right jaw: no telemetry" and "carrying" not in a["why"]
    assert out["arms"] == ["KEEPING the pose · 9 s left", "warn"]


def test_keep_countdown_is_the_drives_word_not_a_clock_difference():
    """keepLine subtracted the browser's Date.now() from t_keep_until,
    the facade's clock — ten seconds left read as twenty on a browser ten seconds behind the facade, and
    as 'relaxed' on one ten seconds ahead. Now t_keep_until is the record's flag alone; the seconds are
    the fresh snapshot's keep_left_s, aged on the browser's monotonic clock since the snapshot arrived,
    re-anchored by every poll; no arm job of the card's chain on a fresh snapshot = over (the chain's arm
    still playing = no number yet, the test after this one); no fresh snapshot = no number."""
    assert "function keepLine(p)" in DECK
    body = _fn("keepLine")
    for word in ("Date.now", "nowS", "t_keep_until -", "- p.t_keep_until", "- +p.t_keep_until"):
        assert word not in body, word
    assert "const arm = chainArmJob(p, driveSt);" in body and "arm.job.keep_left_s" in body
    assert "performance.now() - _driveAtMs" in body and "driveFresh()" in body
    out = _deck(
        r"""
let pn = 5000; performance.now = () => pn;
const rec = {...CARDS.close, t_keep_until: 1e9 + 12};   // the record's flag; its value goes into no subtraction
driveCall = async () => keepingSt(9.4); await poll();
const realDate = Date.now;
Date.now = () => (1e9 + 2 - 10) * 1000; out.behind = keepLine(rec);   // a browser 10 s behind the facade's clock
Date.now = () => (1e9 + 2 + 10) * 1000; out.ahead = keepLine(rec);    // one 10 s ahead of it
Date.now = realDate;
pn += 3000; out.plus3 = keepLine(rec);   // the browser's monotonic clock advances: 9.4 → 6.4
// every poll re-anchors on the drive's number (the live deck polls every 2 s; past DRIVE_STALE_MS a snapshot says so instead — below)
driveCall = async () => keepingSt(6.4); await poll(); pn += 5000; out.plus8 = keepLine(rec);   // 1.4
driveCall = async () => keepingSt(1.4); await poll(); pn += 1000; out.plus9 = keepLine(rec);   // 0.4: over
driveCall = async () => keepingSt(14.8); await poll(); out.reanchored = keepLine(rec);
// the drive's word first: a fresh snapshot with no keeping job is a keep that is over
driveCall = async () => ({status: 'ok', job_active: false, job: null, grippers: {}}); await poll(); out.noJob = keepLine(rec);
driveCall = async () => ({status: 'ok', job_active: true, job: {type: 'move_delta', phase: 'moving'}, grippers: {}}); await poll(); out.walking = keepLine(rec);
// no fresh snapshot: no number at all
driveCall = async () => ({status: 'error'}); await poll(); out.noDrive = keepLine(rec);
driveCall = async () => keepingSt(9.4); await poll(); pn += DRIVE_STALE_MS + 1; out.aged = keepLine(rec);
// no flag on the record: no line, whatever the drive keeps
driveCall = async () => keepingSt(9.4); await poll(); out.noFlag = keepLine(CARDS.close); out.junkFlag = keepLine({...CARDS.close, t_keep_until: 'soon'});
"""
    )
    go = "arm held at the previous pose: GO within {} s or it relaxes and the chain ends"
    assert out["behind"] == out["ahead"] == go.format(9), "the browser's clock is not in it"
    assert out["plus3"] == go.format(6) and out["plus8"] == go.format(1)
    assert out["plus9"] == "keep window over — the arm has relaxed; this card will be denied"
    assert out["reanchored"] == go.format(15)
    assert (
        out["noJob"]
        == out["walking"]
        == "keep window over — the arm has relaxed; this card will be denied"
    )
    assert (
        out["noDrive"]
        == out["aged"]
        == "arm held at the previous pose: GO soon — the keep countdown is unavailable (no drive telemetry)"
    )
    assert not any(c.isdigit() for c in out["noDrive"]), "no number without the drive"
    assert out["noFlag"] == out["junkFlag"] == ""


def test_keep_line_waits_for_the_drive_to_report_the_keep():
    """The facade flips the next card the instant its own
    0.15 s poll sees the drive KEEPING; the deck's snapshot is up to a status poll (2 s) older and still
    shows that arm PLAYING, and keepLine read 'over — the arm has relaxed' on about every other fresh
    CLOSE and RELEASE card for up to three seconds. Now a fresh snapshot whose upper_body job is this
    card's chain but not yet the kept stage keeping says the countdown is not in yet (no number, no
    'over'); 'over' is a fresh snapshot with no arm job of the card's chain. The chain is read off the
    job's stage tag 'stage:<t>:<k>:<name>' (the facade's _stage_tag), the id compared as a number so the
    facade's Python repr ('….0' on a whole second) meets the record's JSON, and the kept stage is the
    last arm stage before the card in `stages` — the facade's _watch_waiting match."""
    assert "function chainArmJob(p, d)" in DECK
    assert "if (!arm) return over;" in _fn("keepLine")
    assert "if (!arm.kept) return soon('the drive has not reported the keep yet');" in _fn(
        "keepLine"
    )
    out = _deck(
        r"""
let pn = 5000; performance.now = () => pn;
const rec = {...CARDS.close, t_keep_until: 1e9 + 12};   // chain t: 1, CLOSE 2/3 under the reach's keep
const job = (phase, tag, left) => ({status: 'ok', job_active: true, job: {type: 'upper_body', tag, phase, hold: false, elapsed_s: 4.6, keep_s: 15, keep_left_s: left}, grippers: {}});
// the race: the facade flipped the card on ITS poll; this deck's last poll still shows the reach playing
driveCall = async () => job('playing', 'stage:1:1:reach', null); await poll(); out.playing = keepLine(rec);
out.playingArm = chainArmJob(rec, driveSt); out.rows = kvRows();
// the next poll brings the keep: the countdown
driveCall = async () => job('keeping', 'stage:1:1:reach', 14.8); await poll(); out.thenKeeping = keepLine(rec);
// another chain's arm, a stage-less arm job: not this card's keep (the facade's _watch_waiting denies)
driveCall = async () => job('keeping', 'stage:2:1:reach', 14.8); await poll(); out.otherChain = keepLine(rec);
driveCall = async () => job('playing', 'stage:2:1:reach', null); await poll(); out.otherChainPlaying = keepLine(rec);
driveCall = async () => job('keeping', 'upper_body', 14.8); await poll(); out.stageless = keepLine(rec);
// the chain id as the facade prints it (Python's repr: a whole second carries '.0') against the record's number
driveCall = async () => job('keeping', 'stage:1.0:1:reach', 14.8); await poll(); out.pyRepr = keepLine(rec);
const tf = 1759050000.123456, recF = {...CARDS.lift, t: tf, t_keep_until: tf + 9};
driveCall = async () => job('keeping', `stage:${tf}:1:reach`, 9.4); await poll(); out.fractional = keepLine(recF);
driveCall = async () => job('keeping', 'stage:1759050000.123457:1:reach', 9.4); await poll(); out.fractionalOff = keepLine(recF);
// a record listing its stages: the kept stage is the last ARM stage before this card; an earlier stage's
// keep in a snapshot older still is the chain's arm but not this card's keep yet
const stagesA = [{k: 1, name: 'reach', kind: 'arm', state: 'done'}, {k: 2, name: 'close', kind: 'gripper', state: 'done'}, {k: 3, name: 'lift', kind: 'arm', state: 'done'}, {k: 4, name: 'release', kind: 'gripper', state: 'pending'}];
const rec4 = {...stageCard({k: 4, n: 4, name: 'release', kind: 'gripper', side: 'right', action: 'release'}), stages: stagesA, t_keep_until: 1e9 + 12};
driveCall = async () => job('keeping', 'stage:1:3:lift', 12); await poll(); out.kept = keepLine(rec4);
driveCall = async () => job('keeping', 'stage:1:1:reach', 2.5); await poll(); out.earlier = keepLine(rec4);
driveCall = async () => job('playing', 'stage:1:3:lift', null); await poll(); out.keptPlaying = keepLine(rec4);
driveCall = async () => job('keeping', 'stage:1:3:present', 12); await poll(); out.wrongName = keepLine(rec4);
// a record naming no chain (the bare harness record) takes any arm job
const bare = {state: 'proposed', t_keep_until: 1e9};
driveCall = async () => job('keeping', 'stage:7:1:reach', 8); await poll(); out.bareKeeping = keepLine(bare);
driveCall = async () => job('playing', 'upper_body', null); await poll(); out.barePlaying = keepLine(bare);
driveCall = async () => ({status: 'ok', job_active: false, job: null, grippers: {}}); await poll(); out.bareNoJob = keepLine(bare);
"""
    )
    go = "arm held at the previous pose: GO within {} s or it relaxes and the chain ends"
    wait = "arm held at the previous pose: GO soon — the keep countdown is unavailable (the drive has not reported the keep yet)"
    over = "keep window over — the arm has relaxed; this card will be denied"
    assert out["playing"] == wait and "over" not in wait and not any(c.isdigit() for c in wait)
    assert out["playingArm"]["kept"] is False and out["playingArm"]["job"]["phase"] == "playing"
    assert out["rows"]["job"] == ["RUNNING upper_body · playing", "warn"], "the panel says so too"
    assert out["thenKeeping"] == go.format(15)
    assert out["otherChain"] == out["otherChainPlaying"] == out["stageless"] == over
    assert out["pyRepr"] == go.format(15) and out["fractional"] == go.format(9)
    assert out["fractionalOff"] == over, "a chain id one microsecond off is another chain"
    assert out["kept"] == go.format(12)
    assert out["earlier"] == out["keptPlaying"] == out["wrongName"] == wait
    assert (
        out["bareKeeping"] == go.format(8)
        and out["barePlaying"] == wait
        and out["bareNoJob"] == over
    )


def test_demo_close_card_counts_its_keep_down():
    """The demo drive keeps the reach pose under the close and lift cards and the present pose under
    the release card (a KEEPING job with the fields the real drive serves), pollStatus's DEMO path
    stamps the snapshot's receipt like a real poll, and demoPoll counts the keep down between polls
    and ends it at 0 — so ?demo=close reads 'GO within 12 s', then less, then 'keep window over'."""
    assert "let d = DEMO ? demoPoll() : await driveCall('get_state', {});" in _fn("pollStatus")
    assert (
        "pollProp(); pollStatus(); pollMode(); setInterval(pollProp, 1000); setInterval(pollStatus, 2000); setTimeout(jumpLatest, 50); };"
        in DECK
    ), "the demo polls on, as the live deck does"
    out = _deck(
        r"""
DEMO = true;
let pn = 1000; performance.now = () => pn;
const p = demoStageProp('close'); out.job = {...demoSt.job}; out.active = demoSt.job_active;   // a copy: demoPoll counts the live one down
await pollStatus(); renderProp(p); out.first = $('propwhy').textContent; out.arms = kvRows().arms;
pn += 1400; renderProp(p); out.between = $('propwhy').textContent;   // between polls: the browser's own clock
pn += 3500; await pollStatus(); renderProp(p);
out.later = {why: $('propwhy').textContent, left: demoSt.job.keep_left_s, arms: kvRows().arms};
pn += 8000; await pollStatus(); renderProp(p);
out.over = {why: $('propwhy').textContent, job: demoSt.job, active: demoSt.job_active, last: demoSt.last_result, rows: kvRows()};
// the cards under no keep see no job (a present is chain B's first card); the kept ones each their own
for (const k of ['reach', 'present', 'gripper', 'sidestep']) { demoStageProp(k); out['job_' + k] = demoSt.job; }
demoStageProp('lift'); out.lift = {...demoSt.job}; demoStageProp('release'); out.release = {...demoSt.job};
"""
    )
    j = out["job"]
    assert j["type"] == "upper_body" and j["phase"] == "keeping" and j["keep_left_s"] == 12
    assert j["tag"].startswith("stage:") and j["tag"].endswith(":1:reach") and out["active"] is True
    assert (
        "arm held at the previous pose: GO within 12 s or it relaxes and the chain ends"
        in out["first"]
    )
    assert out["arms"] == ["KEEPING the pose · 12 s left", "warn"]
    assert "GO within 11 s" in out["between"]
    assert out["later"]["left"] == 7.1 and "GO within 7 s" in out["later"]["why"]
    assert out["later"]["arms"] == ["KEEPING the pose · 7 s left", "warn"]
    o = out["over"]
    assert "keep window over — the arm has relaxed; this card will be denied" in o["why"]
    assert o["job"] is None and o["active"] is False and o["last"]["keep_ended"] == "expired"
    assert o["rows"]["job"] == ["idle", "off"] and o["rows"]["arms"] == ["default", "off"]
    assert o["rows"]["last result"][0].endswith("keep expired")
    for k in ("reach", "present", "gripper", "sidestep"):
        assert out["job_" + k] is None, k
    assert out["lift"]["keep_left_s"] == 9 and out["lift"]["tag"].endswith(":1:reach")
    assert out["release"]["keep_left_s"] == 12 and out["release"]["tag"].endswith(":1:present")


def test_head_cam_pane_on_jaw_cards():
    assert "const head = want && wantsHead(p);" in DECK
    out = _deck(
        r"""
out.wants = Object.fromEntries(Object.entries(CARDS).map(([k, p]) => [k, wantsHead(p)]));
out.wantsGrasp = wantsHead(demoGraspProp());
driveSt = {grippers: {right: {side: 'right', state: 'HOLDING', width_mm: 36.2, stale: false, age_s: 0.1}}};
renderPreview(CARDS.lift); prevTick();
out.lift = {head: shown('pvhead'), plan: shown('pvplan'), bev: shown('pvbev'), req: fetched[fetched.length - 1], planSrc: $('prevplan').src};
respond({'X-Oak-Live': '1', 'X-Oak-Size': '1280x800'}); await tick();
let before = marks(); load(640, 400);
out.liftCap = $('prevheadcap').textContent; out.liftMarks = marks() - before;
// the next snapshot is the 'waiting' PNG: no live frame
prevTick(); respond({}); await tick(); before = marks(); load(240, 240);
out.liftNoLive = {cap: $('prevheadcap').textContent, marks: marks() - before};
// the close card carries the reach's grasp block: marks, on a frame of the card's own pose
const close = {...CARDS.close, preview: demoGraspProp().preview};
renderPreview(close); prevTick(); respond(LIVE(close)); await tick(); before = marks(); load(640, 400);
out.close = {cap: $('prevheadcap').textContent, marks: marks() - before, head: shown('pvhead')};
// the standalone gripper card and the sidestep after it
renderPreview(CARDS.gripper); before = marks(); drawHead(); out.gripper = {cap: $('prevheadcap').textContent, marks: marks() - before, head: shown('pvhead')};
renderPreview(CARDS.sidestep); out.sidestep = {head: shown('pvhead'), plan: shown('pvplan')};
"""
    )
    assert out["wants"] == {
        "reach": True,
        "close": True,
        "lift": True,
        "present": True,
        "release": True,
        "open": True,
        "gripper": True,
        "sidestep": False,
        "turn": False,
        "walk": False,
        "arm": False,
    }
    assert out["wantsGrasp"] is True
    assert out["lift"]["head"] and not out["lift"]["plan"] and out["lift"]["bev"]
    assert out["lift"]["req"].startswith("/frame/oak?t=") and out["lift"]["planSrc"] == "", (
        "the HEAD CAM takes the PLAN's slot"
    )
    assert out["liftCap"] == "HEAD CAM · live · right jaw 36 mm" and out["liftMarks"] == 0, (
        "live, no marks: nothing predicted"
    )
    assert out["liftNoLive"] == {"cap": "HEAD CAM · no live frame · right jaw 36 mm", "marks": 0}
    assert (
        out["close"]["head"]
        and out["close"]["marks"] >= 4
        and out["close"]["cap"].startswith("HEAD CAM · card jaws")
    )
    assert out["gripper"]["head"] and out["gripper"]["marks"] == 0
    assert out["gripper"]["cap"].endswith("right jaw 36 mm")
    assert out["sidestep"] == {"head": False, "plan": True}


def test_no_goal_ring_for_turn_sidestep_gripper_and_arm():
    assert "const NO_GOAL = new Set(['upper_body', 'turn_only', 'sidestep', 'gripper']);" in DECK
    assert "rt.status !== 'upper_body' && (p.goal_world" in DECK, "the no-goal guard stays"
    out = _deck(
        r"""
_mapPose = {x: 0.0, y: 0.0, h: 0.0};
const calls = () => $('prevov').getContext('2d').calls;   // created lazily by the first draw
const green = () => calls().filter(c => c[0] === 'stroke' && String(c[1]).startsWith('rgba(80,220,120')).length;
const amber = () => calls().filter(c => c[0] === 'stroke' && String(c[1]).startsWith('rgba(255,170,40')).length;
for (const k of ['turn', 'sidestep', 'gripper', 'arm', 'lift', 'walk']) {
  const g0 = green(), a0 = amber(); renderPreview(CARDS[k]); out[k] = [green() - g0, amber() - a0];
}
"""
    )
    for k in ("turn", "sidestep", "gripper", "arm", "lift"):
        assert out[k][0] == 0, f"{k}: no green goal ring at the map origin"
    assert out["sidestep"][1] == 1, "the strafe's endpoint is the amber dot"
    assert out["walk"] == [1, 0], "control: a walk leg still draws its goal"


def test_release_button_is_one_tap_and_tokenless():
    assert (
        '<button class="rel" onclick="releaseTap(\'right\')" title="open the RIGHT jaws now — no card, no token, never locked: frees a pinched finger; drops what it holds. HALT keeps holding; KILL goes limp">🖐 RELEASE R</button>'
        in DECK
    )
    assert "#rail button.rel{" in DECK
    assert (
        'releases any held arm pose — never locked · jaws freeze (keep holding)">⛔<br/>HALT</button>'
        in DECK
    )
    assert 'two taps within 3 s · jaws limp (drops what it holds)">✕ KILL</button>' in DECK
    body = _fn("releaseTap")
    for word in ("_chainGuard", "_killT", "gateToken", "token", "prompt(", "setTimeout"):
        assert word not in body, word
    assert body.count("driveCall(") == 1
    out = _deck(
        r"""
await releaseTap('right');
out.calls = driveCalls; out.sys = sysLines.slice();
driveCall = async () => ({status: 'error', message: 'no right gripper on this drive (--grippers)'});
await releaseTap('right'); out.refused = sysLines[sysLines.length - 1];
driveCall = async () => ({status: 'error'});
await releaseTap('right'); out.silent = sysLines[sysLines.length - 1];
"""
    )
    assert out["calls"] == [["gripper_release", {"side": "right", "source": "agent_deck"}]]
    assert out["sys"] == ["RELEASE right → sent (seq 3)"], "the reply reaches the log"
    assert out["refused"] == "RELEASE right → REFUSED: no right gripper on this drive (--grippers)"
    assert out["silent"] == "RELEASE right → REFUSED: no reply"


def test_status_rows():
    out = _deck(
        r"""
const R = (gs) => [gripRow(gs, 'right'), gripCls(gs)];
out.holding = R({side: 'right', state: 'HOLDING', width_mm: 36.2, hold_nm: 0.5, tau_fb: -0.46, frozen: false, stale: false, age_s: 0.1, last_command: {action: 'close', status: 'ok'}});
out.off = R({side: 'right', state: 'OFF', width_mm: null, homed: false, stale: false, age_s: 0.2});
out.fault = R({side: 'right', state: 'FAULT', width_mm: 12.4, fault: 'rotor 81 C', stale: false, age_s: 0.1});
out.stale = R({side: 'right', state: 'HOLDING', width_mm: 36, stale: true, age_s: 3.2});
out.silent = R({side: 'right', state: 'UNKNOWN', stale: true, age_s: null, reason: 'no telemetry from the gripper service'});
out.absent = R(undefined);
out.refused = R({side: 'right', state: 'READY', width_mm: 80.1, stale: false, age_s: 0.1, last_command: {action: 'close', epoch: 3, status: 'refused', reason: 'stale: a stop came after it was authorized'}});
out.frozen = R({side: 'right', state: 'HOLDING', width_mm: 52, hold_nm: 0.5, tau_fb: 0.5, frozen: true, stale: false, age_s: 0.1});
out.ready = R({side: 'right', state: 'READY', width_mm: 84, stale: false, age_s: 0.1});
out.left = gripRow(undefined, 'left');
out.job = jobRow({job_active: true, job: {type: 'upper_body', tag: 'stage:1.5:1:reach', phase: 'keeping'}});
out.jobPlaying = jobRow({job_active: true, job: {type: 'upper_body', phase: 'playing'}});
out.jobWalk = jobRow({job_active: true, job: {type: 'move_delta', phase: 'moving'}});
out.jobIdle = jobRow({job_active: false, job: null});
out.jobBare = jobRow({job_active: true, job: {}});
out.jobStr = jobRow({job_active: true, job: 'set_velocity'});
out.arms = armsRow({job_active: true, job: {type: 'upper_body', phase: 'keeping', keep_left_s: 9.4}});
out.armsNoLeft = armsRow({job_active: true, job: {type: 'upper_body', phase: 'keeping', keep_left_s: null}});
out.armsPlaying = armsRow({job_active: true, job: {type: 'upper_body', phase: 'playing'}, upper_body_hold: null});
out.armsHold = armsRow({upper_body_hold: [0.1], upper_body_hold_live: true});
out.armsDefault = armsRow({upper_body_hold: null});
out.result = resultRow({status: 'done', tag: 'stage:1759050000.123456:1:present', elapsed_s: 3.14, held: false, final_pose: [0, 0], keep_s: 15, kept_s: 4.2, keep_ended: 'released', note: null});
out.resultHeld = resultRow({status: 'done', tag: 'upper_body', elapsed_s: 2, held: true});
out.resultWalk = resultRow({status: 'arrived', err_m: 0.03, err_yaw_deg: 1.3, traveled_m: 0.19});
out.resultHalt = resultRow({status: 'halt', source: 'agent_deck'});
// the panel itself, in DEMO (the drive state is demoSt), with an arm job keeping a stage's pose
DEMO = true;
demoSt.job_active = true; demoSt.job = {type: 'upper_body', tag: 'stage:1.0:1:reach', phase: 'keeping', hold: false, elapsed_s: 5.2, keep_s: 15, keep_left_s: 9.4};
demoSt.last_result = {status: 'done', tag: 'stage:1.0:1:reach', elapsed_s: 4.6, held: false, keep_ended: null};
await pollStatus(); out.rows = kvRows();
demoSt.grippers = {right: demoSt.grippers.right, left: {side: 'left', state: 'OFF', width_mm: null, stale: false, age_s: 0.3}};
await pollStatus(); out.rowsL = kvRows();
demoSt.grippers = {}; await pollStatus(); out.rowsNone = kvRows();
"""
    )
    assert out["holding"] == ["R HOLDING 36 mm · 0.50 Nm cmd · 0.46 meas", "warn"]
    assert out["off"] == ["R OFF not homed", "off"]
    assert out["fault"] == ["R FAULT 12 mm — rotor 81 C", "bad"]
    assert out["stale"] == ["R: telemetry stale 3.2 s", "warn"]
    assert out["silent"] == ["R: no telemetry", "off"]
    assert out["absent"] == ["R: not on drive", "off"]
    assert out["refused"] == [
        "R READY 80 mm · last close: refused (stale: a stop came after it was authorized)",
        "on",
    ]
    assert out["frozen"] == ["R HOLDING 52 mm · 0.50 Nm cmd · 0.50 meas · frozen by a stop", "warn"]
    assert out["ready"] == ["R READY 84 mm", "on"]
    assert out["left"] == "L: not on drive"
    assert out["job"] == "RUNNING upper_body · keeping"
    assert out["jobPlaying"] == "RUNNING upper_body · playing"
    assert out["jobWalk"] == "RUNNING move_delta · moving"
    assert (
        out["jobIdle"] == "idle"
        and out["jobBare"] == "RUNNING ?"
        and out["jobStr"] == "RUNNING set_velocity"
    )
    assert out["arms"] == "KEEPING the pose · 9 s left" and out["armsNoLeft"] == "KEEPING the pose"
    assert (
        out["armsPlaying"] == "default"
        and out["armsHold"] == "HOLD streaming now"
        and out["armsDefault"] == "default"
    )
    assert out["result"] == "done · stage:1759050000.123456:1:present · 3.1 s · keep released"
    assert out["resultHeld"] == "done · upper_body · 2.0 s · held"
    assert out["resultWalk"] == "arrived · err_m 0.03 · err_yaw_deg 1.3 · traveled_m 0.19"
    assert out["resultHalt"] == "halt · by agent_deck"
    rows = out["rows"]
    assert rows["job"] == ["RUNNING upper_body · keeping", "warn"]
    assert rows["arms"] == ["KEEPING the pose · 9 s left", "warn"]
    assert rows["gripper R"] == ["R READY 84 mm", "on"]
    assert rows["last result"] == ["done · stage:1.0:1:reach · 4.6 s", ""]
    assert not any("[object Object]" in v[0] for v in rows.values()), rows
    assert out["rowsL"]["gripper L"] == ["L OFF not homed", "off"] and "gripper R" in out["rowsL"]
    assert (
        out["rowsNone"]["gripper R"] == ["R: not on drive", "off"]
        and "gripper L" not in out["rowsNone"]
    )


def test_demo_stage_cards_render():
    assert "const DEMO_KIND = new URLSearchParams(location.search).get('demo');" in DECK
    assert (
        "const DEMO_STAGE_KINDS = ['reach', 'close', 'lift', 'present', 'release', 'gripper', 'sidestep'];"
        in DECK
    )
    assert (
        "demoProp = DEMO_KIND === 'grasp' ? demoGraspProp() : DEMO_STAGE_KINDS.includes(DEMO_KIND) ? demoStageProp(DEMO_KIND) :"
        in DECK
    )
    assert "if (action === 'gripper_release') demoSt.grippers.right = " in _fn("demoDrive")
    out = _deck(
        r"""
DEMO = true;
for (const k of DEMO_STAGE_KINDS) {
  const p = demoStageProp(k); await pollStatus(); renderProp(p);
  out[k] = {what: KIND(p)[1], why: $('propwhy').textContent, head: shown('pvhead'), box: shown('propprev'), state: p.state,
            stage: p.stage || null, n: (p.stages || []).length, src: p.src};
}
demoDrive('gripper_release'); out.released = demoSt.grippers.right;
"""
    )
    assert (
        out["reach"]["what"]
        == "REACH 1/3 · arm stage — the robot stands; arms and waist move — the arm stays out for the next card"
    )
    assert (
        out["reach"]["why"].startswith("REACH 1/3 · upper body: 22 rows") and out["reach"]["head"]
    )
    assert (
        out["close"]["what"]
        == "CLOSE 2/3 · right gripper — squeeze at most 0.5 Nm until the jaws stop, then hold"
    )
    assert "GO within 12 s or it relaxes and the chain ends" in out["close"]["why"]
    assert (
        "gripper right READY 84 mm" in out["close"]["why"] and "carrying" not in out["close"]["why"]
    )
    assert out["lift"]["what"] == "LIFT 3/3 · arm stage — the robot stands; arms and waist move"
    assert (
        "carrying: right HOLDING 36 mm" in out["lift"]["why"]
        and "GO within 9 s" in out["lift"]["why"]
    )
    assert out["present"]["what"].startswith("PRESENT 1/2 · arm stage") and out["present"]["head"]
    assert (
        "present_right" in out["present"]["why"]
        and "carrying: right HOLDING 36 mm" in out["present"]["why"]
    )
    assert (
        out["release"]["what"]
        == "RELEASE 2/2 · open the right gripper — GO only when the person holds it"
    )
    assert "GO within 12 s" in out["release"]["why"]
    assert (
        out["gripper"]["what"]
        == "GRIPPER right · CLOSE — squeeze at most 0.5 Nm until the jaws stall (expect ~36 mm)"
    )
    assert out["gripper"]["head"] and out["gripper"]["src"] == "gripper"
    assert out["sidestep"]["what"] == "SIDESTEP 0.20 m to the robot's LEFT — heading held"
    assert out["sidestep"]["box"] is False, (
        "no HEAD CAM on a sidestep, and DEMO has no /frame/bev: the box hides"
    )
    for k in ("reach", "close", "lift"):
        assert out[k]["n"] == 3 and out[k]["stage"]["n"] == 3
    for k in ("present", "release"):
        assert out[k]["n"] == 2 and out[k]["stage"]["n"] == 2
    kinds = ("reach", "close", "lift", "present", "release", "gripper", "sidestep")
    assert all(out[k]["state"] == "proposed" for k in kinds)
    assert out["released"]["state"] == "READY" and out["released"]["width_mm"] == 92.0


# ---- the viewer: what the browser may relay -----------------------------------------------------


def test_viewer_relays_release_and_get_state_but_never_gripper():
    """POST /api/drive 'gripper' → 400 and no drive call (a jaw MOTION verb: the deck attaches the
    gate token to every drive call); 'gripper_release' → forwarded with its params intact;
    POST /api/probe 'get_state' → the facade's map_pose, tagged _link; nav_upper_body, the
    gripper verbs and nudge are not probes."""
    from fastapi.testclient import TestClient

    from asena.web.g1_real_viewer import build_app

    class FakeDrive:
        def __init__(self):
            self.calls = []

        def call(self, action, params=None):
            self.calls.append((action, dict(params or {})))
            return {"status": "ok", "side": "right", "sent": "release", "seq": 3}

    port = _free_port()
    rep = zmq.Context.instance().socket(zmq.REP)
    rep.setsockopt(zmq.LINGER, 0)
    rep.bind(f"tcp://127.0.0.1:{port}")
    seen: list[dict] = []
    stop = threading.Event()

    def serve():  # the facade's probe REP, answering get_state only
        rep.setsockopt(zmq.RCVTIMEO, 200)
        while not stop.is_set():
            try:
                q = rep.recv_json()
            except zmq.Again:
                continue
            seen.append(q)
            if q.get("action") == "get_state":
                rep.send_json(
                    {
                        "status": "ok",
                        "map_pose": {"position": [1.2, -0.4], "heading_deg": 30.0},
                        "grippers": {},
                    }
                )
            else:
                rep.send_json({"status": "error", "message": f"unexpected {q.get('action')}"})

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    try:
        drive = FakeDrive()
        # the handler reads only probe.endpoint; a DriveClient would also start its own 2 Hz
        # get_state poller against this REP and race the log below
        probe = types.SimpleNamespace(endpoint=f"tcp://127.0.0.1:{port}")
        c = TestClient(build_app(_Tap(), drive=drive, probe=probe))
        r = c.post(
            "/api/drive",
            json={
                "action": "gripper",
                "params": {"side": "right", "verb": "close", "hold_nm": 0.5},
            },
        )
        assert r.status_code == 400 and r.json()["message"] == "action 'gripper' not allowed"
        assert drive.calls == [], "never reached the drive"
        r = c.post(
            "/api/drive",
            json={"action": "gripper_release", "params": {"side": "right", "source": "agent_deck"}},
        )
        assert r.status_code == 200 and r.json() == {
            "status": "ok",
            "side": "right",
            "sent": "release",
            "seq": 3,
        }
        assert drive.calls == [("gripper_release", {"side": "right", "source": "agent_deck"})]
        r = c.post("/api/probe", json={"action": "get_state", "params": {}})
        assert r.status_code == 200
        assert r.json()["map_pose"] == {"position": [1.2, -0.4], "heading_deg": 30.0}
        assert seen == [{"action": "get_state", "params": {"_link": 1}}]
        for a in (
            "nav_upper_body",
            "nav_gripper",
            "gripper",
            "gripper_release",
            "nudge",
            "nav_leg",
        ):
            r = c.post("/api/probe", json={"action": a, "params": {"side": "right"}})
            assert r.status_code == 400 and r.json()["message"] == f"action '{a}' is not a probe", a
        assert len(seen) == 1, "nothing else reached the facade"
    finally:
        stop.set()
        th.join(1)
        rep.close(linger=0)


def test_the_source_pins_hold_without_node():
    """What the other tests pin in the page's text, gathered so a missing node still checks them."""
    assert "async function releaseTap(side)" in DECK
    assert (
        "const isJawCard = " in DECK
        and "const wantsHead = p => isGrasp(p) || isJawCard(p);" in DECK
    )
    assert "function keepLine(p)" in DECK and "function carryLine()" in DECK
    # the keep line waits for the drive's word on the keep
    assert "function chainArmJob(p, d)" in DECK and "const arm = chainArmJob(p, driveSt);" in DECK
    assert "if (!arm.kept) return soon('the drive has not reported the keep yet');" in DECK
    # the drive snapshot's freshness gate and the failed poll's drop
    assert (
        "const driveFresh = () => driveSt != null && performance.now() - _driveAtMs <= DRIVE_STALE_MS;"
        in DECK
    )
    assert "driveSt = null; renderChain(); renderProp(_prop);" in DECK
    assert "let d = DEMO ? demoPoll() : await driveCall('get_state', {});" in DECK
    assert "function gripRow(gs, side)" in DECK and "const gripCls = " in DECK
    assert "put('job', jobRow(d), " in DECK and "put('arms', armsRow(d), " in DECK
    assert "JSON.stringify(d.last_result)" not in DECK, "the last result renders as fields"
    assert "'RUNNING ' + (d.job || '')" not in DECK, "'[object Object]' no more"
    assert (
        "HEAD CAM · ${frameLive() ? 'live' : 'no live frame'} · ${jawCaption(jawSide(_headP))}"
        in DECK
    )
    assert json.dumps(["🦾", "🤏", "🖐", "⇔"])  # the icons the cards use, valid JSON text
