"""The agent's grasp text: the refs tell the agent the v1 grasp — the gripper card, the stage
chain with the arm kept between its cards, the sidestep, the saved hand-off — in the words the
platform serves: the keep cap is never a number in agent-facing prose (the card counts down), no
tool the lane withholds is named (tests/device/test_no_tool_name_leaks.py scans refs/ too), and
the head-camera lines stay (tests/test_refs_head_camera.py).

The last section pins the operator's side: the cookbook and WIRE.md. A DENY does not end the
keep, the jaw preflight is told per path, the slip/freeze lines are best effort, the window is the
facade's request, and calibration's `confirm_clear` is on the wire.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REFS = REPO / "refs"

#: the keep cap, in any spelling a ref could leak it as — the refs say "the card counts down"
KEEP_CAP_SPELLINGS = ("15 s", "15 seconds", "15s", "20 s", "20 seconds", "30 s")


def _t(name: str) -> str:
    return (REFS / name).read_text()


def _section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i : text.index(end, i)]


def _flat(text: str) -> str:
    return " ".join(text.split())  # the refs wrap at 80/100 columns


# ---- the brief --------------------------------------------------------------------------------


def test_brief_lists_gripper_stages_and_sideways():
    b = _t("brief_coding_agent.md")
    tools = _section(b, "**A few tools.**", "## Your model of the world")
    for name in ("`gripper(", "sideways_m", "stages=", "`walk(", "`head_look`", "`point_to_3d`"):
        assert name in tools, name
    assert "That is the whole list" in tools
    # the jaws' three actions, in the tool paragraph itself
    flat = _flat(tools)
    assert "open, close until they stop and hold, release" in flat
    # the routing line names the head-camera refs and the procedure
    assert "a grasp needs `robot.md`, `frames.md` and `sensors.md`" in b
    assert "`robot/grasp/README.md`" in b
    # how motion works: a chain is one card per stage; the end while holding
    motion = _section(b, "## How motion works", "## When you think the task is done")
    assert "one card" in _flat(motion) and "ends the chain" in _flat(motion)
    done = _section(b, "## When you think the task is done", "## Your workspace")
    assert "HOLDING" in done and "for the person to take" in _flat(done)


# ---- robot.md ---------------------------------------------------------------------------------


def test_robot_md_has_grasp_v1_and_no_longer_says_you_cannot_grasp():
    r = _t("robot.md")
    assert "## Grasp (v1)" in r
    assert "cannot grasp" not in r
    assert "gripper verb is being built" not in r
    # the:56-60 rewrite: the v1 truth in the Reach section
    reach = _section(r, "## Reach", "### Design a motion fast")
    flat = _flat(reach)
    assert "Both grippers are served" in flat
    assert "`gripper(side, action, width_mm)`" in flat and "`upper_body(stages=[...])`" in flat
    assert "HALT and STOP freeze the jaws" in flat and "KILL makes the jaws limp" in flat
    assert "RELEASE the jaws from the deck" in flat
    # the section itself: the tool, the chain, the keep in words, the chains, the sidestep
    grasp = _section(r, "### Grasp (v1)", "### Replay a saved motion")
    gflat = _flat(grasp)
    for must in (
        "`gripper(side, action, width_mm, summary)`",
        "`upper_body(stages=[...])`",
        "0.02 rad per joint",
        "person's card counts down",
        "`[reach, close, lift]`",
        "`[present, release]`",
        "present_right",
        "0.5 Nm",
        "4 mm above the width that they close to on nothing",
        "the object slipped",
        "`nudge(sideways_m)`",
        "0.12 m to 0.30 m",
        "leaves the object to the person",
    ):
        assert must in gflat, must
    # the twin exclusion, stated
    assert "The twin cannot rehearse a chain" in gflat
    assert "no stages, no jaws, no sideways step" in gflat
    # the hold paragraph gains the one exception, right there
    i = r.index("`hold=True` does NOT hold while you")  # the sentence wraps after "you"
    hold = _flat(r[i : i + 900])
    assert "The one exception is inside a chain" in hold
    assert "keep is not `hold=True`" in hold
    # "Read the play": a chain's record carries its plays per stage
    play = _flat(_section(r, "**Read the play.**", "**Read where the grip settled"))
    assert "The record of a chain" in play and "plays per stage" in play
    # the head-camera bullets stay where they are (tests/test_refs_head_camera.py)
    assert "**A target that you SAW.**" in r and "**z is the height above the real floor**" in r


# ---- the index ----------------------------------------------------------------------------------


def test_index_routes_the_grasp_readme():
    ix = _t("INDEX.md")
    row = next(ln for ln in ix.splitlines() if ln.startswith("| `robot/grasp/README.md`"))
    assert "chain A/B" in row and "the standing spot" in row and "the sidestep" in row
    assert "the keep window" in row and "present_right" in row
    assert "a pick-up of something, or a hand-over" in row
    assert '| `robot.md` § "Grasp (v1)"' in ix


# ---- safety -------------------------------------------------------------------------------------


def test_safety_says_the_jaws_freeze_on_halt_and_release_is_the_persons():
    s = _t("safety.md")
    motion = _flat(_section(s, "## Motion", "## Battery"))
    assert "keeps holding" in motion and "RELEASE" in motion and "limp" in motion
    assert "without a card" in motion
    assert "a keep is not a hold" in motion
    refusals = _flat(s[s.index("## When a tool refuses you") :])
    assert '"not homed"' in refusals and "the person homes the gripper each session" in refusals
    # the head camera's refusals in the same section
    assert "not calibrated" in refusals and "names two pictures" in refusals


# ---- frames -------------------------------------------------------------------------------------


def test_frames_states_the_sidestep_sign():
    f = _t("frames.md")
    body = _section(f, "## The body frame", "## The torso frame")
    assert "sideways_m" in body and "LEFT" in body
    assert "not the y of the map frame" in _flat(body)
    bearings = _section(f, "## Bearings are physical", "## Looks are named from the body")
    assert "sideways_m" in bearings and "LEFT" in bearings


# ---- the grasp README ---------------------------------------------------------------------------


def test_grasp_readme_names_the_chains_the_spot_the_sidestep_and_present_right():
    g = (REFS / "robot/grasp/README.md").read_text()
    flat = _flat(g)
    # the chains as procedures
    assert "## Chain A, pick up: `[reach, close, lift]`" in g
    assert '{"name": "close", "gripper": "right", "width_mm": 36}' in g
    assert '{"name": "present", "motion": "present_right"}' in g
    assert '{"name": "release", "gripper": "right"}' in g
    assert 'via=[*pre["via"], pre["q"]]' in g  # the pre-grasp, then the slide in
    assert 'q_end = reach["q"][-1]' in g  # the join: the next stage from the last row
    # the standing spot, copied from the contact README
    for must in ("`TOE_M`", "`REACH_M`", "standing_spot(", "walk_to_spot(", "0.14 m", "0.24 m"):
        assert must in flat, must
    assert "at least 0.20 m" in flat
    # the sidestep to centre: the bounds, the sign, the map-memory check, the floor
    assert "nudge(sideways_m=" in flat and "0.12 to 0.30 m" in flat and "your LEFT" in flat
    assert "in the MAP" in flat and "look at the floor by that foot" in flat
    # the keep, in words
    assert "## The keep between the cards" in g
    assert "the card counts down" in flat and "keep window expired" in flat
    # present_right: what it is, that it ends AT the presenting pose, the jaw orientation
    assert "## `present_right`" in g
    assert "ENDS THERE" in flat and "does not come back" in flat
    assert "45° from the vertical" in flat and "not yet played on the robot" in flat
    # the scene boxes
    assert '"touch": True' in g and '"name": "counter"' in g
    # the stop-tier map for the jaws, including the service's own guarantee
    assert "## What every stop does to the jaws" in g
    assert "a hold never outlives the gripper process" in flat
    assert "hard-exits 0.3 s after a stalled loop" in flat and "400 ms" in flat
    assert "LIMP" in flat and "never tighter" in flat and "RELEASE R" in flat
    # what is dropped from the design
    assert "pick_geometry" not in g


def test_the_keep_cap_is_words_only_in_the_grasp_text():
    """The number lives in the drive (UB_KEEP_MAX_S) and in the facade's runtime outcome; the
    refs say 'the card counts down' — tests/test_refs.py's earnable scan is the belt over every
    refs/ file, this the pin on the grasp texts."""
    texts = {
        "robot/grasp/README.md": (REFS / "robot/grasp/README.md").read_text(),
        "robot.md § Grasp": _section(_t("robot.md"), "### Grasp (v1)", "### Replay a saved motion"),
        "safety.md": _t("safety.md"),
        "brief_coding_agent.md": _t("brief_coding_agent.md"),
        "frames.md": _t("frames.md"),
        "INDEX.md": _t("INDEX.md"),
    }
    for name, text in texts.items():
        low = text.lower()
        for spelling in KEEP_CAP_SPELLINGS:
            assert spelling not in low, (name, spelling)
        # no "keep... N s" either: a keep is described, never timed
        for m in re.finditer(r"\bkeep\b[^.\n]{0,60}?\b(\d+(?:\.\d+)?)\s*s(?:ec|econds)?\b", low):
            raise AssertionError(f"{name} times the keep: {m.group(0)!r}")
    assert "counts down" in texts["robot/grasp/README.md"]
    assert "counts down" in texts["robot.md § Grasp"]


def test_no_gain_advice_and_no_withheld_tool_in_the_new_readme():
    """The two standing guards, run on the new file by name so a rename cannot drop it out of
    their walks unnoticed: no gain above 1.1 (tests/test_refs_tracking_guidance.py) and no
    tool the device never serves (tests/device/test_no_tool_name_leaks.py)."""
    import importlib
    import sys

    g = _flat((REFS / "robot/grasp/README.md").read_text())
    assert not re.search(r"\bgain\b", g.lower())  # the README gives no gain advice at all
    sys.path.insert(0, str(REPO / "tests" / "device"))
    leaks = importlib.import_module("test_no_tool_name_leaks")

    assert leaks._hits(g, set(leaks.NEVER_NAME)) == []


# ---- the operator's docs: the cookbook and WIRE.md -----------------------------------------

DOCS = REPO / "docs"


def _d(name: str) -> str:
    return (DOCS / name).read_text()


def test_cookbook_has_the_fetch_task_and_the_jaw_lines():
    c = _d("CODING_AGENT_COOKBOOK.md")
    assert "## 4d. A fetch task" in c
    # the raw count — what the Thor's unit SERVES (it passes the twin flags, so `raw+twin` and
    # the twin's nine on top)
    assert "raw+twin 26 tools" in c and "raw 13 tools" not in c and "raw+twin 23 tools" not in c
    assert "serves raw 14 tools" not in c
    # §2 4b: the service, the home each session, the units out of groot-up
    b4 = _flat(_section(c, "4b. For a grasp task", "5. Open the deck's"))
    assert "just groot-gripper-service motion" in b4 and "just groot-gripper home" in b4
    assert "NOT in `groot-up`" in b4
    assert "refuse before any card" in b4 and "not homed" in b4
    # §3: HALT/KILL/RELEASE reach the jaws
    f3 = _flat(_section(c, "## 3. Motion or no motion", "## 4. Start a task"))
    assert "the jaws freeze and keep holding" in f3
    assert "limp" in f3 and "RELEASE R" in f3 and "no token" in f3
    # §5: STOP freezes the jaws too
    f5 = _flat(_section(c, "## 5. During the task", "## 6. Between tasks"))
    assert "STOP cancels only the current job. The jaws freeze too" in f5
    assert "RELEASE R" in f5
    # §7: the hold row gains the keep exception
    s7 = _section(c, "## 7. Troubleshooting", "## 8. Still open")
    assert "Nothing streams a hold between motions; no setting does" not in s7
    assert "except a chain's keep" in s7 and "the card counts down" in s7
    # §4d: the task text, the cards in order, RELEASE, the end while holding, the session
    e = _section(c, "## 4d.", "## 5. During the task")
    fe = _flat(e)
    for must in (
        "**The task text**",
        "REACH 1/3",
        "CLOSE 2/3",
        "LIFT 3/3",
        "PRESENT 1/2",
        "RELEASE 2/2",
        "**RELEASE R.**",
        "**A task ending while holding.**",
        "**The first grasp session, in order.**",
    ):
        assert must in fe, must
    assert fe.index("REACH 1/3") < fe.index("CLOSE 2/3") < fe.index("LIFT 3/3")
    assert fe.index("LIFT 3/3") < fe.index("PRESENT 1/2") < fe.index("RELEASE 2/2")
    ending = _flat(_section(e, "**A task ending while holding.**", "**The record.**"))
    assert "refused" in ending and "RELEASE R" in ending
    # the operator's doc may name the cap; it is the keep window it counts down from
    assert "`UB_KEEP_MAX_S`" in fe and "keep window expired (30 s)" in fe
    assert "keep window expired (15 s)" not in fe


def test_wire_md_documents_keep_s_and_the_new_verbs():
    w = _d("WIRE.md")
    keep = _section(
        w,
        "## :5562, the drive REP: the KEEP window of an arm job",
        "## Facade proposal record",
    )
    for must in (
        "`keep_s: float`",
        "`over: str`",
        "spliced: bool",
        "accepted: {rows, duration_s, hold, keep_s}",
        "keep_left_s",
        "keep_ended",
        '"expired"',
        '"superseded"',
        '"released"',
        "`upper_body_release`",
        "no keep of that tag",
        "stage:<chain_id>:<k>:<name>",
        "the kept pose is gone",
        "row 0 must start at the kept pose",
        '{type:"upper_body", tag, phase',
        "`UB_KEEP_MAX_S`: 30.0",
    ):
        assert must in keep, must
    grip = _section(w, "## :5576 / :5578", "## :5562, the drive REP")
    for must in (
        "`gripper` (token-gated)",
        "`gripper_release` (tokenless)",
        "last_command",
        "last_fire",
        "is not a `gripper` verb",
        "empty width + 4 mm",
    ):
        assert must in grip, must
    fac = _section(w, "## Facade proposal record: the stage chain", "## Other endpoints")
    for must in (
        "`nav_upper_body(stages=[...])`",
        "stage_pending",
        "t_keep_until",
        '`"keep_expired"`',
        '`"stage_timeout"`',
        "stage_k",
        "`nav_gripper`",
        '`src "gripper"`',
        "sideways_m",
        '`src "sidestep"`',
        "leg_target",
        "never `gripper`",
        "nothing approves a card automatically",
    ):
        assert must in fac, must
    # the preview section and the head-camera tables (tests/test_head_oak_units.py)
    assert "## Facade proposal record: the optional `preview` block" in w


def test_wire_md_names_the_token_verbs_the_code_gates():
    """The capability-token section lists exactly the facade's TOKEN_REQUIRED and the drive's
    DRIVE_TOKEN_REQUIRED, read from the code, not typed."""
    import ast

    w = _d("WIRE.md")
    w = _flat(w[w.index("### Capability token") :])

    def frozen(path: str, name: str) -> set:
        tree = ast.parse((REPO / path).read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
                return set(ast.literal_eval(node.value.args[0]))
        raise AssertionError(name)

    facade = frozen("backends/g1_mujoco/nav_facade.py", "TOKEN_REQUIRED")
    drive = frozen("backends/g1_real/sonic/drive_server.py", "DRIVE_TOKEN_REQUIRED")
    named = set(re.findall(r"`([a-z_]+)`", w))
    assert facade <= named, facade - named
    assert drive <= named, drive - named


# ---- the corrected wording: the keep in words, the preflights, best effort, the wire ----------


def test_a_deny_does_not_end_the_keep_in_any_agent_text():
    """The drive ends a keep only through a splice, a release, a stop tier or its expiry
    (drive_server.UpperBodyJob; nav_facade._watch_waiting denies the card and sends no stop): a
    DENY leaves the arm out until the window runs out — said in words, the number never named."""
    grasp = _flat(_section(_t("robot.md"), "### Grasp (v1)", "### Replay a saved motion"))
    assert "the release that ends it" in grasp and "until the window runs out" in grasp
    assert "does NOT end the keep" in grasp
    r = _t("robot.md")
    assert "only while the next card waits" not in _flat(r)
    i = r.index("`hold=True` does NOT hold while you")  # the hold paragraph's exception too
    assert "card declined mid-chain does not end the keep" in _flat(r[i : i + 900])
    readme = _flat((REFS / "robot/grasp/README.md").read_text())
    assert "the release that ends it" in readme and "until the window runs out" in readme
    assert "does not end with the chain" in readme
    assert "only while" not in readme  # neither the keep section nor present_right's
    motions = _flat((REFS / "robot/motions/README.md").read_text())
    assert "only while" not in motions and "A declined card does not end the keep" in motions
    brief = _t("brief_coding_agent.md")
    motion = _flat(_section(brief, "## How motion works", "## When you think the task is done"))
    assert "ends the chain, but it does not end the keep" in motion
    assert "only while the next card waits" not in _flat(brief)
    safety = _flat(_section(_t("safety.md"), "## Motion", "## Battery"))
    assert "a declined card does not end a keep" in safety
    # the operator's texts: the cookbook's fetch walk-through and its hold row
    c = _d("CODING_AGENT_COOKBOOK.md")
    assert "only while the next card waits" not in _flat(c)
    fe = _flat(_section(c, "## 4d.", "## 5. During the task"))
    assert "A DENY ends the chain but NOT the keep" in fe


def test_the_jaw_preflight_is_told_per_path():
    """nav_gripper refuses open/close early off the drive's snapshot, proposes a release unhomed
    (the service homes to the open stop as RELEASING), and a chain's jaw stages get no preflight —
    the service's refusal is the stage's outcome."""
    grasp = _flat(_section(_t("robot.md"), "### Grasp (v1)", "### Replay a saved motion"))
    assert "You can propose a `release` with the jaws not homed" in grasp
    assert "The jaw stage of a chain has no such check" in grasp
    assert "`gripper` refuses before any card when" not in grasp  # the blanket claim
    readme = _flat((REFS / "robot/grasp/README.md").read_text())
    assert "a `release` never" in readme and "a chain's jaw stage only at its GO" in readme
    cook = _d("CODING_AGENT_COOKBOOK.md")
    b4 = _flat(_section(cook, "4b. For a grasp task", "5. Open the deck's"))
    assert "a `release` is proposed even unhomed" in b4 and "NO such preflight" in b4
    assert "a chain's jaw stages refuse before any card" not in b4


def test_the_slip_and_freeze_lines_are_best_effort():
    """_grip_news diffs two snapshots the agent's own calls read; the first read seeds silently
    and a change that comes and goes between reads is not seen."""
    grasp = _flat(_section(_t("robot.md"), "### Grasp (v1)", "### Replay a saved motion"))
    assert "are best effort" in grasp and "the record to trust" in grasp
    assert "your next result carries" not in grasp  # the guarantee
    readme = _flat((REFS / "robot/grasp/README.md").read_text())
    assert "best effort" in readme and "the record to trust" in readme
    assert "A freeze reaches you" not in readme


def test_the_window_is_the_facades_request_and_the_wire_names_confirm_clear():
    """The drive grants min(STAGE_KEEP_S, UB_KEEP_MAX_S), so raising the cap alone lengthens
    nothing; and the gateway's calibrate needs confirm_clear: true and takes w_stroke_mm
    (gripper_core.py)."""
    c = _d("CODING_AGENT_COOKBOOK.md")
    window = _flat(_section(c, "3. The keep window:", "4. The sidestep:"))
    assert "STAGE_KEEP_S" in window and "UB_KEEP_MAX_S" in window
    assert "raise the cap live" not in _flat(c) and "raises it between holds" not in _flat(c)
    grip = _section(_d("WIRE.md"), "## :5576 / :5578", "## :5562, the drive REP")
    assert "confirm_clear: true" in grip and "w_stroke_mm" in grip and "50..120" in grip


# ---- the procedure texts: recipe arguments, the session sync, the jail self-test ---------------

#: a recipe parameter in the named spelling: `just` passes `name=value` after a recipe name as a
#: positional VALUE — `groot-oak-up mode=stereo` exits 2, `groot-up mode=none` ends in the wrong
#: mode, `groot-agent-jail-probe road=bash` takes the wrapper road, `groot-gripper-service
#: mode=motion` starts the telemetry unit — so the operator texts write the word alone,
#: everywhere, although those four recipes strip the prefix
NAMED_SPELLINGS = ("mode=stereo", "mode=none", "mode=coding_agent", "mode=motion", "road=bash")
#: a `just <recipe> <args…>` invocation, to the end of its backticks, table cell or line
_JUST_CALL = re.compile(r"\bjust\s+[\w-]+\s[^`|\n]*")


def _operator_texts() -> dict[str, str]:
    out = {"CLAUDE.md": (REPO / "CLAUDE.md").read_text(), "README.md": (REPO / "README.md").read_text()}
    for root in (DOCS, REFS):
        for path in sorted(root.rglob("*.md")):
            out[str(path.relative_to(REPO))] = path.read_text()
    return out


def test_no_just_invocation_writes_a_recipe_argument_in_the_named_spelling():
    texts = _operator_texts()
    assert {"docs/CODING_AGENT_COOKBOOK.md", "docs/DEPLOYMENT_G1_THOR.md", "CLAUDE.md"} <= set(texts)
    for name, text in texts.items():
        for m in _JUST_CALL.finditer(text):
            for bad in NAMED_SPELLINGS:
                assert bad not in m.group(0), (name, m.group(0))
    # the positional forms, where a session types them
    c = texts["docs/CODING_AGENT_COOKBOOK.md"]
    for must in (
        "`just groot-oak-up stereo`",
        "`just groot-up none`",
        "`just groot-agent-jail-probe bash`",
    ):
        assert must in c, must
    assert "`just groot-up none`" in texts["CLAUDE.md"]
    # §7 keeps the explanation of the trap, and says which recipes strip the prefix
    s7 = _section(c, "## 7. Troubleshooting", "## 8. Still open")
    assert "literally" in s7 and "positional value" in s7
    assert "strip a `mode=` / `road=` prefix" in s7
    assert "`just groot-gripper-service motion`" in s7


def test_the_session_sync_is_sync_all_then_drift():
    """`groot-sync` ships only backends/g1_real/ (scripts/g1_real_sync.sh); the facade's stage
    chain, the device verbs, the deck, the harness and the YAM model ship only with
    groot-sync-all."""
    c = _d("CODING_AGENT_COOKBOOK.md")
    first = _flat(_section(c, "**The first grasp session, in order.**", "2. The head camera calibration"))
    assert "`just groot-sync-all`, then `just groot-drift`" in first
    assert "groot-sync-refs" not in first
    assert "`just groot-sync`" not in first and "`groot-sync` and" not in first
    assert "ships only `backends/g1_real/`" in first  # the clause saying why
    sync = (REPO / "scripts/g1_real_sync.sh").read_text()
    assert "backends/g1_real/" in sync  # the recipe the texts do not rely on ships one tree


def test_the_jail_self_test_names_what_step_9_checks():
    """The cookbook's session names the jail script's step 9 in the script's own terms, and the
    per-session coexistence check that `just groot-grippers` reports."""
    phrase = (
        "the jail script's step 9 (AF_CAN, the facade/drive/lidar ports and the "
        "right gripper service's port :5575 refused)"
    )
    c = _d("CODING_AGENT_COOKBOOK.md")
    assert phrase in _flat(_section(c, "**The first grasp session, in order.**", "2. The head camera calibration"))
    b4 = _flat(_section(c, "4b. For a grasp task", "5. Open the deck's"))
    assert "`just groot-grippers`" in b4 and "`yam_gripper_server` unit and timer" in b4
    assert "`90-capra-grippers.rules`" in b4


def test_the_drive_down_row_is_in_every_stop_table():
    """Every jaw stop tier is drive-mediated (the remote's X/Select, the deck's HALT/KILL and
    RELEASE R) and groot-up restarts drive_motion — the texts say what the jaws do with no drive:
    they keep holding, with no deadman, until a person opens them on the robot's console."""
    phrase = "the drive down or restarting"
    g = (REFS / "robot/grasp/README.md").read_text()
    rows = _section(g, "## What every stop does to the jaws", "## Refusals you will meet")
    row = next(ln for ln in rows.splitlines() if ln.startswith("| " + phrase))
    assert "the person" in row and "console" in row and "no deadman" in row
    assert "just " not in row  # agent-facing: the agent cannot run a recipe
    c = _d("CODING_AGENT_COOKBOOK.md")
    f3 = _flat(_section(c, "## 3. Motion or no motion", "## 4. Start a task"))
    fe = _flat(_section(c, "## 4d.", "## 5. During the task"))
    for text in (f3, fe):
        assert phrase in text
        assert "never run `groot-up` or relaunch `drive_motion` while the jaws hold" in text.lower()
        assert "`just groot-gripper kill`" in text and "`just groot-gripper release`" in text


def test_the_cookbook_expects_what_the_thors_device_unit_serves():
    """The Thor's device unit passes the twin flags (stack_supervisor), which add the twin's tools
    and relabel the toolset `raw+twin`. The expectation is built here with the unit's own config,
    not typed."""
    from capra.device.config import DeviceConfig
    from capra.device.server import build_toolbox, tool_names

    sup = (REPO / "backends/g1_real/stack_supervisor.py").read_text()
    unit = sup[sup.index('"device": {') :][:900]
    for flag in ("--twin-drive", "--twin-socket", "--twin-body-wire"):
        assert flag in unit, flag
    twin = build_toolbox(
        DeviceConfig(
            events_pub="",
            toolset="raw",
            twin_drive="tcp://127.0.0.1:5662",
            twin_socket="ipc:///tmp/simloop.sock",
            twin_body_wire="tcp://127.0.0.1:5673",
        )
    )
    plain = build_toolbox(DeviceConfig(events_pub="", toolset="raw"))
    assert plain.toolset_name == "raw" and len(tool_names(plain)) == 17
    assert twin.toolset_name == "raw+twin" and len(tool_names(twin)) == 17 + 9
    expect = f"device serves {twin.toolset_name} {len(tool_names(twin))} tools"
    c = _d("CODING_AGENT_COOKBOOK.md")
    step4 = _flat(_section(c, "4. Start the operator mode:", "4b. For a grasp task"))
    assert expect in step4, expect


def test_the_carried_pose_clearance_rule_is_in_both_refs_in_words():
    """The device refuses a hold=True pose whose jaws end beyond the planner's clearance; the
    agent must read the rule before being refused — in robot.md's Grasp (v1) carry bullet and its
    hold paragraph, and in the grasp README's CARRY bullet — in words, with the helper that
    measures it, never the radius itself."""
    r = _t("robot.md")
    grasp = _flat(_section(r, "### Grasp (v1)", "### Replay a saved motion"))
    assert "within the planner's clearance" in grasp and "ub.forward_extent(q17)" in grasp
    hold = _flat(r[r.index("`hold=True` does NOT hold while you") :][:1500])
    assert "within the planner's clearance" in hold
    g = _flat(_t("robot/grasp/README.md"))
    assert "within the planner's clearance" in g and "ub.forward_extent(q17)" in g
    for text in (grasp, hold, g):
        assert "0.35" not in text
