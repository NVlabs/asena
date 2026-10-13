"""refs/ invariants.

refs/ is what the operator is TOLD. The demo's claim is that the rest was
EARNED, so the most important property is negative: the lessons §6 lists
as genuinely earnable must not be sitting in refs/ where the agent would
simply read them. These tests are the guard against the slow drift where
every hard-won lesson quietly becomes documentation.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REFS = Path(__file__).resolve().parents[1] / "refs"


def refs_text() -> str:
    """Everything the agent could read from refs/ — including the
    checklist JSON (ships to the robot, read at every check_options call)
    and the WORKSPACE TEMPLATE, which is handed to the agent verbatim at
    day zero and is therefore MORE sensitive than the rest of refs/, not
    less."""
    out = []
    for p in sorted(REFS.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in (".md", ".json", ".txt", ".yaml", ".yml"):
            out.append(p.read_text().lower())
    return "\n".join(out)


# ---- the negative property: earnable lessons are NOT pre-written ------------

#: §6's genuinely-earnable list, as phrases that would give the lesson away.
#: A hit here means the camera is filming a configured system, not a
#: learning one.
EARNABLE_GIVEAWAYS = [
    "15 s", "15 seconds", "first sweep",          # watch arming lag
    "reflects the corridor", "glass reflects",     # night-glass lesson
    "its own reflection",
    "square-on", "square on",                      # door approach
    "20 s", "20 seconds",                          # tracker TTL
    "far wing first", "route order",               # route ordering
    # building priors: the LESSON is "infrastructure concentrates in the
    # lobby / check it first", not the word "lobby" — the patrol graph
    # legitimately names a lobby node, and the agent will see the room on
    # night one regardless. Pin the formulations that would hand the
    # prior over.
    "infrastructure lives", "check the lobby first", "lobby is where",
    "exposure",                                    # lighting-transition trick
]


@pytest.mark.parametrize("phrase", EARNABLE_GIVEAWAYS)
def test_refs_does_not_pre_teach_an_earnable_lesson(phrase):
    assert phrase not in refs_text(), (
        f"refs/ mentions {phrase!r} — that is on the earnable list (§6). "
        "Telling it costs the demo the thing it exists to show; if it is "
        "genuinely a safety fact, move it to safety.md deliberately and "
        "take it off the earnable list in the plan.")


def test_refs_does_carry_the_safety_facts():
    """The positive half: the things that must NOT be learned the hard
    way, checked in safety.md ITSELF — the round-1 version scanned all of
    refs/ for five words and would have passed with safety.md gutted to a
    single heading."""
    t = (REFS / "safety.md").read_text().lower()
    for must, why in (
            ("blind below", "the lidar's low blind cone"),
            ("±1 m", "sighting ranging error"),
            ("20%", "the battery floor"),
            ("halt", "the always-available stop"),
            ("e-stop", "the human's stop"),
            ("nothing automatic stops you", "the guard is OFF, by decision"),
            ("carpet", "unreliable-depth surfaces")):
        assert must in t, f"safety.md lost {why!r} ({must!r})"
    assert len(t) > 1500, "safety.md has been gutted"


#: the modules whose words reach the agent through the device tools: the
#: tools, and the head camera's picture, pins and refusals, its camera
#: model and its calibration loader, whose reasons head_look and
#: point_to_3d pass on verbatim
PLATFORM_PROSE_FILES = (
    "capra/device/tools.py",
    "capra/device/head_view.py",
    "capra/sensors/oak_geometry.py",
    "capra/sensors/head_oak_calib.py",
    "capra/device/client.py",  # Robot's docstrings: the agent's code reads them
)

#: the parts of a module the agent reads when the rest is the harness's:
#: the device server's /raw/oak* replies, which Robot.raw_oak* raise
#: word for word as DeviceError
PLATFORM_PROSE_PARTS = {
    "capra/device/server.py": ("_ask", "_OAK_DEPTH_NOTE", "_raw_oak"),
}


def _strings(tree) -> list[str]:
    import ast as _ast
    return [node.value.lower() for node in _ast.walk(tree)
            if isinstance(node, _ast.Constant) and isinstance(node.value, str)]


def _named_parts(rel: str, names) -> dict:
    """The top-level functions and assignments of `rel` named `names`."""
    import ast as _ast
    found = {}
    for node in _ast.parse((REFS.parent / rel).read_text()).body:
        if isinstance(node, _ast.FunctionDef | _ast.AsyncFunctionDef):
            if node.name in names:
                found[node.name] = node
        elif isinstance(node, _ast.Assign):
            for t in node.targets:
                if isinstance(t, _ast.Name) and t.id in names:
                    found[t.id] = node
    return found


def _platform_prose() -> str:
    """Every string literal the agent can read out of the device tools —
    tool returns and refusal prose. §6's framing rule counts these as
    TAUGHT, and watch() once carried earnable lesson #1 ("first sweep
    takes a while after arming") verbatim."""
    import ast as _ast
    out = []
    for rel in PLATFORM_PROSE_FILES:
        out += _strings(_ast.parse((REFS.parent / rel).read_text()))
    for rel, names in PLATFORM_PROSE_PARTS.items():
        for node in _named_parts(rel, names).values():
            out += _strings(node)
    return "\n".join(out)


def test_the_platform_prose_scan_reads_every_file_it_names():
    """A renamed module must fail here, not drop out of the scan in silence."""
    for rel in PLATFORM_PROSE_FILES:
        assert (REFS.parent / rel).is_file(), rel
    for rel, names in PLATFORM_PROSE_PARTS.items():
        assert set(_named_parts(rel, names)) == set(names), (rel, names)
    prose = _platform_prose()
    assert "rulers are camera pixels" in prose  # head_look's own words (tools.py)
    assert "not one you looked at" in prose  # the pins' refusal (head_view.py)
    assert "not calibrated" in prose  # the calibration loader's reasons
    assert "stale beyond" in prose  # /raw/oak's refusal (server.py)
    assert "exactly as the camera sent it" in prose  # Robot.raw_oak (client.py)


@pytest.mark.parametrize("phrase", EARNABLE_GIVEAWAYS)
def test_the_platform_prose_does_not_pre_teach_either(phrase):
    assert phrase not in _platform_prose(), (
        f"a tool return or refusal teaches {phrase!r} — platform prose "
        "counts as TAUGHT (§6); the agent must be able to EARN it")


# ---- the workspace template ----------------------------------------------------


def test_the_template_contains_only_the_files_it_should():
    """An allow-list, so a helpfully-added example skill or a pre-seeded
    note cannot ride the template into every day-zero workspace unnoticed."""
    t = REFS / "workspace_template"
    allowed = {"README.md", "notes.md", "normal.md", "skills/README.md",
               "proposals/.gitkeep", "scratch/.gitkeep"}
    actual = {str(p.relative_to(t)) for p in t.rglob("*") if p.is_file()}
    assert actual == allowed, (
        f"unexpected template content: {actual ^ allowed} — the template "
        "is handed to the agent verbatim; additions are day-zero knowledge")


def test_the_workspace_template_is_empty_but_shaped():
    """Day zero must be reproducible: the template is the shape, with no
    content the agent did not put there."""
    t = REFS / "workspace_template"
    for d in ("skills", "proposals", "scratch"):
        assert (t / d).is_dir(), f"template is missing {d}/"
    for f in ("notes.md", "normal.md"):
        body = (t / f).read_text()
        assert "day zero" in body.lower()
        # the entry FORMAT is taught
        assert "- [platform:" in body and "bullet" in body.lower()
        # no lessons smuggled in as "examples"
        assert len(body) < 500, f"{f} has content — day zero must be empty"


def test_a_pull_from_the_robot_is_not_a_push():
    """groot-bags-pull rsyncs FROM the Thor to the Mac. The guard must not
    read the robot-as-source shape as a push of some odd local path."""
    pull = ("groot-bags-pull:\n"
            "    rsync -a -e '{{sshq}}' --include='*.mcap' --exclude='*' "
            "{{groot_host}}:{{groot_root}}/bags/ bags/\n")
    assert _offending_sync_sources(pull) == []
    # and a push with the same flags is still caught
    push = ("groot-sync-bad:\n"
            "    rsync -a -e '{{sshq}}' logbook/ {{groot_host}}:{{groot_root}}/\n")
    assert _offending_sync_sources(push) == ["logbook/"]


def _rsync_sources(just_text: str) -> list[str]:
    """Every local path a groot recipe rsyncs TO the robot.

    Joins backslash continuations FIRST: most recipes wrap, so a
    line-by-line scan sees `rsync` and `{{groot_host}}` on different lines
    and matches almost nothing. That is exactly how the first version of
    this guard ended up matching zero recipes and being unable to fail."""
    joined = just_text.replace("\\\n", " ")
    out = []
    for line in joined.splitlines():
        if "rsync" not in line or "{{groot_host}}" not in line:
            continue
        # a PULL (the robot is the source, a local path follows it) ships
        # nothing to the robot — groot-bags-pull brings bags to the Mac.
        # Only the robot-as-DESTINATION shape is a push worth guarding.
        after = line.split("{{groot_host}}", 1)[1]
        trailing = [t for t in after.split()[1:] if t and not t.startswith("-")]
        if trailing:
            continue
        # the source is the last token before the destination
        pre = line.split("{{groot_host}}")[0]
        toks = [t for t in pre.split() if t and not t.startswith("-")
                and t not in ("rsync",)]
        if toks:
            out.append(toks[-1])
    return out


def test_the_sync_source_parser_actually_matches_the_recipes():
    """The previous version of the guard below used a regex that matched
    ZERO recipes, so it was a test that could not fail. This
    pins the parser itself: it must SEE the real recipes."""
    just = (REFS.parent / "just/g1-real.just").read_text()
    srcs = _rsync_sources(just)
    assert len(srcs) >= 4, f"the parser sees only {srcs} — it is not parsing"
    assert any(s.startswith("capra/") for s in srcs)
    assert any(s.startswith("refs/") for s in srcs)


#: what a groot recipe is ALLOWED to rsync to the robot. An allow-list,
#: not a denylist: a first version rejected three exact strings, so any OTHER way
#: of writing the root sailed through.
_SYNC_ALLOWED = ("capra/", "backends/", "refs/", "scripts/")

# The ONE thing outside the repo that may reach the Thor, and only as this exact path: the
# promoted catalog. Exact match, not a prefix: logbook/ itself — laps.jsonl, the scoreboard, the
# census GT — stays flagged (the teeth below prove it). single FILES a recipe pushes (never a
# tree): the object file `groot-twin-objects` ships to /tmp
_SYNC_ALLOWED_EXACT = ("{{file}}",)


def _offending_sync_sources(just_text: str) -> list[str]:
    return [s for s in _rsync_sources(just_text)
            if s not in _SYNC_ALLOWED_EXACT
            and not s.lstrip("./").startswith(_SYNC_ALLOWED)]


def test_no_sync_recipe_ships_the_repo_root_to_the_robot():
    """Every groot-sync recipe targets a NAMED subdirectory from the
    allow-list. A root-level recipe would silently ship the agent's
    workspace and the logbook that scores it to the Thor."""
    just = (REFS.parent / "just/g1-real.just").read_text()
    assert _offending_sync_sources(just) == []


@pytest.mark.parametrize("bad_src", [
    "./", ".", "{{justfile_directory()}}/", "auto_g1/", "auto_g1.nosync/",
    "../auto_g1.nosync/", "logbook/", "../auto_g1.nosync/logbook/",
    "../auto_g1.nosync/logbook/catalog/../", "../auto_g1.nosync/logbook/catalog",
])
def test_that_guard_would_catch_a_bad_recipe(bad_src):
    """Teeth: the REAL guard function must flag each bad source's teeth-test re-implemented the check inline, so weakening the real
    one left the teeth green."""
    bad = ("groot-sync-everything:\n"
           f"    rsync -a --exclude x {bad_src} "
           "{{groot_host}}:{{groot_root}}/\n")
    assert _offending_sync_sources(bad) == [bad_src]


# ---- the layout (docs/CODING_AGENT.md) --------------------------------------


def test_the_g1_real_sync_stays_scoped():
    """The one shell-based sync: it must stay pointed at backends/g1_real."""
    sh = (REFS.parent / "scripts/g1_real_sync.sh").read_text()
    assert '"$REPO_ROOT/backends/g1_real/"' in sh
