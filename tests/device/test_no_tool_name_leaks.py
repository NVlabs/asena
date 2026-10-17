"""No agent-visible surface may name a tool the device does not serve.

The raw toolset's premise is that a capability like look_closer is something the
agent INVENTS — so the name must be one it can only coin, never encounter.

The agent-visible surfaces, exhaustively:
  1. the MCP schema = served tools' DOCSTRINGS, and their return strings =
     served tools' SOURCE (a trailer that says "use describe_spot" is a
     leak even though describe_spot is absent);
  2. refs/ — the told-surface the read gate allows (brief, frames,
     missions, the workspace template that seeds day-zero notes);
  3. the brief the harness preamble (scripts/coding_agent/preamble.py) builds;
  4. the jail-staged client (asena/device/client.py): its PUBLIC attribute
     names and docstrings — an agent can dir() it, and a name there reads as
     a method the facade serves.

The agent's own workspace may mention anything — its history is its own.
"""
from __future__ import annotations

import inspect
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEndpoint, FakeEvents  # noqa: E402

from asena.device.config import DeviceConfig  # noqa: E402
from asena.device.server import build_toolbox, tool_names  # noqa: E402
from asena.device.tools import Toolbox  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..", "..")

#: the derived-perception, judgment and census tools the device does not serve, plus the
#: amputated patrol-era names — none may surface anywhere the agent reads. A literal
#: list: the device no longer carries the withheld sets it was once derived from, and no served
#: tool (listen is one) may appear here.
NEVER_NAME = sorted({
    "check_options", "checkpoint_author", "checkpoint_begin", "checkpoint_done", "checks",
    "clear_anchor", "describe_spot", "detections", "expert_on", "frontiers", "lap_end",
    "lap_start", "look_closer", "look_down", "map_view", "re_anchor", "report", "rooms",
    "route_checkpoints", "route_load", "route_probe", "run_skill", "verify", "views", "watch",
    "where", "workbench_image",
})



def _params_of(served) -> set:
    """A served tool's own parameter names are not leaks: `observe(views=…)` takes a `views`
    count while no `views` TOOL is served, and the schema must name the parameter."""
    return {p for name in served for p in inspect.signature(getattr(Toolbox, name)).parameters}

def _box():
    box = build_toolbox(DeviceConfig(events_pub=""))
    box.probe = FakeEndpoint({})
    box.main = FakeEndpoint({})
    box.events = FakeEvents()
    return box


#: names that are also ordinary English — only tool-REFERENCE forms count
#: for these, or goto's "where the last half-metre is the wall" trips it
_AMBIGUOUS = {"where", "checks", "views", "rooms", "watch", "listen",
              "state", "report", "pano", "halt", "say", "verify"}


def _hits(text: str, names) -> list[str]:
    """A withheld name in ANY form the agent can read.

    The first version matched only quoted/paren forms,
    so expert_on's docstring saying bare 'look_closer' shipped the
    flagship withheld name into every minimal-arm MCP schema while this
    suite ran green. Now: multi-word names (look_closer, describe_spot,
    expert_on...) are caught as BARE IDENTIFIERS and in spaced/hyphenated
    prose ('look closer'); only names that are also plain English need a
    reference form."""
    out = set()
    for n in names:
        e = re.escape(n)
        if n in _AMBIGUOUS:
            pat = rf"[`'\"]{e}[`'\"]|\b{e}\s*\("
        else:
            # the exact identifier, or the same words spaced — but NOT
            # hyphenated English ("a mid-lap re-anchor" is prose; the
            # tool is re_anchor). Underscore or space, never hyphen.
            spaced = re.escape(n).replace(r"_", r"[ _]")
            pat = rf"\b{spaced}\b"
        if re.search(pat, text or "", re.I):
            out.add(n)
    return sorted(out)


def test_never_name_holds_no_served_tool():
    """A name the device serves cannot be one the agent must never meet."""
    assert not set(NEVER_NAME) & set(tool_names(_box()))


def test_served_tools_never_name_a_withheld_one():
    """Docstrings become the MCP schema; source becomes return strings."""
    box = _box()
    served = tool_names(box)
    withheld = set(NEVER_NAME) - set(served) - _params_of(served)
    for name in served:
        fn = getattr(Toolbox, name)
        for surface, text in (("docstring", inspect.getdoc(fn) or ""),
                              ("source", inspect.getsource(fn))):
            hits = _hits(text, withheld)
            assert not hits, (f"[raw] {name}'s {surface} names withheld "
                              f"tool(s) {hits} — a leak the agent reads")


def test_helper_strings_that_ride_returns_are_scanned_too():
    """A served tool's return can be built by a HELPER (_decorations,
    _propose_and_wait): a refusal that ends 'from your latest views()'
    names a withheld tool from a helper the per-method scan never reads."""
    box = _box()
    served = set(tool_names(box))
    withheld = set(NEVER_NAME) - served - _params_of(served)
    # the PRIVATE helpers a served tool can reach
    import ast
    tree = ast.parse(inspect.getsource(Toolbox))
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    bodies = {f.name: f for f in cls.body
              if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
    reach, seen = set(), list(served)
    while seen:
        fn = bodies.get(seen.pop())
        if fn is None or fn.name in reach:
            continue
        reach.add(fn.name)
        for node in ast.walk(fn):
            if (isinstance(node, ast.Attribute)
                    and node.attr.startswith("_")
                    and node.attr in bodies):
                seen.append(node.attr)
    flat = " ".join(
        n.value for name in reach for n in ast.walk(bodies[name])
        if isinstance(n, ast.Constant) and isinstance(n.value, str))
    hits = _hits(flat, withheld)
    assert not hits, (f"[raw] strings in reachable code name withheld "
                      f"tool(s) {hits} — these ride tool returns")


def test_everything_the_read_gate_allows_is_scanned():
    """refs/ is allowed WHOLESALE by the read gate (scripts/coding_agent/
    harness.py), so the scan walks all of it, not a hand-listed few paths."""
    scanned = set()
    for d, _, fs in os.walk(os.path.join(REPO, "refs")):
        for f in fs:
            if f.endswith((".md", ".json", ".txt")):
                scanned.add(os.path.join(d, f))
    assert len(scanned) > 4, "the walk found nothing — wrong root?"
    for f in sorted(scanned):
        try:
            text = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        hits = _hits(text, NEVER_NAME)
        assert not hits, f"{os.path.relpath(f, REPO)} names {hits}"


def test_the_jail_staged_library_never_names_a_withheld_tool():
    """The jail stages asena/nav/geometry/equirect.py and the client into
    /srv/asena/bin — the agent can read either."""
    staged = ["asena/device/client.py", "asena/nav/geometry/equirect.py"]
    for rel in staged:
        text = open(os.path.join(REPO, rel), encoding="utf-8").read()
        hits = _hits(text, NEVER_NAME)
        assert not hits, f"{rel} (staged in the jail) names {hits}"


def test_the_jail_client_exposes_only_the_arm_invariant_core():
    """An agent that dir()s Robot must learn no name the facade does not
    serve. The client's public surface is the generic call() plus the raw
    sensor reads — nothing else."""
    from asena.device import client as cl
    public = {n for n in dir(cl.Robot) if not n.startswith("_")}
    allowed = {"call", "raw_grid", "raw_pano", "base",
               "timeout_s",
               # coding-agent raw sensor reads: data, not tools —
               # a sensor is never withheld, so these names teach nothing
               "raw_scan", "raw_pose", "raw_body",
               # the head camera's frame, depth and calibration
               "raw_oak", "raw_oak_depth", "raw_oak_calib"}
    extras = public - allowed
    assert not extras, (f"Robot exposes {sorted(extras)} — named wrappers "
                        "teach tool names the arm may withhold; call() is "
                        "the generic path")
    src = open(os.path.join(REPO, "asena/device/client.py"),
               encoding="utf-8").read()
    hits = _hits(src, NEVER_NAME)
    assert not hits, f"client.py mentions {hits}"


def test_the_client_dispatches_generically_without_becoming_an_oracle():
    """Workspace skills call named methods (r.views/r.report/r.frontiers...);
    a missing wrapper must not raise an AttributeError that reads as a
    platform fault. Generic __getattr__ dispatch does that — but it must
    NOT become an oracle: a WITHHELD name and a name that NEVER EXISTED
    must fail identically."""
    from asena.device.client import DeviceError, Robot
    r = Robot(base="http://127.0.0.1:59999")     # nothing listening
    kinds = {}
    for name in ("views", "look_closer", "never_a_tool_at_all"):
        try:
            getattr(r, name)()
        except DeviceError:
            kinds[name] = "DeviceError"
        except AttributeError:
            kinds[name] = "AttributeError"
    assert set(kinds.values()) == {"DeviceError"}, kinds
    # dunder/private lookups must still raise AttributeError, or copy,
    # pickle and hasattr checks silently get a callable
    import copy
    copy.copy(r)
    assert not hasattr(r, "_ipython_canary_method_should_not_exist_")
