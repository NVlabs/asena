"""`asena.nav` must stay extractable (docs/G1_PLANNER.md).

The claim worth defending is that this planner runs from `(N,3) points plus an
SE(2) pose` with numpy and nothing else — no ROS, no colcon, no workstation.
Everything comparable needs a graph: SysNav vendors CMU's stack and wants a NUC
plus an RTX box, SCAN-Planner is a colcon workspace.

That property is one careless import away at any time, and the failure is
silent: the code keeps working here and stops being liftable. So it is a test,
not a convention. Lifting the directory out as a standalone distribution should
remain a move and a pyproject, never a refactor.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_NAV = pathlib.Path("asena/nav")

#: Third-party imports the planner may use. Deliberately tiny.
ALLOWED_THIRD_PARTY = {"numpy"}

#: Optional, lazily imported, and only by the offline bag reader — which is a
#: development convenience rather than part of the planner. Never at module
#: scope, so an extracted package installs without it.
# urllib is stdlib and was simply missing from the set.
LAZY_ONLY = {"mcap", "mcap_ros2",
             # scipy: morphology/labelling for the global router + frontier
             # extraction — function-local imports, so pure-geometry
             # consumers of asena.nav never pay for it
             "scipy"}

_STDLIB = {
    "__future__", "abc", "argparse", "collections", "dataclasses", "enum",
    "functools", "heapq", "io", "itertools", "json", "math", "os", "pathlib",
    "re", "select", "socket", "struct", "sys", "threading", "time", "typing", "urllib",
    "zlib", "base64", "hashlib", "warnings", "contextlib", "copy", "random",
}


def _modules():
    return sorted(p for p in _NAV.rglob("*.py") if p.name != "__init__.py")


def _imports(path: pathlib.Path, module_scope_only: bool = False):
    """(module_name, is_module_scope) for every import in the file."""
    tree = ast.parse(path.read_text())
    top = {id(n) for n in ast.walk(tree)
           if isinstance(n, ast.Module) for n in n.body}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append((a.name.split(".")[0], id(node) in top))
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module.split(".")[0], id(node) in top))
    return [(m, s) for m, s in out if not module_scope_only or s]


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_no_module_imports_outside_the_package(path):
    """The whole claim in one assertion."""
    for mod, _ in _imports(path):
        if mod == "asena":
            continue                      # asena.nav.* — checked below
        assert (mod in _STDLIB or mod in ALLOWED_THIRD_PARTY
                or mod in LAZY_ONLY), f"{path.name} imports {mod!r}"


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_asena_imports_stay_inside_asena_nav(path):
    """`from asena.agent import ...` would tie the planner to the agent
    runtime and end the extraction story quietly."""
    src = path.read_text()
    for line in src.splitlines():
        line = line.strip()
        if line.startswith(("from asena", "import asena")):
            assert "asena.nav" in line, f"{path.name}: {line}"


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_optional_dependencies_are_lazy(path):
    """mcap must never be imported at module scope: an extracted package has
    to install and plan without the bag reader's dependencies."""
    for mod, module_scope in _imports(path):
        if mod in LAZY_ONLY:
            assert not module_scope, f"{path.name} imports {mod} at module scope"


def test_numpy_is_the_only_third_party_dependency():
    """If this list grows, the release story changes and should be a decision
    rather than a side effect."""
    found = set()
    for path in _modules():
        for mod, _ in _imports(path):
            if mod not in _STDLIB and mod != "asena" and mod not in LAZY_ONLY:
                found.add(mod)
    assert found == ALLOWED_THIRD_PARTY, f"third-party deps: {sorted(found)}"


def test_the_public_api_actually_imports():
    """A package whose __init__ raises is not extractable whatever its imports
    say."""
    import asena.nav as nav
    for name in nav.__all__:
        assert hasattr(nav, name), f"__all__ names {name}, which is absent"


def test_the_two_entry_points_are_exported():
    import asena.nav as nav
    assert callable(nav.plan_to_goal)
    assert callable(nav.repair_trajectory)
