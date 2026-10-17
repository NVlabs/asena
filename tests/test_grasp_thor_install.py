"""The Thor side of the grasp lane: the installer, the sync script and the three recipes that bring
SAM and GraspGenX up on the robot's computer, and the runbook that describes them.

The tests pin what can be pinned off the robot: the installer's promises (strict bash, no sudo, never the SONIC port, never a write
into the venv six stack units run from, the pins it does not honour said in print), its control
flow when nothing is installed (which step failed, which fallback), a weight file cut short, what
the sync script may ship and where it lands, and the words of the runbook.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "scripts/g1/install_grasp_thor.sh"
SYNC = REPO / "scripts/g1/grasp_sync.sh"
JUST = REPO / "just/g1-real.just"
FALLBACK = "the pipeline will use the geometric candidates"
HOME_WEIGHTS = Path.home() / ".asena/weights"


def _code_lines(path: Path) -> list[str]:
    """The script's lines that are not comments (a heredoc's python lines count as code)."""
    return [ln for ln in path.read_text().splitlines() if not ln.lstrip().startswith("#")]


def _recipe(name: str) -> str:
    """One recipe of just/g1-real.just: its header line and its indented body."""
    lines = JUST.read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if re.match(rf"^{re.escape(name)}\b.*:\s*$", ln))
    body = [lines[i]]
    for ln in lines[i + 1 :]:
        if ln and not ln.startswith((" ", "\t")):
            break
        body.append(ln)
    return "\n".join(body)


def _run(args, env_extra: dict, tmp: Path) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp / "home"),  # nothing of the real home is looked at or written
        "TMPDIR": str(tmp),
        **env_extra,
    }
    (tmp / "home").mkdir(exist_ok=True)
    return subprocess.run(
        ["bash", str(INSTALL), *args], capture_output=True, text=True, env=env, timeout=120
    )


def _fake_python(path: Path, status: int) -> Path:
    """A `python` that reads nothing and exits `status`: the script's interpreter checks see it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\nexit {status}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# ---- the installer's promises -----------------------------------------------------------------


def test_the_installer_is_strict_bash_and_never_sudo():
    text = INSTALL.read_text()
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "\nset -euo pipefail\n" in text
    assert INSTALL.stat().st_mode & stat.S_IXUSR
    for ln in _code_lines(INSTALL):
        assert not re.search(r"\bsudo\b", ln), ln
    # the syntax, on whatever bash runs the tests (the Mac's is 3.2, the Thor's 5.2)
    assert subprocess.run(["bash", "-n", str(INSTALL)], capture_output=True).returncode == 0


def test_the_assumptions_and_the_dropped_pins_are_at_the_top():
    head = INSTALL.read_text().split("\nset -euo pipefail\n")[0]
    assert "ASSUMPTIONS" in head
    for k in range(1, 10):
        assert re.search(rf"^#   A{k}  ", head, re.M), f"A{k}"
    assert "PINS NOT HONOURED" in head
    for pin in ("torch>=2.1,<2.7", "torchvision<0.22", "numpy==1.26.4", "diffusers==0.11.1"):
        assert pin in head, pin
    # ...and the run says it too, where the operator reads it
    text = INSTALL.read_text()
    assert "torch<2.7 is RELAXED" in text
    assert "ASENA_OVERLAY.txt" in text


def test_the_installer_writes_into_the_graspgenx_venv_only():
    """The runtime venv (ASENA_PY) runs six stack units: nothing is installed into it. What SAM 3
    would add there is printed for a person, never executed."""
    installing = re.compile(r'^(uv pip install\b|"\$\w+" -m pip\b.*\binstall\b)')
    making = re.compile(r'^(uv venv\b|"\$\w+" -m venv\b)')
    seen = 0
    for ln in _code_lines(INSTALL):
        s = ln.strip()
        if installing.match(s):
            assert '"$GGX_PY"' in s and "--no-deps" in s, ln
            seen += 1
        if making.match(s):
            assert '"$GGX_VENV"' in s, ln
            seen += 1
    assert seen == 5  # three ways to install (uv, the venv's pip, the base's pip), two to make
    text = INSTALL.read_text()
    # the one function that installs: every branch targets the GraspGenX venv, with --no-deps
    body = text.split("pip_install() {", 1)[1].split("\n}\n", 1)[0]
    installs = [
        ln
        for ln in body.splitlines()
        if " install " in ln and not ln.strip().startswith(("say", "die"))
    ]
    assert len(installs) == 3
    for ln in installs:
        assert '"$GGX_PY"' in ln and "--no-deps" in ln, ln
    # PyPI only when asked for, never by itself
    assert 'ALLOW_PYPI="${GRASP_ALLOW_PYPI:-0}"' in text and '[ "$ALLOW_PYPI" = 1 ]' in body
    # no import leaves a.pyc in the base venv; the venv written through is its own tree
    assert "export PYTHONDONTWRITEBYTECODE=1" in text
    assert "check_venv_is_its_own ||" in text and "check_graspgenx_is_the_clone ||" in text
    # the base venv is the runtime venv, named by its python as every unit names it (ASENA_PY)
    assert 'ASENA_HOME="$(abspath "${ASENA_HOME:-$HOME/asena}")"' in text
    assert 'BASE_PY="$(abspath "${ASENA_PY:-$ASENA_HOME/.venv/bin/python}")"' in text
    assert 'BASE_VENV="$(dirname "$(dirname "$BASE_PY")")"' in text
    assert '"${GRASP_GGX_VENV:-$ASENA_HOME/.venv_graspgenx}"' in text
    assert '"${ASENA_WEIGHTS:-$HOME/.asena/weights}"' in text  # where segment.py looks
    # ultralytics neither probes the network nor pip-installs what it misses while this runs
    assert "export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false" in text


def test_the_sonic_port_is_never_the_servers():
    text = INSTALL.read_text()
    assert "GGX_PORT=5791" in text
    assert "--port 5556" not in text
    for ln in text.splitlines():
        if "5556" in ln:
            assert "SONIC" in ln, ln  # named only to warn about it


def test_the_fallback_lines():
    text = INSTALL.read_text()
    assert f"GraspGenX is not usable on the Thor: {FALLBACK}" in text
    assert "plan with --generator geometric" in text  # when it answers although the stage failed
    assert '--model "$WEIGHTS/$model"' in text  # the selftest loads the file that was verified
    assert (
        "locate.py --live http://192.168.123.166:5580" in text
    )  # SAM's: the Mac against the robot
    # the gripper comes from the repo's generator, by running it
    assert '"$GGX_PY" "$GRASP_DIR/yam_graspgenx.py" --out "$ASSETS"' in text
    assert 'GRASP_DIR="$ASENA_ROOT/backends/g1_real/grasp"' in text


# ---- its control flow, with nothing installed --------------------------------------------------


def test_a_run_with_nothing_there_names_the_step_and_the_fallback(tmp_path):
    fake = _fake_python(tmp_path / "base/bin/python", 3)
    r = _run(
        [],
        {
            "ASENA_WEIGHTS": str(tmp_path / "no_weights"),
            "ASENA_PY": str(fake),
            "GRASP_GGX_VENV": str(tmp_path / "ggx_venv"),
            "GRASP_GGX_SRC": str(tmp_path / "no_clone"),
        },
        tmp_path,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "*** FAILED · stage 'sam' · step: the venv SAM runs in" in out
    assert "exited 3" in out  # the interpreter's own status, from the stage's EXIT trap
    assert "*** FAILED · stage 'ggx' · step: what `just groot-grasp-sync` copied" in out
    assert "is not a GraspGenX checkout" in out
    assert "stage smoke: skipped, stage ggx failed" in out
    assert out.count(f"fallback: GraspGenX is not usable on the Thor: {FALLBACK}") == 1
    assert "fallback: SAM is not usable on the Thor" in out
    summary = out[out.index("what is usable on") :]
    assert re.search(r"SAM 2\.1\s+NOT usable", summary)
    assert re.search(r"SAM 3\s+not installed", summary)
    assert re.search(r"GraspGenX\s+NOT usable", summary)
    assert FALLBACK in summary
    # and nothing was made
    assert not (tmp_path / "ggx_venv").exists() and not (tmp_path / "no_weights").exists()


def test_a_weight_cut_short_is_caught_by_its_size(tmp_path):
    """rsync --partial leaves a file with the right name when a transfer is cut: the size the Mac
    measured is checked before anything loads it."""
    ok = _fake_python(tmp_path / "base/bin/python", 0)
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "sam2.1_b.pt").write_bytes(b"half a file")
    r = _run(
        ["check", "--quick"],
        {"ASENA_WEIGHTS": str(weights), "ASENA_PY": str(ok)},
        tmp_path,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "sam2.1_b.pt is 11 bytes, the Mac's copy is 161935802" in out
    assert "just groot-grasp-sync" in out
    assert "READ-ONLY" in out and "quick" in out


def test_check_takes_no_stage_and_quick_goes_with_check(tmp_path):
    for args in (["check", "sam"], ["--quick"], ["everything"]):
        r = _run(args, {}, tmp_path)
        assert r.returncode == 2, (args, r.stdout, r.stderr)
    r = _run(["--help"], {}, tmp_path)
    assert r.returncode == 0 and "check --quick" in r.stdout and "smoke" in r.stdout


def test_a_read_only_run_makes_no_venv_and_links_nothing(tmp_path):
    """`check` looks: a weight lying elsewhere is not linked in, and no venv appears."""
    ok = _fake_python(tmp_path / "base/bin/python", 0)
    home = tmp_path / "home"
    (home / "Downloads").mkdir(parents=True)
    (home / "Downloads/sam2.1_b.pt").write_bytes(b"x")
    r = _run(
        ["check", "--quick"],
        {"ASENA_PY": str(ok), "GRASP_GGX_VENV": str(tmp_path / "ggx_venv")},
        tmp_path,
    )
    assert r.returncode == 1
    assert "sam2.1_b.pt is not in" in r.stdout
    assert not (home / ".asena").exists() and not (tmp_path / "ggx_venv").exists()


# ---- what this Mac staged is what the installer expects (skipped where it is not staged) -------


def _extras() -> list[tuple[str, str]]:
    block = INSTALL.read_text().split('EXTRAS="\n', 1)[1].split('\n"\n', 1)[0]
    return [tuple(ln.split(":", 1)) for ln in block.splitlines() if ln.strip()]


def test_the_extras_are_pinned_and_the_wheelhouse_holds_each():
    extras = _extras()
    assert len(extras) == 21
    for mod, req in extras:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*", req), req
        assert re.fullmatch(r"[a-z0-9_]+", mod), mod
    # the pins GraspGenX asks for and Python 3.12 / CUDA 13 cannot have are not among them
    reqs = {req for _, req in extras}
    assert "diffusers==0.35.2" in reqs and "timm==1.0.30" in reqs
    text = INSTALL.read_text()
    # scipy's build follows the base venv's numpy, decided where the imports are tried
    assert '("1.15.3" if numpy.__version__.startswith("1.") else "1.18.1")' in text
    assert not any(req.startswith(("torch", "numpy", "huggingface")) for req in reqs)
    house = HOME_WEIGHTS / "graspgenx/wheelhouse_linux_aarch64_cp312"
    if not house.is_dir():
        pytest.skip("the aarch64 wheelhouse is not staged on this machine")
    wheels = [w.name.lower().replace("-", "_") for w in house.glob("*.whl")]
    # scipy is not among the extras: its build follows the base venv's numpy (1.x or 2.x)
    assert any(w.startswith("scipy_1.18.1_cp312") for w in wheels)
    assert any(w.startswith("scipy_1.15.3_cp312") for w in wheels)
    for _, req in extras:
        name, version = req.split("==")
        stem = f"{name.lower().replace('-', '_')}_{version}_"
        hit = [w for w in wheels if w.startswith(stem)]
        assert hit, f"no wheel for {req} in {house}"
        assert all("aarch64" in w or w.endswith("none_any.whl") for w in hit), hit


def test_the_known_sizes_are_this_macs_files():
    text = INSTALL.read_text()
    known = dict(re.findall(r'^\s+(\S+)\) echo "(\d+) [0-9a-f]{64}" ;;$', text, re.M))
    # sam3.pt's entry is Hugging Face's published listing (nobody here held the gated file)
    assert known.pop("sam3.pt") == "3450062241"
    assert set(known) == {"sam2.1_b.pt", "sam2.1_l.pt", "epoch_736.pth", "epoch_1056.pth"}
    release = HOME_WEIGHTS / "graspgenx/graspgenx_checkpoints/release"
    files = {
        "sam2.1_b.pt": HOME_WEIGHTS / "sam2.1_b.pt",
        "sam2.1_l.pt": HOME_WEIGHTS / "sam2.1_l.pt",
        "epoch_736.pth": release / "gen/epoch_736.pth",
        "epoch_1056.pth": release / "dis/epoch_1056.pth",
    }
    there = {k: f for k, f in files.items() if f.is_file()}
    if not there:
        pytest.skip("the weights are not staged on this machine")
    for name, f in there.items():
        assert f.stat().st_size == int(known[name]), name


# ---- the sync script: what may travel, and where it lands --------------------------------------


def test_the_sync_script_ships_only_asena_home_trees_and_never_into_the_mirror():
    text = SYNC.read_text()
    assert "\nset -euo pipefail\n" in text
    code = "\n".join(_code_lines(SYNC))
    assert "--delete" not in code and "sudo" not in code
    pushes = [
        ln.strip()
        for ln in text.replace("\\\n", " ").splitlines()
        if ln.strip().startswith("push ")
    ]
    assert len(pushes) == 5  # the model files, the rest, the clone, the tools; and one repair pass
    for ln in pushes:
        m = re.search(r'(\S+) "\$\(dest (\S+)\)"$', ln)
        assert m, ln
        src, dst = m.groups()
        assert src.startswith(('"$WEIGHTS/', '"$SRC/')), ln
        assert dst in (".asena/weights/", ".asena/src/GraspGenX/", ".asena/src/graspgenx_tools/"), (
            ln
        )
        assert "--exclude .git" in ln or "graspgenx_tools" in ln, ln
    clone = next(ln for ln in pushes if "src/GraspGenX/" in ln)
    for must in ("--exclude /ext", "--exclude .venv", "--exclude /assets/x_grippers"):
        assert must in clone, must
    # the Thor's side is its home's .asena/, never the mirror of the repo
    assert "ASENA_ROOT" not in code and "groot_root" not in code
    assert 'dest() { echo "$HOST:$1"; }' in text


@pytest.mark.skipif(
    not all(shutil.which(t) for t in ("rsync", "shasum", "sha256sum")),
    reason="needs rsync, shasum and sha256sum",
)
def test_the_sync_rehearsal_copies_the_trees_without_git_ext_or_venv(tmp_path):
    w, src, dest = tmp_path / "weights", tmp_path / "src", tmp_path / "thor_home"
    rel = w / "graspgenx/graspgenx_checkpoints/release"
    for f, body in (
        (w / "sam2.1_b.pt", b"sam"),
        (rel / "gen/epoch_736.pth", b"gen"),
        (rel / "dis/epoch_1056.pth", b"dis"),
        (rel / "gen/config.yaml", b"cfg"),
        (w / "graspgenx/graspgenx_checkpoints/.git/objects/big", b"history"),
        (w / "graspgenx/wheelhouse_linux_aarch64_cp312/six-1.17.0-py2.py3-none-any.whl", b"whl"),
        (src / "GraspGenX/graspgenx/__init__.py", b""),
        (src / "GraspGenX/pyproject.toml", b""),
        (src / "GraspGenX/.git/HEAD", b"ref"),
        (src / "GraspGenX/ext/graspgenx_checkpoints/x", b"a link on the Mac"),
        (src / "GraspGenX/.venv/pyvenv.cfg", b""),
        (src / "GraspGenX/assets/x_grippers/yam_finray/config.json", b"{}"),
        (src / "GraspGenX/assets/proc_grippers/p/config.json", b"{}"),
        (src / "graspgenx_tools/ggx_infer_npz.py", b""),
    ):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body)
    env = {**os.environ, "ASENA_WEIGHTS": str(w), "ASENA_SRC": str(src)}
    r = subprocess.run(
        ["bash", str(SYNC), "--local", str(dest)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "identical on both machines" in r.stdout
    got = {str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()}
    for must in (
        ".asena/weights/sam2.1_b.pt",
        ".asena/weights/graspgenx/graspgenx_checkpoints/release/gen/epoch_736.pth",
        ".asena/weights/graspgenx/graspgenx_checkpoints/release/gen/config.yaml",
        ".asena/weights/graspgenx/wheelhouse_linux_aarch64_cp312/six-1.17.0-py2.py3-none-any.whl",
        ".asena/src/GraspGenX/graspgenx/__init__.py",
        ".asena/src/GraspGenX/assets/proc_grippers/p/config.json",
        ".asena/src/graspgenx_tools/ggx_infer_npz.py",
    ):
        assert must in got, must
    assert not any("/.git/" in p or "/ext/" in p or "/.venv/" in p for p in got), sorted(got)
    assert not any(p.startswith(".asena/src/GraspGenX/assets/x_grippers") for p in got)
    # other bytes under the same size and time: rsync would leave the file; the sha256 sees it,
    # and one pass that ignores size and time repairs it. A file that exists only over there
    # (a checkpoint someone put on the Thor) is not this script's to judge.
    bad = dest / ".asena/weights/sam2.1_b.pt"
    bad.write_bytes(b"cut")
    os.utime(bad, (1, 1))
    os.utime(w / "sam2.1_b.pt", (1, 1))
    (dest / ".asena/weights/only_on_the_thor.pt").write_bytes(b"theirs")
    r = subprocess.run(
        ["bash", str(SYNC), "--local", str(dest)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "the copies differ: sending the model files again" in r.stdout
    assert "identical on both machines" in r.stdout
    assert bad.read_bytes() == b"sam"
    assert (dest / ".asena/weights/only_on_the_thor.pt").read_bytes() == b"theirs"


def test_the_sync_script_says_what_is_missing_and_sends_nothing(tmp_path):
    env = {**os.environ, "ASENA_WEIGHTS": str(tmp_path / "w"), "ASENA_SRC": str(tmp_path / "s")}
    r = subprocess.run(
        ["bash", str(SYNC), "--local", str(tmp_path / "dest")],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert r.returncode == 1
    assert r.stdout.count("*** missing on this Mac") == 4 and "nothing sent" in r.stdout
    assert not (tmp_path / "dest/.asena").exists()


# ---- the three recipes -------------------------------------------------------------------------


def test_the_three_recipes():
    sync, install, check = (_recipe(f"groot-grasp-{n}") for n in ("sync", "install", "check"))
    assert sync.splitlines()[1].strip() == (
        "ASENA_THOR_HOST={{groot_host}} bash scripts/g1/grasp_sync.sh"
    )
    # the installer travels as one file, into the mirror's scripts/g1/, and runs there
    rsyncs = [ln for ln in install.splitlines() if "rsync" in ln]
    assert len(rsyncs) == 1
    assert rsyncs[0].split()[-2:] == [
        "scripts/g1/install_grasp_thor.sh",
        "{{groot_host}}:{{groot_root}}/scripts/g1/",
    ]
    assert "bash {{groot_root}}/scripts/g1/install_grasp_thor.sh {{stages}}" in install
    assert "tee /tmp/grasp-install.log" in install and "bash -o pipefail" in install
    assert "install_grasp_thor.sh" in check and 'bash "$f" check {{args}}' in check
    # the Thor's paths (ASENA_HOME, ASENA_ROOT, ASENA_PY) travel with the command
    assert "{{thor_env}} bash {{groot_root}}/scripts/g1/install_grasp_thor.sh" in install
    assert '{{thor_env}} bash "$f" check {{args}}' in check
    assert "rsync" not in check  # read-only: it ships nothing
    for body in (sync, install, check):
        for bad in ("sudo", "--allow-motion", "5556", "--delete", "deploy.sh"):
            assert bad not in body, bad
        assert "{{groot_host}}" in body


def test_the_recipes_add_no_out_of_repo_source_to_a_recipe_line():
    """tests/test_refs.py lets a recipe rsync only named subtrees of the repo to the robot. The
    weights and the clone are not repo files: their rsyncs are in scripts/g1/grasp_sync.sh, and
    the section's only recipe-level push is the installer itself."""
    section = JUST.read_text().split("# GRASP PERCEPTION ON THE THOR", 1)[1]
    pushed = [
        ln.split("{{groot_host}}")[0].split()[-1]
        for ln in section.replace("\\\n", " ").splitlines()
        if "rsync" in ln and "{{groot_host}}:" in ln and not ln.lstrip().startswith("#")
    ]
    assert pushed == ["scripts/g1/install_grasp_thor.sh"]


# ---- the runbook ------------------------------------------------------------------------------

DOCS = REPO / "docs"


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_runbook_gives_the_install_sequence_and_the_per_grasp_steps():
    r = (DOCS / "GRASP_PERCEPTION.md").read_text()
    install = _flat(r[r.index("## 2. Install") : r.index("## 3. Where the planner runs")])
    seq = _flat(r[r.index("### 2.2 Sync, install and check") : r.index("The installer runs these stages")])
    order = [
        seq.index(s)
        for s in (
            "just groot-sync-all",
            "just groot-grasp-sync",
            "just groot-grasp-install",
            "just groot-grasp-check",
        )
    ]
    assert order == sorted(order)
    # the weights' sources are named where the sync script sends the operator (§2)
    for must in ("ultralytics", "NVlabs/GraspGenX", "torch<2.7", "never writes into the runtime venv"):
        assert must in install, must
    where = _flat(r[r.index("## 3. Where the planner runs") : r.index("## 4. Per grasp")])
    assert "--host 127.0.0.1 --port 5791" in where and "5556" in where
    per_grasp = _flat(r[r.index("## 4. Per grasp") : r.index("## 5. When a piece")])
    steps = [per_grasp.index(f"**{k}. ") for k in range(1, 7)]
    assert steps == sorted(steps)
    for must in (
        "**1. Look.**",
        "**2. Pick a point or a box**",
        "**3. Plan.**",
        "**4. Preview, before any card.**",
        "**5. Cards.**",
        "just groot-gripper calibrate right --yes",
        "http://<thor-ip>:8092/",
        "six cards: OPEN, PRE-GRASP, SLIDE IN, close, LIFT, CARRY",
    ):
        assert must in per_grasp, must
    limits = _flat(r[r.index("## 7. Known limits") : r.index("## 8. Reference")])
    for must in (
        "SONIC puts the hand 1–3 cm from its command",
        "does not repeat from run to run",
        "The waist yaws 2–4°",
        "Stereo depth on a shiny wrapper is poor",
        "HOLDING reading is unreliable until `just groot-gripper calibrate right --yes`",
        "leaves little reach",
    ):
        assert must in limits, must
    sam3 = _flat(r[r.index("## 6. SAM 3") : r.index("## 7. Known limits")])
    assert "https://huggingface.co/facebook/sam3" in sam3 and "has never run" in sam3
    assert "~/.asena/weights/sam3.pt" in sam3 and "just groot-grasp-install sam3" in sam3
    assert "**Never 5556**" in r and "The geometric candidates" in r


def test_the_runbook_and_the_installer_point_at_things_that_exist():
    r = (DOCS / "GRASP_PERCEPTION.md").read_text()
    # the sections the installer's fallback lines send the operator to
    install = INSTALL.read_text()
    assert 'DOC="docs/GRASP_PERCEPTION.md"' in install
    assert "$DOC §4" in install and "## 4. Per grasp" in r
    assert "$DOC §6" in install and "## 6. SAM 3" in r
    # every recipe the runbook names is a recipe
    recipes = JUST.read_text()
    named = set(re.findall(r"just ((?:groot|thor)-[a-z0-9-]+)", r))
    assert {"groot-grasp-sync", "groot-grasp-install", "groot-grasp-check"} <= named
    for name in sorted(named):
        assert re.search(rf"^{re.escape(name)}\b", recipes, re.M), name
    # every repo path it names is there
    for path in sorted(set(re.findall(r"`((?:backends|scripts|docs|tests|refs)/[\w./-]+)`", r))):
        assert (REPO / path).exists(), path
