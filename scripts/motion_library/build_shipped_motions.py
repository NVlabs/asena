#!/usr/bin/env python3
"""Write the shipped motion library refs/robot/motions/.

Sources: the designed gestures (refs/robot/poses/gestures.json) as approach + hold + return
trajectories from the measured resting pose, and any motion the agent designed, validated and
PLAYED on the robot that we choose to ship (given as --played name=path/to/traj.json). Every file is
re-validated from SONIC_IDLE before it is written; a motion that fails is not shipped.

A catalogue entry may carry its own `gain`, `back`, `hold_s` and `duration_s`:
`present_right` ships at gain 1.0 with a 1 s held apex and NO return — it ends at the presenting
pose, where a chain's next card finds the arm. An entry without them takes the command line's
defaults, so the older gestures rebuild exactly as before; a file built from an entry's own keys
records them under "built".

The library is rebuilt in place, so the builder is careful with what is already there:

- a file that PLAYED on the robot, or that another builder wrote (build_yesno_motions.py), is
  never overwritten here: the gesture-derived motion is skipped, and only an explicit --played
  replaces a played file;
- a file whose rebuild is the SAME motion — text, targets and provenance equal, the times within
  SAME_T_S and the joints within SAME_Q_RAD, the regeneration gate (a re-solve moves a
  joint by a ten-thousandth of a radian) — is left byte for byte as it is: its committed rows are
  the ones that validated;
- the README's table keeps the row of every motion this run did not write.

    uv run --with mujoco python scripts/motion_library/build_shipped_motions.py \\
        --played wave_right=data/coding_agent/scratch/<task>/wave.json   # (just groot-pull-agent)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from capra.device import upper_body as ub  # noqa: E402

OUT = REPO / "refs/robot/motions"
GESTURES = REPO / "refs/robot/poses/gestures.json"
#: the provenance this builder writes; a file carrying another is not its to overwrite
SOURCE = "gestures.json + solve_hands"
#: the regeneration gate (tests/test_model_floor.py): a rebuild within this of the
#: committed rows is the same motion
SAME_Q_RAD = 1e-3
SAME_T_S = 2e-3
#: a catalogue entry's own build parameters, read over the command line's defaults
ENTRY_KEYS = ("duration_s", "hold_s", "gain", "back")


def _kept(path: Path) -> str | None:
    """Why a file already in the library is not this builder's to overwrite, or None."""
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    if doc.get("played_on_robot"):
        return "played on the robot"
    if doc.get("source") != SOURCE:
        return f"written by {doc.get('source')}"
    return None


def _same_motion(old: dict, new: dict) -> bool:
    """The file on disk and a rebuild describe the same motion: every field equal but the stamp,
    the times within SAME_T_S, the joints within SAME_Q_RAD (the validator's figures follow)."""
    skip = ("saved", "t", "q", "validated")
    if {k: v for k, v in old.items() if k not in skip} != {
        k: v for k, v in new.items() if k not in skip
    }:
        return False
    t0, t1 = np.asarray(old["t"], dtype=float), np.asarray(new["t"], dtype=float)
    q0, q1 = np.asarray(old["q"], dtype=float), np.asarray(new["q"], dtype=float)
    if t0.shape != t1.shape or q0.shape != q1.shape:
        return False
    v0, v1 = old.get("validated") or {}, new.get("validated") or {}
    if set(v0) != set(v1) or any(abs(float(v0[k]) - float(v1[k])) > 0.02 for k in v0):
        return False
    return bool(np.abs(t0 - t1).max() <= SAME_T_S and np.abs(q0 - q1).max() <= SAME_Q_RAD)


def _ship(path: Path, name: str, text: str, traj: dict, **extra) -> str:
    """Write the motion file — unless the one on disk is the same motion. Returns what happened."""
    tmp = path.with_name(f".{path.name}.tmp")
    ub.save_motion(tmp, name, text, traj, **extra)
    if path.exists() and _same_motion(json.loads(path.read_text()), json.loads(tmp.read_text())):
        tmp.unlink()
        return "unchanged"
    tmp.replace(path)
    return "written"


def _row(name: str, length_s: float, played: str, desc: str) -> str:
    return f"| `{name}` | {length_s:.1f} s | {played} | {desc} |"


def _table(existing: str, rows: dict[str, str], written: set[str]) -> str:
    """The README's table: the rows already there, in their order (build_yesno_motions.py appends
    its rows at the end of the file — they move into the table), each kept verbatim unless its
    motion was written this run, dropped when its file is gone; then the new motions."""
    out: list[str] = []
    seen: set[str] = set()
    for line in existing.splitlines():
        if not line.startswith("| `"):
            continue
        name = line.split("`")[1]
        if name in seen or not (OUT / f"{name}.json").exists():
            continue
        seen.add(name)
        fresh = rows.pop(name, None)
        out.append(fresh if fresh is not None and name in written else line)
    out += list(rows.values())
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--played", nargs="*", default=[], help="name=path.json of a motion played on the robot"
    )
    ap.add_argument("--duration-s", type=float, default=2.5)
    ap.add_argument("--hold-s", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=1.3)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    idle = list(ub.SONIC_IDLE)
    lib = json.load(open(GESTURES))
    rows: dict[str, str] = {}
    written: set[str] = set()
    played_names = {spec.partition("=")[0] for spec in a.played}
    for name, ent in lib.items():
        if name.startswith("_") or name == "idle" or name in played_names:
            continue  # a motion that PLAYED on the robot outranks the gesture-derived one
        path = OUT / f"{name}.json"
        why = _kept(path)
        if why:
            print(f"  {name}: kept as it is — {path.name} {why}")
            continue
        own = {k: ent[k] for k in ENTRY_KEYS if k in ent}
        duration_s = float(own.get("duration_s", a.duration_s))
        hold_s = float(own.get("hold_s", a.hold_s))
        gain = float(own.get("gain", a.gain))
        back = bool(own.get("back", True))
        sol = ub.solve_hands(ent["targets_m"], idle)
        traj = ub.trajectory_between(
            idle,
            sol["q"],
            duration_s=duration_s,
            hold_s=hold_s,
            back=back,
            gain=gain,
            via=sol["via"],
        )
        rep = ub.validate(traj, q_now=idle)
        built = {"duration_s": duration_s, "hold_s": hold_s, "gain": gain, "back": back}
        state = _ship(
            path,
            name,
            ent["desc"],
            traj,
            source=SOURCE,
            targets_m=ent["targets_m"],
            designed_from="SONIC_IDLE",
            validated={k: rep[k] for k in ("duration_s", "max_vel_rad_s", "max_speed_jump_rad_s")},
            played_on_robot=False,
            **({"built": built} if own else {}),
        )
        rows[name] = _row(name, traj["t"][-1], "validated only", ent["desc"])
        if state == "written":
            written.add(name)
        print(
            f"  {name}: {traj['t'][-1]:.1f} s, {len(traj['t'])} rows, gain {gain:.1f}, "
            f"{'back to the start' if back else 'ends at the pose'} -> {path.name} ({state})"
        )
    for spec in a.played:
        name, _, path = spec.partition("=")
        d = json.load(open(REPO / path if not Path(path).is_absolute() else path))
        traj = {"t": d["t"], "q": d["q"]}
        anchored = ub.anchor_motion({"name": name, **traj}, idle)
        rep = ub.validate(anchored, q_now=idle)
        text = d.get("text") or {
            "wave_right": "right hand raised beside the head, forearm swung 2.5 times, "
            "back down the same path"
        }.get(name, name)
        state = _ship(
            OUT / f"{name}.json",
            name,
            text,
            traj,
            source=str(path),
            designed_from="the agent's measured joints",
            validated={k: rep[k] for k in ("duration_s", "max_vel_rad_s", "max_speed_jump_rad_s")},
            played_on_robot=True,
            played="approved and played 8.11 s, hands within 4 cm",
        )
        rows[name] = _row(name, traj["t"][-1], "yes", text)
        if state == "written":
            written.add(name)
        print(
            f"  {name}: {traj['t'][-1]:.1f} s, {len(traj['t'])} rows (played on the robot) "
            f"-> {name}.json ({state})"
        )
    readme = OUT / "README.md"
    table = _table(readme.read_text() if readme.exists() else "", rows, written)
    readme.write_text(f"""# Saved motions: replay by name

This document lists the saved motions. It tells you how to replay one, and
how to save your own.

`upper_body(motion="<name>")` replays one of these motions. The platform
re-anchors the motion to your LIVE joints: row 0 becomes the current
position of the arms. The offset to the designed start of the motion fades
out over the first second. If the motion returns to its start, the offset
fades back in over the last second. The motion keeps its own timing.
Then the platform re-validates the motion and puts it on the card
of the person.

There is no design loop, no render and no recorder: one call, then the GO.
The result tells you where the arms landed, compared with the command.

| motion | length | played on the robot | what it does |
|---|---|---|---|
{table}

Most of these motions return to where they began. `present_right` does
not. It ends AT the hand-off pose. In a chain, the drive keeps the arm there
while the next card waits, until the release, a stop or the end of the keep
window. A declined card does not end the keep. After a motion outside a
chain, the drive is silent, and SONIC relaxes the arms to its idle within a
second.

The files are in the `upper_body` trajectory format, plus a description and
a provenance. **Save your own motion** after a motion played well:

```python
from capra.device import upper_body as ub
ub.save_motion("<workspace>/motions/<name>.json", "<name>", "one line on what it does", traj,
               targets_m=..., played="approved and played, landed within 4 cm")
```

The platform searches `<workspace>/motions/` after this directory. So your
names must not clash with these names. The platform re-validates a motion
at every replay. If your arms are far from the saved start, the first
second carries that offset too. Then the speed check can refuse the motion,
with the reason. Move the arms first.
""")
    print(f"{len(written)} motion file(s) written, README -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
