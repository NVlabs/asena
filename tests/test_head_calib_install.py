"""Installing the head-OAK calibration.

install.py gates a solved session past solve.py's `trustworthy`, merges it with the capture's
camera record into the ONE file the robot reads, checks that file with the device server's own
loader, and writes it atomically with a history copy; the recipe ships it over ssh stdin, never
rsync. The good session here is real end to end: synthetic frames under the OAK's 14-coefficient
lens, solved by solve.build_result, installed by install.py, loaded by
asena.sensors.head_oak_calib.
"""

import copy
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402
from test_head_calib import OAK14, SPEC, K, _synthetic_frames, _truth  # noqa: E402

from asena.sensors.head_oak_calib import load_head_calib  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_real/head_calib"))
import install  # noqa: E402
import solve  # noqa: E402

JUST = (REPO / "just/g1-real.just").read_text()
DEVICE = "18443010D1F4E81200"
# the strong prism set of tests/test_oak_geometry.py: its model folds inside the frame
STRONG14 = OAK14.copy()
STRONG14[8:12] = [2e-3, -5e-4, -1.5e-3, 3e-4]
STRONG14[12:14] = [0.02, -0.015]


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """(result.json, intrinsics.json) of a session that passes every gate: 12 frames solved
    under the OAK lens, camera 3.7 cm off the stock slot (the synthetic rig's offset)."""
    _, X, Y = _truth()
    frames = _synthetic_frames(np.random.default_rng(21), X, Y, SPEC, n=12, dist=OAK14)
    d = tmp_path_factory.mktemp("solve")
    (d / "session.json").write_text(json.dumps({"side": "right"}))
    result, _ = solve.build_result(frames, K, OAK14, SPEC, d)
    intr = {
        "K": K.tolist(),
        "dist": OAK14.tolist(),
        "width": 1280,
        "height": 800,
        "model": "CameraModel.Perspective",
        "socket": "CAM_A",
        "device_id": DEVICE,
        "depthai": "3.8.0",
        "frame_geometry": None,
    }
    return json.loads(json.dumps(result)), intr


def _session(root: Path, name: str, result: dict, intr: dict, side: str = "right") -> Path:
    s = root / name
    s.mkdir(parents=True)
    (s / "result.json").write_text(json.dumps(result, indent=2))
    (s / "intrinsics.json").write_text(json.dumps(intr, indent=2))
    (s / "session.json").write_text(json.dumps({"side": side}))
    return s


def _main(argv, capsys) -> tuple[int, str]:
    rc = install.main([str(a) for a in argv])
    return rc, capsys.readouterr().out


def _moved(result: dict, dx_mm=0.0, rot_deg=0.0, std_scale=1.0, side=None) -> dict:
    """The result with its camera moved along torso x and turned about torso z."""
    r = copy.deepcopy(result)
    T = np.array(r["T_torso_cam_optical"])
    T[:3, :3] = Rotation.from_euler("z", rot_deg, degrees=True).as_matrix() @ T[:3, :3]
    T[0, 3] += dx_mm / 1000
    r["T_torso_cam_optical"] = T.round(6).tolist()
    r["camera_position_std_mm"] = [round(v * std_scale, 4) for v in r["camera_position_std_mm"]]
    if side:
        r["side"] = side
    return r


def _inverted(r, i):
    r["T_torso_cam_optical"] = solve.inv(np.array(r["T_torso_cam_optical"])).round(6).tolist()


def _pre_adr122(r, i):  # a result.json from before the rotation sigma existed
    for k in (
        "camera_rotation_std_deg",
        "leave_one_out_rotation_spread_deg",
        "solved_at",
        "git",
        "fk_source",
        "side",
    ):
        del r[k]


#: case -> (the mutation of result / intrinsics, words the one failure must contain)
GATES = {
    "untrustworthy": (lambda r, i: r.update(trustworthy=False), "did not call it trustworthy"),
    "frames_lt_8": (
        lambda r, i: r.update(
            frames_used=7,
            leave_one_out_translation_spread_mm=None,
            leave_one_out_rotation_spread_deg=None,
        ),
        "7 frames used (at least 8",
    ),
    # one step above the gate, whatever it is (raised against the first real sessions)
    "rms_gt_max": (
        lambda r, i: r.update(rms_px=install.MAX_RMS_PX + 0.1),
        f"reprojection rms {install.MAX_RMS_PX + 0.1} px (at most {install.MAX_RMS_PX})",
    ),
    "loo_gt_10mm": (
        lambda r, i: r.update(leave_one_out_translation_spread_mm=10.5),
        "leave-one-out translation spread 10.5 mm (at most 10)",
    ),
    "loo_rot_gt_max": (
        lambda r, i: r.update(
            leave_one_out_rotation_spread_deg=round(install.MAX_LOO_ROTATION_DEG + 0.2, 6)
        ),
        f"leave-one-out rotation spread {round(install.MAX_LOO_ROTATION_DEG + 0.2, 6):g} deg "
        f"(at most {install.MAX_LOO_ROTATION_DEG:g})",
    ),
    "rot_std_gt_0_5": (
        lambda r, i: r.update(camera_rotation_std_deg=[0.1, 0.6, 0.1]),
        "camera rotation 1-sigma [0.1, 0.6, 0.1] deg (at most 0.5",
    ),
    "far_from_prior": (_inverted, "from the stock D435-slot prior (more than 0.2 m or 30 deg"),
    "no_rotation_std": (_pre_adr122, "re-solve with the current solve.py"),
    "dist_8": (lambda r, i: i.update(dist=i["dist"][:8]), "8 distortion coefficients"),
    "model_fisheye": (
        lambda r, i: i.update(model="CameraModel.Fisheye"),
        "distortion model CameraModel.Fisheye is not Perspective",
    ),
    # what the frames said they were (capture.py's frame_geometry, cam_a.frame_geometry), by
    # head_oak_calib.frame_geometry_mismatch, the rule calib_matches applies to live frames
    "frames_undistorted": (
        lambda r, i: i.update(frame_geometry=_fg(i, dist=[0.0] * 14)),
        "the image was undistorted by depthai (a pinhole image)",
    ),
    "frames_other_size": (
        lambda r, i: i.update(frame_geometry=_fg(i, width=640, height=400)),
        "the frame's own transformation says 640x400, the calibration 1280x800",
    ),
    # positive evidence of another camera model used to pass
    "frames_half_fx": (
        lambda r, i: i.update(frame_geometry=_fg(i, K=_scaled(i["K"], fx=0.5))),
        "the frame's own transformation says fx 283.6, the calibration 567.2: a scaled or "
        "cropped image",
    ),
    "frames_other_lens": (
        lambda r, i: i.update(frame_geometry=_fg(i, dist=[OAK14[0] + 0.01, *OAK14[1:]])),
        f"the frame's own transformation says k1 {OAK14[0] + 0.01:.6g}, the calibration "
        f"{OAK14[0]:.6g}: another lens model",
    ),
    "frames_fisheye": (
        lambda r, i: i.update(frame_geometry=_fg(i, model="CameraModel.Fisheye")),
        "the frame's own transformation says the CameraModel.Fisheye model",
    ),
}


def _scaled(K, fx=1.0, fy=1.0, cx=1.0, cy=1.0) -> list:
    """K with fx, fy, cx and cy multiplied."""
    K = np.array(K, dtype=float)
    K[0, 0] *= fx
    K[1, 1] *= fy
    K[0, 2] *= cx
    K[1, 2] *= cy
    return K.tolist()


def _fg(intr: dict, **kw) -> dict:
    """A frame_geometry record as capture.py writes it: the lens's own, unless kw says else."""
    return {
        "K": intr["K"],
        "dist": intr["dist"],
        "model": intr["model"],
        "width": intr["width"],
        "height": intr["height"],
        **kw,
    }


def test_frame_geometry_refuses_only_on_evidence(good):
    """A raw frame at the native size passes; so does a record that says nothing (none, or
    depthai 3.8.0's default transformation: identity K, no coefficients, size 0x0), since
    enableUndistortion=False is the guard and P2-1 confirms what the frames carry. Float noise
    between the EEPROM record and the frame's transformation is not evidence either."""
    result, intr = good
    eye = np.eye(3).tolist()
    for fg in (
        None,
        _fg(intr),
        {"K": intr["K"], "dist": [], "model": "", "width": 0, "height": 0},
        {"K": eye, "dist": [], "model": "CameraModel.Perspective", "width": 0, "height": 0},
        # the same lens as 8 coefficients (its trailing six are zero): the same model
        _fg(intr, dist=intr["dist"][:8]),
        # noise: fx 0.1 %, cy 0.2 % (the bound is 0.5 %), every coefficient 5e-5 off (1e-4)
        _fg(intr, K=_scaled(intr["K"], fx=1.001, cy=0.998), dist=[v + 5e-5 for v in OAK14]),
    ):
        assert install.gate(result, {**intr, "frame_geometry": fg}) == [], fg
    # a synthetic lens with no distortion at all: raw and pinhole are the same image
    flat = {**intr, "dist": [0.0] * 14}
    assert install._frame_geometry_fails({**flat, "frame_geometry": _fg(flat)}) == []
    # past the bounds it is evidence: cx 0.6 % off, one coefficient 2e-4 off
    for fg in (
        _fg(intr, K=_scaled(intr["K"], cx=1.006)),
        _fg(intr, dist=[*OAK14[:4], OAK14[4] + 2e-4, *OAK14[5:]]),
    ):
        (why,) = install.gate(result, {**intr, "frame_geometry": fg})
        assert why.startswith("the captured frames are not the image the intrinsics describe")


@pytest.mark.parametrize("case", list(GATES))
def test_install_refuses_with_the_failing_gate(case, good, tmp_path, capsys):
    result, intr = copy.deepcopy(good)
    assert install.gate(result, intr) == []
    mutate, words = GATES[case]
    mutate(result, intr)
    fails = install.gate(result, intr)
    assert len(fails) == 1 and words in fails[0], fails
    s = _session(tmp_path, "20260928-101500_right", result, intr)
    home = tmp_path / "home"
    home.mkdir()
    rc, out = _main([s, "--one-arm", "--home", home], capsys)
    assert rc == 1 and "REFUSED, nothing written" in out and words in out
    assert not (home / ".asena").exists()
    ship = tmp_path / "ship.json"
    assert _main([s, "--one-arm", "--out", ship], capsys)[0] == 1 and not ship.exists()


def test_every_failing_gate_is_named(good, tmp_path, capsys):
    result, intr = copy.deepcopy(good)
    rms = install.MAX_RMS_PX + 0.5
    result.update(rms_px=rms, camera_rotation_std_deg=[0.7, 0.1, 0.1])
    assert len(install.gate(result, intr)) == 2
    s = _session(tmp_path, "s", result, intr)
    rc, out = _main([s, "--one-arm", "--out", tmp_path / "f"], capsys)
    assert rc == 1 and f"rms {rms:g} px" in out and "rotation 1-sigma [0.7, 0.1, 0.1]" in out


def test_the_prior_distance_is_printed_and_recorded_not_gated_finely(good, tmp_path, capsys):
    """A mount 12 cm and 12 deg off the stock slot installs (only a gross miss refuses), and
    the distance is printed and kept in the provenance."""
    result, intr = good
    off = _moved(result, dx_mm=120, rot_deg=12)
    d_m, d_deg = install.pose_gap(np.array(off["T_torso_cam_optical"]), install.prior_T())
    assert 0.1 < d_m < install.PRIOR_GROSS_M and 10 < d_deg < install.PRIOR_GROSS_DEG
    assert install.gate(off, intr) == []
    home = tmp_path / "home"
    home.mkdir()
    rc, out = _main([_session(tmp_path, "off", off, intr), "--one-arm", "--home", home], capsys)
    assert rc == 0 and f"{d_m:.3f} m and {d_deg:.2f} deg from the stock D435-slot prior" in out
    prov = json.loads((home / install.TARGET).read_text())["provenance"]
    assert prov["prior"]["distance_m"] == pytest.approx(d_m, abs=1e-4)
    assert prov["prior"]["angle_deg"] == pytest.approx(d_deg, abs=1e-3)
    assert prov["sessions"][0]["prior_distance_m"] == pytest.approx(d_m, abs=1e-4)
    # past either gross bound it is refused, and the distance is printed all the same
    for kw in ({"dx_mm": 215}, {"rot_deg": 31}):
        bad = _moved(result, **kw)
        fails = install.gate(bad, intr)
        assert len(fails) == 1 and "stock D435-slot prior" in fails[0]
        rc, out = _main(
            [_session(tmp_path, f"gross{kw}", bad, intr), "--one-arm", "--out", tmp_path / "x"],
            capsys,
        )
        assert rc == 1 and "deg from the stock D435-slot prior;" in out


def test_install_is_atomic_with_a_history_copy(good, tmp_path, monkeypatch):
    doc1, why = install.build([_session(tmp_path, "s", *good)], one_arm=True)
    assert why == []
    doc2 = copy.deepcopy(doc1)
    doc2["provenance"]["installed_at"] = "2026-09-28T12:00:00-07:00"  # other bytes
    home = tmp_path / "home"
    home.mkdir()
    target = install.write_home(doc1, home)
    assert install.write_home(doc2, home) == target == home / ".asena/head_oak_calib.json"
    assert target.read_bytes() == install.encode(doc2)
    hist = home / ".asena/head_calib_history"
    copies = sorted(hist.iterdir())
    assert sorted(p.read_bytes() for p in copies) == sorted(install.encode(d) for d in (doc1, doc2))
    for p in copies:  # byte-identical, named by stamp and calib_id
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert re.fullmatch(rf"\d{{8}}-\d{{6}}_{sha[:12]}\.json", p.name)
    assert not list((home / ".asena").rglob("*.tmp"))
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in copies)
    assert stat.S_IMODE(hist.stat().st_mode) == stat.S_IMODE(hist.parent.stat().st_mode) == 0o700

    # a swap that fails leaves the installed file whole, no temporary, and no history entry
    def fail(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(install.os, "replace", fail)
    doc3 = copy.deepcopy(doc1)
    doc3["provenance"]["installed_at"] = "2026-09-28T13:00:00-07:00"
    with pytest.raises(OSError):
        install.write_home(doc3, home)
    assert target.read_bytes() == install.encode(doc2)
    assert sorted(hist.iterdir()) == copies and not list((home / ".asena").rglob("*.tmp"))


def test_write_atomic_temporaries_are_unique(tmp_path, monkeypatch):
    """Two writers at once each swap in their own bytes: B runs whole between A's write and A's
    rename, and A still installs A's bytes, from a temporary of its own."""
    target = tmp_path / "head_oak_calib.json"
    a, b = b"A" * 4096, b"B" * 100
    real, temps = os.replace, []

    def replace(src, dst):
        temps.append(Path(src))
        if len(temps) == 1:  # A has written and fsynced; B runs to completion first
            install.write_atomic(target, b)
            assert target.read_bytes() == b
            assert Path(src).read_bytes() == a  # A's temporary is untouched by B
        real(src, dst)

    monkeypatch.setattr(install.os, "replace", replace)
    install.write_atomic(target, a)
    assert target.read_bytes() == a
    tmp_a, tmp_b = temps
    assert tmp_a != tmp_b and tmp_a.parent == tmp_b.parent == tmp_path
    assert tmp_a.name.startswith("head_oak_calib.json.") and tmp_a.suffix == ".tmp"
    assert list(tmp_path.iterdir()) == [target]
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_installed_file_loads_with_the_device_loader(good, tmp_path, capsys):
    result, intr = good
    s = _session(tmp_path, "20260928-101500_right", result, intr)
    home = tmp_path / "home"
    home.mkdir()
    rc, out = _main([s, "--one-arm", "--home", home], capsys)
    assert rc == 0, out
    target = home / install.TARGET
    calib, why = load_head_calib(target)
    assert calib is not None, why
    data = target.read_bytes()
    assert calib.calib_id == hashlib.sha256(data).hexdigest()[:12]
    assert f"calib_id {calib.calib_id}" in out
    assert np.abs(calib.T_torso_cam - np.array(result["T_torso_cam_optical"])).max() < 1e-6
    assert np.array_equal(calib.K, K) and np.array_equal(calib.dist, OAK14)
    assert (calib.width, calib.height, calib.device_id) == (1280, 800, DEVICE)
    assert np.allclose(calib.pos_std_m, np.array(result["camera_position_std_mm"]) / 1000)
    assert np.allclose(calib.rot_std_rad, np.radians(result["camera_rotation_std_deg"]))
    for k in (
        "rms_px",
        "frames_used",
        "leave_one_out_translation_spread_mm",
        "leave_one_out_rotation_spread_deg",
        "consistency",
    ):
        assert calib.quality[k] == result[k]
    prov = calib.provenance
    assert prov["chosen"] == s.name and len(prov["sessions"]) == 1
    assert prov["sessions"][0]["side"] == "right"
    # one arm (--one-arm): recorded as not cross-checked, and said so on the terminal
    assert prov["cross_checked"] is False and prov["arm_disagreement"] == []
    assert (
        "WARNING: one arm only (--one-arm): the camera was NOT cross-checked against the left "
        "arm" in out
    )
    assert prov["sessions"][0]["solved_at"] == result["solved_at"]
    assert (prov["git_sha"], prov["git_dirty"]) == (result["git"]["sha"], result["git"]["dirty"])
    assert prov["fk_source"] == result["fk_source"] and prov["installed_at"]
    assert prov["prior"]["distance_m"] == pytest.approx(0.0374, abs=0.001)
    assert calib.doc["depth"] is None and calib.doc["tcp"] is None
    # the file the recipe ships (--out) is the same document and loads the same way
    ship = tmp_path / "ship.json"
    assert _main([s, "--one-arm", "--out", ship], capsys)[0] == 0
    shipped, why = load_head_calib(ship)
    assert shipped is not None, why
    assert stat.S_IMODE(ship.stat().st_mode) == 0o600
    assert np.array_equal(shipped.T_torso_cam, calib.T_torso_cam)


def test_a_lens_the_loader_refuses_is_not_installed(good, tmp_path, capsys):
    """Every gate passes, but the lens model folds inside the frame: the device's loader would
    refuse the file, so it is never written."""
    result, intr = copy.deepcopy(good)
    intr["dist"] = STRONG14.tolist()
    assert install.gate(result, intr) == []
    home = tmp_path / "home"
    home.mkdir()
    rc, out = _main([_session(tmp_path, "s", result, intr), "--one-arm", "--home", home], capsys)
    assert rc == 1
    assert (
        "the device's loader refuses the file: not calibrated: the lens model cannot be "
        "inverted at 51 pixels" in out
    )
    assert not (home / ".asena").exists()


def test_two_arms_install_the_tighter_and_refuse_disagreement(good, tmp_path, capsys):
    result, intr = good
    right = _session(tmp_path, "s_right", result, intr, "right")
    left = _session(tmp_path, "s_left", _moved(result, 4, 0.3, 0.5, "left"), intr, "left")
    doc, why = install.build([right, left])
    assert why == [] and doc["provenance"]["chosen"] == "s_left"
    assert doc["T_torso_cam_optical"] == _moved(result, 4, 0.3)["T_torso_cam_optical"]
    prov = doc["provenance"]
    assert prov["cross_checked"] is True
    assert [(p["name"], p["side"]) for p in prov["sessions"]] == [
        ("s_right", "right"),
        ("s_left", "left"),
    ]
    (gap,) = prov["arm_disagreement"]
    assert gap["mm"] == pytest.approx(4.0, abs=0.01) and gap["deg"] == pytest.approx(0.3, abs=1e-3)
    # the other way round, the right arm is the tighter one
    loose = _session(tmp_path, "s_loose", _moved(result, 4, 0.3, 2.0, "left"), intr, "left")
    assert install.build([right, loose])[0]["provenance"]["chosen"] == "s_right"
    # more than 10 mm or 1 deg apart, or two different cameras: refused, naming both sessions
    for name, kw, words in (
        ("far", {"dx_mm": 12}, "by 12.0 mm and 0.00 deg"),
        ("turned", {"rot_deg": 1.5}, "by 0.0 mm and 1.50 deg"),
    ):
        bad = _session(tmp_path, name, _moved(result, side="left", **kw), intr, "left")
        doc, why = install.build([right, bad])
        assert doc is None and len(why) == 1
        assert f"s_right and {name} disagree about the camera {words}" in why[0]
    other = _session(
        tmp_path,
        "other_cam",
        _moved(result, side="left"),
        {**intr, "device_id": "1844301099999999"},
        "left",
    )
    doc, why = install.build([right, other])
    assert doc is None and why == [
        f"s_right and other_cam are different cameras ({DEVICE} and 1844301099999999)"
    ]
    rc, out = _main([right, tmp_path / "far", "--out", tmp_path / "x"], capsys)
    assert rc == 1 and "disagree" in out and not (tmp_path / "x").exists()
    # and a good pair through the CLI: cross-checked, no warning
    home = tmp_path / "home"
    home.mkdir()
    rc, out = _main([right, left, "--home", home], capsys)
    assert rc == 0 and "WARNING" not in out, out
    prov = json.loads((home / install.TARGET).read_text())["provenance"]
    assert prov["cross_checked"] is True and prov["chosen"] == "s_left"


def test_two_sessions_must_be_one_per_arm(good, tmp_path, capsys):
    """ The cross-check was optional in practice: one right-arm
    session, or two right-arm sessions, installed. Now two sessions are two directories, one
    left and one right; a single session needs --one-arm; more than two are refused. Every
    refusal names what is wrong and writes nothing."""
    result, intr = good
    right = _session(tmp_path, "s_right", result, intr, "right")
    left = _session(tmp_path, "s_left", _moved(result, 4, 0.3, side="left"), intr, "left")
    right2 = _session(tmp_path, "s_right2", _moved(result, 2, side="right"), intr, "right")
    assert install.build([right, left])[1] == []

    # the same session twice, however spelled (again,./, a symlink): one capture, not two
    link = tmp_path / "link"
    link.symlink_to(right, target_is_directory=True)
    for twice in ([right, right], [right, tmp_path / "." / "s_right"], [right, link]):
        doc, why = install.build(twice)
        assert doc is None and len(why) == 1, why
        assert why[0].startswith("the same session is given twice (") and "one per arm" in why[0]

    # two sessions of one arm
    doc, why = install.build([right, right2])
    assert doc is None and why == [
        "s_right and s_right2 are both right-arm sessions: two sessions must be one per arm (a "
        "left and a right), or the camera is not cross-checked at all"
    ]

    # a result that names no arm, or not left or right: refused by name, in a pair or alone
    for side in (None, "middle"):
        r = copy.deepcopy(result)
        if side is None:
            del r["side"]  # session.json still says left: the result is what counts
        else:
            r["side"] = side
        s = _session(tmp_path, f"s_{side}", r, intr, "left")
        for sessions, one_arm in (([right, s], False), ([s], True)):
            doc, why = install.build(sessions, one_arm=one_arm)
            assert doc is None and why == [
                f"s_{side}: result.json names no arm (side {side!r}, not left or right): "
                "re-solve with the current solve.py, which copies it from session.json"
            ]

    # three sessions: one per arm is two
    doc, why = install.build([right, left, right2])
    assert doc is None and why == [
        "3 sessions given (s_right, s_left, s_right2): at most two, one per arm"
    ]

    # one session without --one-arm, and --one-arm with two: refused, naming the flag
    doc, why = install.build([right])
    assert doc is None and len(why) == 1
    assert why[0].startswith("one session given (s_right): nothing would cross-check the camera")
    assert "pass --one-arm" in why[0]
    doc, why = install.build([right, left], one_arm=True)
    assert doc is None and why == [
        "--one-arm installs one session and two were given: drop it to cross-check both"
    ]

    # through the CLI: exit 1, the reason printed, nothing written anywhere
    home = tmp_path / "home"
    home.mkdir()
    for argv in (
        [right],
        [right, right],
        [right, right2],
        [right, left, right2],
        [right, left, "--one-arm"],
    ):
        rc, out = _main([*argv, "--home", home], capsys)
        assert rc == 1 and "REFUSED, nothing written" in out, argv
        ship = tmp_path / "ship.json"
        assert _main([*argv, "--out", ship], capsys)[0] == 1 and not ship.exists()
    assert "pass --one-arm" in _main([right, "--home", home], capsys)[1]
    assert not (home / ".asena").exists()


# ---- the recipes ------------------------------------------------------------------------------


def _recipe(name: str) -> str:
    """A recipe's header and body: every line up to the next one that starts at column 0."""
    m = re.search(rf"^{re.escape(name)}(\s[^\n]*)?:[^\n]*\n", JUST, re.M)
    assert m, f"recipe {name} not found"
    lines = [m.group(0)]
    for line in JUST[m.end() :].splitlines(keepends=True):
        if line.strip() and not line[0].isspace():
            break
        lines.append(line)
    return "".join(lines)


def _remote(body: str) -> str:
    """The script a recipe hands ssh: the single-quoted argument after the host."""
    start = body.index("{{groot_host}} '") + len("{{groot_host}} '")
    script = body[start : body.index("'", start)]
    assert "{{" not in script  # nothing of just's is left in it: it runs as written
    return script


def _run_remote(script: str, home: Path, data: bytes = b"") -> subprocess.CompletedProcess:
    env = {**os.environ, "HOME": str(home)}
    return subprocess.run(["bash", "-c", script], input=data, env=env, capture_output=True)


def _temps(home: Path) -> list[Path]:
    """Temporary files left beside the installed calibration: the remote script's own
    (mktemp head_oak_calib.json.XXXXXX) or any .tmp."""
    d = home / ".asena"
    if not d.exists():
        return []
    return [
        p for p in d.iterdir() if p.name.startswith("head_oak_calib.json.") or p.suffix == ".tmp"
    ]


def _upload(payload: bytes, of: bytes | None = None) -> bytes:
    """What the recipe pipes: the sha256 of the file install.py checked, then the bytes."""
    return hashlib.sha256(payload if of is None else of).hexdigest().encode() + b"\n" + payload


def test_install_recipe_ships_by_ssh_stdin_not_rsync(tmp_path):
    body = _recipe("groot-headcalib-install")
    # no rsync: tests/test_refs.py's sync guard allows no data/ source (and is red already for
    # unrelated recipes, which would hide a new offender)
    assert "rsync" not in body
    for words in (
        "set -euo pipefail",
        "install.py",
        '--out "$tmp"',
        "umask 077",
        "test -s",
        "mv ",
        # this upload's own temporary beside the target, removed on every failure path
        't=$(mktemp "$f.XXXXXX")',
        'trap "rm -f',
        'cat "$tmp"; } |',
        "{{sshq}} {{groot_host}}",
    ):
        assert words in body, words
    revoke = _recipe("groot-headcalib-revoke")
    assert "rsync" not in revoke and "rm " not in revoke and "mv " in revoke
    if shutil.which("sha256sum") is None:
        pytest.skip("no sha256sum here (the Thor has coreutils)")

    # the remote half, run here with HOME in a temp dir: what the Thor does with the bytes
    home = tmp_path / "home"
    home.mkdir()
    target, hist = home / ".asena/head_oak_calib.json", home / ".asena/head_calib_history"
    data = b'{"schema": "asena.head_oak_calib/1"}\n'
    upload = _upload

    r = _run_remote(_remote(body), home, upload(data))
    assert r.returncode == 0, r.stderr
    assert target.read_bytes() == data and stat.S_IMODE(target.stat().st_mode) == 0o600
    (copy_,) = hist.iterdir()
    sha = hashlib.sha256(data).hexdigest()[:12]
    assert copy_.read_bytes() == data and re.fullmatch(rf"\d{{8}}-\d{{6}}_{sha}\.json", copy_.name)
    assert f"calib_id {sha}" in r.stdout.decode()
    assert not _temps(home)
    # an empty stdin (install.py refused upstream, or the pipe broke) installs nothing
    for empty in (b"", upload(b"", of=data)):
        r = _run_remote(_remote(body), home, empty)
        assert r.returncode != 0 and b"nothing installed" in r.stderr
        assert target.read_bytes() == data and len(list(hist.iterdir())) == 1
        assert not _temps(home)
    # bytes that are not the ones install.py checked (a pipe cut mid-file) install nothing either
    other = b'{"schema": "asena.head_oak_calib/1", "cut'
    r = _run_remote(_remote(body), home, upload(other, of=other + b'": 1}\n'))
    assert r.returncode != 0 and b"not the file install.py checked" in r.stderr
    assert target.read_bytes() == data and len(list(hist.iterdir())) == 1
    assert not _temps(home)
    # revoke moves the file into the history (nothing deleted); a second one has nothing to do
    r = _run_remote(_remote(revoke), home)
    assert r.returncode == 0 and not target.exists()
    (revoked,) = hist.glob("*_revoked.json")
    assert revoked.read_bytes() == data
    r = _run_remote(_remote(revoke), home)
    assert r.returncode == 0 and b"nothing to revoke" in r.stdout


def _wait_for_temp(home: Path, size: int, proc: subprocess.Popen) -> Path:
    """The remote script's temporary once `size` bytes of its upload have landed in it."""
    deadline = time.monotonic() + 10
    while True:
        for p in _temps(home):
            try:
                if p.stat().st_size == size:
                    return p
            except FileNotFoundError:
                pass
        assert proc.poll() is None, proc.communicate()
        assert time.monotonic() < deadline, "the upload never reached its temporary file"
        time.sleep(0.01)


def test_two_uploads_at_once_each_install_their_own_bytes(tmp_path):
    """Two installs at once (two operators, or a retry while the first still uploads): A has
    sent half its file when B uploads whole and installs, then A finishes. Each verifies, keeps
    and renames its OWN temporary, so the installed file is one upload intact (A's, whose mv
    came last), both history copies are whole, and no temporary is left."""
    if shutil.which("sha256sum") is None:
        pytest.skip("no sha256sum here (the Thor has coreutils)")
    script = _remote(_recipe("groot-headcalib-install"))
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home)}
    a = b'{"schema": "asena.head_oak_calib/1", "who": "A", "pad": "' + b"a" * 4000 + b'"}\n'
    b = b'{"schema": "asena.head_oak_calib/1", "who": "B"}\n'
    up_a = _upload(a)
    cut = len(up_a) - len(a) // 2
    pa = subprocess.Popen(
        ["bash", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        pa.stdin.write(up_a[:cut])
        pa.stdin.flush()
        tmp_a = _wait_for_temp(home, cut - (len(up_a) - len(a)), pa)
        rb = subprocess.run(
            ["bash", "-c", script], input=_upload(b), env=env, capture_output=True, timeout=30
        )
        assert rb.returncode == 0, rb.stderr
        assert (home / install.TARGET).read_bytes() == b
        assert tmp_a.exists()  # B never touched A's temporary
        out, err = pa.communicate(input=up_a[cut:], timeout=30)
    finally:
        if pa.poll() is None:
            pa.kill()
    assert pa.returncode == 0, err
    installed = (home / install.TARGET).read_bytes()
    assert installed in (a, b) and installed == a
    hist = {p.name: p.read_bytes() for p in (home / install.HISTORY).iterdir()}
    assert sorted(hist.values()) == sorted([a, b])
    for name, data in hist.items():
        assert name.endswith(f"_{hashlib.sha256(data).hexdigest()[:12]}.json")
    assert not _temps(home)
    assert stat.S_IMODE((home / install.TARGET).stat().st_mode) == 0o600


def test_a_hang_up_mid_upload_leaves_no_temporary(tmp_path):
    """ssh dropped mid-file: the remote shell gets a hang-up and its stdin ends. It installs
    nothing and its trap removes its temporary (dash would skip an EXIT trap on a signal, so
    the script turns HUP, INT and TERM into an exit)."""
    if shutil.which("sha256sum") is None:
        pytest.skip("no sha256sum here (the Thor has coreutils)")
    script = _remote(_recipe("groot-headcalib-install"))
    home = tmp_path / "home"
    home.mkdir()
    data = b'{"schema": "asena.head_oak_calib/1", "pad": "' + b"x" * 2000 + b'"}\n'
    up = _upload(data)
    for sig in (signal.SIGHUP, signal.SIGTERM):
        p = subprocess.Popen(
            ["bash", "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "HOME": str(home)},
        )
        try:
            p.stdin.write(up[:-500])
            p.stdin.flush()
            _wait_for_temp(home, len(data) - 500, p)
            p.send_signal(sig)
            p.communicate(timeout=30)  # stdin closes: the running cat ends, then the trap runs
        finally:
            if p.poll() is None:
                p.kill()
        assert p.returncode != 0, sig
        assert not (home / install.TARGET).exists() and not _temps(home), sig
        assert not list((home / install.HISTORY).iterdir())


def _local(body: str, sessions: str, ssh: Path) -> str:
    """The recipe's own (shebang) script as just runs it: dedented, with just's values filled
    in and a stand-in for ssh."""
    lines = body.splitlines(keepends=True)[1:]
    script = "".join(line[4:] if line.startswith("    ") else line for line in lines)
    script = script.replace("{{sessions}}", sessions).replace("{{sshq}}", str(ssh))
    script = script.replace("{{groot_host}}", "thor")
    assert "{{" not in script
    return script


def test_install_recipe_passes_one_arm_and_refuses_before_ssh(good, tmp_path):
    """The Mac half of the recipe, run with the real install.py and an ssh stand-in that runs
    the remote script with HOME in a temp dir. Arguments starting with -- reach install.py as
    flags, in any position; a refusal (or an exit 0 that wrote nothing, a --help) never runs
    ssh."""
    if shutil.which("sha256sum") is None:
        pytest.skip("no sha256sum here (the Thor has coreutils)")
    result, intr = good
    work = tmp_path / "work"
    sessions = work / "data/head_calib"
    sessions.mkdir(parents=True)
    for name in (".venv", "backends"):
        (work / name).symlink_to(REPO / name)
    _session(sessions, "s_right", result, intr, "right")
    _session(sessions, "s_left", _moved(result, 4, 0.3, 0.5, "left"), intr, "left")
    home, log = tmp_path / "home", tmp_path / "ssh.log"
    home.mkdir()
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\necho "$1" >> "$SSH_LOG"\nHOME="$FAKE_HOME" exec bash -c "$2"\n')
    ssh.chmod(0o755)
    env = {**os.environ, "SSH_LOG": str(log), "FAKE_HOME": str(home)}
    body = _recipe("groot-headcalib-install")

    def run(args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", _local(body, args, ssh)],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    for args, words in (
        ("s_right", "pass --one-arm"),
        ("s_right s_right", "the same session is given twice"),
        ("--help", "nothing shipped"),
    ):
        r = run(args)
        assert r.returncode != 0 and words in r.stdout + r.stderr, (args, r.stdout, r.stderr)
        assert not log.exists() and not (home / ".asena").exists(), args
    target = home / install.TARGET
    r = run("--one-arm s_right")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "NOT cross-checked against the left arm" in r.stdout and "installed " in r.stdout
    assert log.read_text().splitlines() == ["thor"]
    assert json.loads(target.read_text())["provenance"]["cross_checked"] is False
    r = run("s_right s_left")
    assert r.returncode == 0 and "WARNING" not in r.stdout, r.stdout + r.stderr
    prov = json.loads(target.read_text())["provenance"]
    assert prov["cross_checked"] is True and prov["chosen"] == "s_left"
    assert load_head_calib(target)[0] is not None
    assert log.read_text().splitlines() == ["thor", "thor"] and not _temps(home)
