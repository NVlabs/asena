"""backends/g1_real/grasp: what segment.py, grab_look.py, locate.py and selftest.py do WITHOUT a
model — the mask-choosing rule, the prompt checks, the refusals (text on a model that is not
SAM 3, the gated checkpoint), the look files, the one-command pipeline on a painted scene with a
stand-in segmenter. Where torch, ultralytics and the SAM 2.1 weights are installed (the SAM venv,
the Thor) the last test runs the real model on the painted scene; elsewhere it skips."""

import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "backends/g1_real/grasp"
sys.path.insert(0, str(GRASP))
import grab_look  # noqa: E402
import locate  # noqa: E402
import points as pt  # noqa: E402
import segment as sg  # noqa: E402
import selftest  # noqa: E402


@pytest.fixture(scope="module")
def painted():
    image, depth, masks, n, c = selftest.paint()
    look = {
        "image_bgr": image,
        "depth_m": depth,
        "K": selftest.K,
        "dist": selftest.DIST,
        "waist": selftest.WAIST,
        "rpy": selftest.RPY,
    }
    return {"look": look, "masks": masks, "n": n, "c": c}


class PaintedSegmenter:
    """Stands in for segment.Segmenter: answers every prompt with a painted mask."""

    def __init__(self, masks):
        self.masks = masks

    def predict(self, image_bgr=None, *, point=None, points=None, labels=None, box=None, text=None):
        name = "tub" if box is not None else "bar"
        m = self.masks[name]
        vs, us = np.nonzero(m)
        return {
            "mask": m,
            "score": 0.97,
            "area": int(m.sum()),
            "covers": True,
            "rule": "painted",
            "bbox": (int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
            "candidates": [],
            "chosen": 0,
            "cleaned": {},
            "model": "painted",
            "device": "none",
            "prompt": {
                "points": None if point is None else [list(point)],
                "labels": None if point is None else [1],
                "box": None if box is None else list(box),
                "text": text,
            },
            "seconds": {"encode": 0.0, "prompt": 0.0},
        }


# ---- segment.py without a model -------------------------------------------------------------


def test_importing_the_package_needs_neither_torch_nor_ultralytics():
    code = (
        f"import sys; sys.path.insert(0, {str(GRASP)!r}); "
        "import segment, points, locate, grab_look, selftest; "
        "bad = [m for m in ('torch', 'ultralytics') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_smallest_high_scoring_mask_that_holds_the_point_is_chosen():
    c = lambda area, score, covers=True: {"area": area, "score": score, "covers": covers}  # noqa: E731
    # the looks: junk, a part of the wrapper, the wrapper
    i, why = sg._choose([c(26581, 0.14), c(3624, 0.51), c(7581, 0.97)])
    assert i == 2 and "only candidate" in why
    # two masks SAM rates alike: the tighter one (the object, not the object and its shadow)
    i, why = sg._choose([c(9000, 0.95), c(7000, 0.93), c(3000, 0.70)])
    assert i == 1 and "smallest of 2" in why
    # a small mask that scores well but misses the point is not the object
    assert sg._choose([c(500, 0.99, covers=False), c(7000, 0.90)])[0] == 1
    # nothing scores high: the best that holds the point, and it says so
    i, why = sg._choose([c(500, 0.40), c(7000, 0.60)])
    assert i == 1 and "no candidate scores" in why
    # nothing holds the point at all
    i, why = sg._choose([c(500, 0.40, False), c(7000, 0.60, False)])
    assert i == 1 and "no candidate contains" in why


def test_clean_mask_keeps_the_object_and_drops_crumbs():
    m = np.zeros((100, 120), bool)
    m[20:60, 30:70] = True  # the object, 1600 px
    m[35:40, 45:50] = False  # a small hole
    m[80:83, 100:104] = True  # a crumb
    m[5:15, 90:110] = True  # a second real piece (200 px, over 5 % of the main one)
    out, info = sg.clean_mask(m)
    assert out[37, 47] and info["filled_px"] == 25
    assert not out[81, 101] and info["dropped_px"] == 12
    assert out[10, 100] and info["pieces"] == 2
    # the piece under the prompt point is the object, whatever its size
    out, info = sg.clean_mask(m, point=(101, 81))
    assert out[81, 101] and out[40, 40]  # the big piece is over 5 % of the crumb: it stays too
    assert sg.clean_mask(np.zeros((10, 10), bool))[1]["pieces"] == 0


def test_prompts_are_checked_before_any_model_is_touched(tmp_path):
    image = np.zeros((80, 100, 3), np.uint8)
    sam = sg.Segmenter(tmp_path / "sam2.1_b.pt")  # no such file: never read by these
    with pytest.raises(ValueError, match="give a prompt"):
        sam.predict(image)
    with pytest.raises(ValueError, match="outside"):
        sam.predict(image, point=(150, 20))
    with pytest.raises(ValueError, match="not both"):
        sam.predict(image, point=(5, 5), points=[(6, 6)])
    with pytest.raises(ValueError, match="labels"):
        sam.predict(image, points=[(5, 5), (6, 6)], labels=[1])
    with pytest.raises(ValueError, match="ON the object"):
        sam.predict(image, points=[(5, 5)], labels=[0])
    with pytest.raises(ValueError, match="box"):
        sam.predict(image, box=(10, 10, 10.5, 40))
    with pytest.raises(ValueError, match="no image"):
        sg.Segmenter(tmp_path / "sam2.1_b.pt").predict(point=(5, 5))
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        sam.set_image(np.zeros((80, 100), np.uint8))
    pts, lab = sg._points(None, [(5, 5), (7, 9)], [1, 0], 100, 80)
    assert pts.shape == (2, 2) and lab.tolist() == [1, 0]
    assert sg._box((90, 70, 10, 5), 100, 80).tolist() == [10, 5, 90, 70]  # corners in any order


def test_text_is_refused_unless_the_model_is_sam3_and_sam3_explains_its_gate(tmp_path):
    image = np.zeros((80, 100, 3), np.uint8)
    with pytest.raises(ValueError, match="text prompt needs SAM 3") as exc:
        sg.Segmenter(tmp_path / "sam2.1_b.pt").predict(image, text="snack bar")
    assert "huggingface.co/facebook/sam3" in str(exc.value)
    sam3 = sg.Segmenter(tmp_path / "sam3.pt")
    assert sam3.kind == "sam3" and sam3.imgsz == 1008
    for prompt in ({"text": "snack bar"}, {"point": (50, 40)}):
        with pytest.raises(FileNotFoundError, match="gated") as exc:
            sam3.predict(image, **prompt)
        assert "sam3.pt" in str(exc.value) and "huggingface.co/facebook/sam3" in str(exc.value)


def test_weights_are_looked_up_in_the_weights_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "WEIGHTS_DIR", tmp_path / "weights")
    assert sg.resolve_model("sam2.1_b.pt") == tmp_path / "weights/sam2.1_b.pt"
    (tmp_path / "here.pt").write_bytes(b"x")
    assert sg.resolve_model(tmp_path / "here.pt") == tmp_path / "here.pt"
    assert sg.resolve_model(tmp_path / "gone" / "sam2.1_l.pt") == tmp_path / "weights/sam2.1_l.pt"
    assert sg._kind(Path("sam2.1_l.pt")) == "sam2" and sg._kind(Path("sam_b.pt")) == "sam"


def test_overlay_draws_on_a_copy(painted):
    look, masks = painted["look"], painted["masks"]
    r = PaintedSegmenter(masks).predict(point=(680, 510))
    out = sg.overlay(look["image_bgr"], r)
    assert out.shape == look["image_bgr"].shape and out is not look["image_bgr"]
    assert (out[masks["bar"]] != look["image_bgr"][masks["bar"]]).any()
    crop = sg.overlay(look["image_bgr"], r, crop_px=20, label=False)
    assert crop.shape[0] < 400 and crop.shape[1] < 400


# ---- the look files, the one command ---------------------------------------------------------


class FakeRobot:
    """capra.device.client.Robot's four reads, from arrays."""

    def __init__(self, look, calib):
        self.look, self.calib = look, calib
        self.asked = []

    def raw_oak_depth(self, seq=None, run=None):
        self.asked.append(("depth", seq, run))
        return {
            "depth_mm": np.round(self.look["depth_m"] * 1000).astype(np.uint16),
            "seq": 41,
            "run": "abc",
            "t_cap": 100.0,
            "age_s": 0.3,
            "K": self.look["K"],
            "dist": self.look["dist"],
            "geometry": "raw",
            "baseline_m": 0.075,
            "fx_mono": 568.0,
            "aligned_to": "CAM_A",
            "pinned": True,
            "note": "n",
        }

    def raw_oak(self, seq=None, run=None):
        self.asked.append(("rgb", seq, run))
        ok, jpg = cv2.imencode(".jpg", self.look["image_bgr"])
        return {
            "jpeg": jpg.tobytes(),
            "seq": seq,
            "run": run,
            "t_cap": 100.0,
            "age_s": 0.3,
            "calibration": "ok",
        }

    def raw_body(self):
        q = [0.0] * 29
        q[12:15] = self.look["waist"]
        return {"q": q, "rpy": list(self.look["rpy"]), "t": 100.2}

    def raw_oak_calib(self):
        return self.calib


def test_grab_look_writes_what_load_look_reads(painted, tmp_path):
    look = painted["look"]
    calib = {"schema": "capra.head_oak_calib/1", "T_torso_cam_optical": selftest.T_CAM.tolist()}
    robot = FakeRobot(look, calib)
    info = grab_look.grab(robot, tmp_path / "looks" / "a1")
    # the colour frame asked for is the depth frame's own (run, seq)
    assert robot.asked == [("depth", None, None), ("rgb", 41, "abc")]
    assert info["seq"] == 41 and info["run"] == "abc"
    assert [w for w in info["warnings"] if "ruler" not in w] == []  # (no PIL: no ruler picture)
    assert info["body_gap_s"] == pytest.approx(0.2) and info["calibration"] == "ok"
    back = pt.load_look(tmp_path / "looks" / "a1")
    # how far the body sample is from the frame travels with the look, from its own time stamps
    assert back["body_gap_s"] == pytest.approx(0.2)
    assert back["frame"]["body_gap_s"] == pytest.approx(0.2)
    assert back["frame"]["stale_body_ok"] is False
    assert back["depth_m"] == pytest.approx(look["depth_m"], abs=1e-9)
    assert back["K"] == pytest.approx(look["K"]) and back["dist"] == pytest.approx(look["dist"])
    assert back["waist"] == pytest.approx(look["waist"]) and back["rpy"] == pytest.approx(
        look["rpy"]
    )
    assert back["image_bgr"].shape == look["image_bgr"].shape and back["obs"] is None
    assert pt.load_calib(info["files"]["calib"]) == pytest.approx(selftest.T_CAM)
    # replay_look hands the same look back as the three wire messages the device's tap takes
    import replay_look

    class Tap:
        def __init__(self):
            self.got = []

        def offer(self, parts, now=None):
            self.got.append((parts[0], json.loads(parts[1]), parts[2]))

    offer, seq, run = replay_look.frames(tmp_path / "looks" / "a1", calib)
    tap = Tap()
    offer(tap)
    assert (seq, run) == (41, "abc") and [t for t, _, _ in tap.got] == [
        b"oak_depth",
        b"oak_rgb",
        b"state",
    ]
    dep, rgb, state = (m for _, m, _ in tap.got)
    assert dep["seq"] == rgb["seq"] == 41 and rgb["depth"] is True and dep["fmt"] == "u16"
    assert tap.got[1][2] == Path(info["files"]["rgb"]).read_bytes()  # the JPEG, byte for byte
    assert np.frombuffer(tap.got[0][2], "<u2").reshape(800, 1280).max() > 300
    assert (
        state["q"][12:15] == pytest.approx(look["waist"]) and abs(state["t"] - rgb["t_cap"]) < 0.1
    )
    # a look is never written over: the second grab reads nothing and leaves the first as it is
    first = Path(info["files"]["rgb"]).read_bytes()
    asked = len(robot.asked)
    with pytest.raises(grab_look.LookError, match="a look named a1 exists .*name a new one"):
        grab_look.grab(robot, tmp_path / "looks" / "a1")
    assert len(robot.asked) == asked and Path(info["files"]["rgb"]).read_bytes() == first
    assert set(grab_look.existing(tmp_path / "looks" / "a1")) >= {"a1_rgb.jpg", "a1_body.json"}
    assert grab_look.existing(tmp_path / "looks" / "a9") == []
    # a frame named by its seq gets the body of NOW: three seconds on it is refused, and nothing
    # is written...
    robot.raw_body = lambda: {"q": [0.0] * 29, "rpy": [0, 0, 0], "t": 103.0}
    with pytest.raises(
        grab_look.LookError, match=r"the body sample is \+3\.0 s from the frame"
    ) as e:
        grab_look.grab(robot, tmp_path / "a2", seq=41, run="abc")
    assert "Grab the newest frame instead (no --seq)" in str(e.value)
    assert "--stale-body-ok" in str(e.value) and not list(tmp_path.glob("a2*"))
    assert robot.asked[-2:] == [("depth", 41, "abc"), ("rgb", 41, "abc")]
    # ...unless a person says the robot has not moved since: said, and kept with the look
    info = grab_look.grab(robot, tmp_path / "a2", seq=41, run="abc", stale_body_ok=True)
    assert "accepted on --stale-body-ok" in info["warnings"][0]
    stale = pt.load_look(tmp_path / "a2")
    assert stale["body_gap_s"] == pytest.approx(3.0) and stale["frame"]["stale_body_ok"] is True


CALIB = {"schema": "capra.head_oak_calib/1", "T_torso_cam_optical": selftest.T_CAM.tolist()}


def test_grab_look_keeps_the_body_sample_nearest_the_frame(painted, tmp_path):
    robot = FakeRobot(painted["look"], CALIB)
    body = robot.raw_body()

    def serve(*times):
        it = iter(times)

        def raw_body():
            t = next(it)
            if isinstance(t, Exception):
                raise t
            return dict(body, t=t)

        robot.raw_body = raw_body

    # the newest frame was captured at 100.0. /raw/body is read before the frame is asked for
    # (the sample of 100.3) and after its 2 MB have crossed the network (the sample of 101.4)
    serve(100.3, 101.4)
    info = grab_look.grab(robot, tmp_path / "b1")
    assert info["body_gap_s"] == pytest.approx(0.3)
    assert json.loads((tmp_path / "b1_body.json").read_text())["t"] == 100.3
    # the later one, when it is the nearer
    serve(98.0, 100.4)
    assert grab_look.grab(robot, tmp_path / "b2")["body_gap_s"] == pytest.approx(0.4)
    # neither within a second of the newest frame: refused, with what to do about a slow link
    serve(98.5, 101.6)
    with pytest.raises(grab_look.LookError, match=r"is -1\.5 s from the frame.*Try again"):
        grab_look.grab(robot, tmp_path / "b3")
    # the body wire silent at the first read only: the read after the frame stands
    serve(urllib.error.URLError("refused"), 100.2)
    assert grab_look.grab(robot, tmp_path / "b4")["body_gap_s"] == pytest.approx(0.2)
    # ...and silent after it: no look, in the wire's words
    serve(100.1, urllib.error.URLError("refused"))
    with pytest.raises(grab_look.LookError, match="the body sample: the device server does not"):
        grab_look.grab(robot, tmp_path / "b5")
    assert not list(tmp_path.glob("b3*")) and not list(tmp_path.glob("b5*"))


def test_grab_look_refuses_what_is_not_one_look(painted, tmp_path):
    robot = FakeRobot(painted["look"], CALIB)
    frame, depth, body = robot.raw_oak(41, "abc"), robot.raw_oak_depth(), robot.raw_body()
    # the device says the installed calibration was solved in another image
    why = "not calibrated for this frame: it comes from camera B, the calibration from camera A"
    robot.raw_oak = lambda seq=None, run=None: dict(frame, calibration=why)
    with pytest.raises(grab_look.LookError, match=f"the calibration: {why}"):
        grab_look.grab(robot, tmp_path / "c1")
    robot.raw_oak = lambda seq=None, run=None: dict(frame, calibration=None)  # ...or says nothing
    with pytest.raises(grab_look.LookError, match="the calibration: the device did not say"):
        grab_look.grab(robot, tmp_path / "c1")
    robot.raw_oak = lambda seq=None, run=None: frame
    # a depth image whose lens is unknown: no pixel maps into it
    robot.raw_oak_depth = lambda seq=None, run=None: dict(depth, geometry="unknown")
    with pytest.raises(grab_look.LookError, match="the depth frame: its lens is unknown"):
        grab_look.grab(robot, tmp_path / "c1")
    robot.raw_oak_depth = lambda seq=None, run=None: depth
    # a body sample that carries no time: nothing says it is the frame's
    robot.raw_body = lambda: {k: v for k, v in body.items() if k != "t"}
    with pytest.raises(grab_look.LookError, match="time is missing"):
        grab_look.grab(robot, tmp_path / "c1")
    assert not list(tmp_path.glob("c1*"))  # none of the four wrote a file
    info = grab_look.grab(robot, tmp_path / "c2", stale_body_ok=True)
    assert info["body_gap_s"] is None and "accepted on --stale-body-ok" in info["warnings"][0]
    assert pt.load_look(tmp_path / "c2")["body_gap_s"] is None
    # the rule itself: a second either way, and an unknown gap is a fault
    fault = grab_look.body_gap_fault
    assert fault(0.99) is None and fault(-0.99) is None and fault(0.0) is None
    assert "-1.2 s from the frame (limit 1 s)" in fault(-1.2) and "+300.0 s" in fault(300)
    assert "time is missing" in fault(None) and "time is missing" in fault(float("nan"))
    assert grab_look.body_gap({"t": 5.5}, 5.0) == 0.5 and grab_look.body_gap({}, 5.0) is None
    assert grab_look.body_gap({"t": 5.5}, float("nan")) is None


def test_grab_look_writes_the_frame_with_head_looks_rulers(painted, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    info = grab_look.grab(FakeRobot(painted["look"], CALIB), tmp_path / "r1")
    assert info["warnings"] == [] and info["files"]["rulers"] == str(tmp_path / "r1_rulers.png")
    with Image.open(info["files"]["rulers"]) as pic:  # the whole frame, as head_look shows it
        assert pic.size == (768, 480)
    # a frame the renderer cannot draw costs the picture, never the look
    assert "Error" in grab_look.write_rulers(b"not a jpeg", tmp_path / "x.png")
    assert not (tmp_path / "x.png").exists()


def test_locate_refuses_a_look_whose_body_sample_is_not_its_frames(painted, tmp_path, capsys):
    robot = FakeRobot(painted["look"], CALIB)
    robot.raw_body = lambda: {"q": [0.0] * 29, "rpy": [0, 0, 0], "t": 400.0}
    grab_look.grab(robot, tmp_path / "old", seq=41, run="abc", stale_body_ok=True)
    assert locate.main(["--look", str(tmp_path / "old"), "--point", "680", "510"]) == 1
    err = capsys.readouterr().err
    assert "REFUSED: the look old: the body sample is +300.0 s from the frame" in err
    assert "--stale-body-ok" in err and not (tmp_path / "old_grasp").exists()


def test_locate_runs_the_whole_chain_and_its_report_is_json(painted):
    look, masks = painted["look"], painted["masks"]
    sam = PaintedSegmenter(masks)
    bar = locate.locate(look, selftest.T_CAM, sam, point=(680, 510), height_m=0.02)
    assert bar["object"]["method"] == "plane" and bar["cloud"]["synthetic"]
    assert bar["plane"]["source"].startswith("gravity") and len(bar["scene"]["pc"]) > 1000
    assert set(bar["seconds"]) == {"encode", "prompt", "plane", "points"}
    # a second object of the same look can reuse the desk plane
    tub = locate.locate(look, selftest.T_CAM, sam, box=(400, 300, 560, 510), plane=bar["plane"])
    assert tub["object"]["method"] == "depth" and not tub["cloud"]["synthetic"]
    doc = locate.report(bar)
    text = json.dumps(doc)
    assert "footprint" in doc["object"] and len(text) > 500
    short = locate.brief(doc)
    assert "footprint" not in short["object"] and short["sam"]["score"] == 0.97
    img = locate.draw(
        look, selftest.T_CAM, bar["sam"], bar["object"], "bar", marks=[bar["object"]["centroid"]]
    )
    assert img.ndim == 3 and img.shape[0] > 100


def test_selftest_geometry_passes_here():
    assert selftest.main(["--no-sam"]) == 0


def test_sam_on_the_painted_scene_where_the_model_is_installed(painted):
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    if not sg.resolve_model(sg.DEFAULT_MODEL).is_file():
        pytest.skip(f"{sg.resolve_model(sg.DEFAULT_MODEL)} is not on this machine")
    look, masks = painted["look"], painted["masks"]
    sam = sg.Segmenter(sg.DEFAULT_MODEL, "cpu")
    vs, us = np.nonzero(masks["bar"])
    r = sam.predict(look["image_bgr"], point=(float(np.median(us)), float(np.median(vs))))
    iou = (r["mask"] & masks["bar"]).sum() / (r["mask"] | masks["bar"]).sum()
    assert iou > 0.9 and r["score"] > 0.8 and r["covers"] and len(r["candidates"]) == 3
    box = (us.min() - 8, vs.min() - 8, us.max() + 8, vs.max() + 8)
    mask, score = sg.segment(look["image_bgr"], box=box, device="cpu")
    assert mask.dtype == bool and mask.shape == masks["bar"].shape and score > 0.8
    assert (mask & masks["bar"]).sum() / (mask | masks["bar"]).sum() > 0.9
    # a point off the object pushes the mask off it
    two = sam.predict(
        points=[(float(np.median(us)), float(np.median(vs))), (450.0, 380.0)], labels=[1, 0]
    )
    assert not two["mask"][380, 450] and two["covers"]
