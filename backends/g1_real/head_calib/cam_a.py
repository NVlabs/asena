"""The ONE construction of the head OAK's CAM_A image the head-camera calibration is solved in.

capture.py (the calibration capture) and stream/head_oak_server.py (the `oak` / `oak_stereo`
units) both build CAM_A through this module, so the unit cannot serve a different image
from the one the calibration was solved in:

  - the sensor mode is pinned to the NATIVE size (1280x800 on the OAK-D-W), so depthai never
    auto-selects a mode and crops or rescales the field of view between runs;
  - the output is requested at that same size, NV12, with enableUndistortion=False. depthai
    3.8.0 defaults it to None ("auto"), and an upgrade could flip that to undistorting: the
    calibration's 14 lens coefficients would then describe the wrong image, silently;
  - the intrinsics are read from the device EEPROM at the native size (ALL the distortion
    coefficients depthai returns: 14 for its Perspective model), and frame_geometry() reads back
    what the frame itself claims (getTransformation), so a consumer can refuse a mismatch.

stdlib only; depthai is passed in (the module imports on a machine without it, for the tests).
It runs in backends/g1_real/venv on the Thor: no asena import, no cv2.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path, PurePosixPath

# Processes that hold the OAK (depthai access is exclusive), by the script or module a python
# process runs: the gr00t server (oak_server.py), the head_oak_server.py units, gr00t's own
# camera servers, and a calibration capture session (capture.py is a common name: head_calib's only).
HOLDER_SCRIPTS = ("oak_server.py", "head_oak_server.py")
HOLDER_PREFIXES = ("oak_snap_server", "composed_camera")
CAPTURE = ("head_calib", "capture.py")
#: modules that execute the script they are given (`python -m pdb capture.py` runs capture.py);
#: every other -m module only reads its arguments (py_compile, ruff, a linter)
RUNNERS = ("pdb", "cProfile", "profile", "trace")
# The broad pgrep that lists the candidates: a command line naming any of them ("capture" also
# catches `-m capture` and `-m head_calib.capture`); /proc then says what each one runs.
CANDIDATES = "oak_server|composed_camera|oak_snap_server|capture"
# Where there is no /proc (the Mac), this regex on the command line decides, as before: the
# head_oak_server.py units match oak_server, a capture only by its head_calib/capture.py path.
HOLDERS = "oak_server|composed_camera|oak_snap_server|head_calib/capture.py"
PROC = Path("/proc")


def open_device(dai, device_id: str = ""):
    """The OAK: the one named by device_id, else the first depthai finds."""
    return dai.Device(dai.DeviceInfo(device_id)) if device_id else dai.Device()


def device_id_of(dev) -> str:
    return dev.getDeviceId() if hasattr(dev, "getDeviceId") else dev.getMxId()


def native_size(dev, dai) -> tuple[int, int]:
    """CAM_A's native sensor size from the connected-camera features (1280x800 on the OAK-D-W)."""
    S = dai.CameraBoardSocket.CAM_A
    for c in dev.getConnectedCameraFeatures():
        if c.socket == S:
            return int(c.width), int(c.height)
    raise RuntimeError("this OAK reports no CAM_A camera")


def intrinsics(dev, dai, W: int, H: int) -> dict:
    """The EEPROM calibration of CAM_A at W x H: the record intrinsics.json keeps."""
    S = dai.CameraBoardSocket.CAM_A
    cal = dev.readCalibration()
    return {
        "K": [[float(v) for v in row] for row in cal.getCameraIntrinsics(S, W, H)],
        "dist": [float(v) for v in cal.getDistortionCoefficients(S)],
        "width": int(W),
        "height": int(H),
        "model": str(cal.getDistortionModel(S)),
        "socket": "CAM_A",
        "device_id": device_id_of(dev),
        "depthai": dai.__version__,
    }


def cam_a_output(pipe, dai, W: int, H: int, fps: float):
    """(camera node, output): CAM_A at its native W x H, raw (distorted) NV12 at `fps`."""
    cam = pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A, sensorResolution=(W, H))
    out = cam.requestOutput((W, H), type=dai.ImgFrame.Type.NV12, fps=fps, enableUndistortion=False)
    return cam, out


def t_cap(dai, msg) -> float:
    """The frame's capture time on this machine's time.time() clock.

    depthai stamps frames on its host-synchronised steady clock (Clock.now()); the age of the
    frame on that clock, subtracted from the wall clock, puts the exposure on the same clock as
    the body wire's joint samples.
    """
    return time.time() - (dai.Clock.now() - msg.getTimestamp()).total_seconds()


def frame_geometry(msg) -> dict | None:
    """What the frame itself says it is (ImgTransformation): K, dist, model and size, or None.

    With undistortion off the coefficients are the lens's own (non-zero); an all-zero set on a
    distorted lens means depthai undistorted the image, and the calibration no longer applies.
    """
    try:
        tr = msg.getTransformation()
        w, h = tr.getSize()
        return {
            "K": [[float(v) for v in row] for row in tr.getIntrinsicMatrix()],
            "dist": [float(v) for v in tr.getDistortionCoefficients()],
            "model": str(tr.getDistortionModel()),
            "width": int(w),
            "height": int(h),
        }
    except Exception:
        return None


def geometry_label(fg: dict | None, lens_dist=None) -> str:
    """'raw' (the distorted sensor image) or 'pinhole' (an undistorted one) for a frame.

    A frame whose own coefficients are all zero is pinhole, unless the lens itself has zero
    coefficients (a synthetic camera), where the two are the same image. No geometry (or an
    empty coefficient list) keeps 'raw': that is what cam_a_output constructs.
    """
    dist = (fg or {}).get("dist") or []
    if not dist or any(v != 0.0 for v in dist):
        return "raw"
    if lens_dist is not None and not any(float(v) != 0.0 for v in lens_dist):
        return "raw"
    return "pinhole"


def oak_holders(exclude_pids=(), proc_root=PROC) -> list[str]:
    """`pgrep -af` lines of the processes that hold (or would hold) the OAK, minus exclude_pids.

    Decided by what each candidate runs, read from its /proc entry. Without /proc (the Mac) the regex decides.
    """
    proc = Path(proc_root)
    on_proc = proc.is_dir()
    pattern = CANDIDATES if on_proc else HOLDERS
    out = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True).stdout
    skip = {int(p) for p in exclude_pids}
    held = []
    for line in out.splitlines():
        head = line.split(maxsplit=1)[0] if line.strip() else ""
        if not head.isdigit() or int(head) in skip:
            continue
        if on_proc:
            if runs_holder(proc / head):
                held.append(line)
        elif "pgrep" not in line:
            held.append(line)
    return held


def runs_holder(pid_dir: Path) -> bool:
    """Whether the process at pid_dir (/proc/<pid>) runs an OAK holder: a python whose script
    (relative paths against its cwd) or -m module resolves to one. Only what the interpreter
    executes counts: a RUNNERS module's script (`python -m pdb capture.py`) does, a mere argument
    does not."""
    try:
        raw = (pid_dir / "cmdline").read_bytes()
    except OSError:
        return False  # gone since the pgrep
    argv = [os.fsdecode(t) for t in raw.rstrip(b"\0").split(b"\0")]
    if len(argv) == 1:
        argv = argv[0].split()  # a rewritten process title: one space-joined string
    if not argv or not PurePosixPath(argv[0]).name.startswith("python"):
        return False  # an editor or a pager on capture.py holds nothing
    try:
        cwd = os.readlink(pid_dir / "cwd")
    except OSError:
        cwd = None  # another user's process: its relative paths cannot be resolved
    module, script, rest = python_target(argv)
    paths = [script] if script else []
    if module:
        paths.append(str(PurePosixPath(*module.split("."))) + ".py")
        if module.rsplit(".", 1)[-1] in RUNNERS:
            paths += [t for t in rest if t.endswith(".py")][:1]
    return any(_is_holder(p, cwd) for p in paths)


def python_target(argv: list[str]) -> tuple[str, str, list[str]]:
    """What `python [options] ...` executes: (module, script, the arguments after it). `-m
    MODULE` gives the module, a first non-option token the script; -c, stdin and a REPL give
    neither.

    Only the interpreter's own options (those before the script) are read, so a script's own
    `-m` is not one. -c, -m, -W and -X take an argument, attached (-mcapture, -um) or the next.
    """
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--check-hash-based-pycs":
            i += 2
            continue
        if tok in ("-", "--"):
            return "", "", []
        if not tok.startswith("-"):
            return "", tok, argv[i + 1 :]
        if not tok.startswith("--"):
            for j, ch in enumerate(tok[1:], 2):
                if ch in "cmWX":
                    arg = tok[j:]
                    if not arg:
                        i += 1
                        arg = argv[i] if i < len(argv) else ""
                    if ch == "m":
                        return arg, "", argv[i + 1 :]
                    if ch == "c":
                        return "", "", []
                    break
        i += 1
    return "", "", []


def _is_holder(path: str, cwd: str | None) -> bool:
    """A script path (relative ones against cwd, lexically) that is one of the OAK holders.

    A relative capture.py whose directory is unknown (no cwd: another user's process) counts:
    refusing a start names the line; missing a capture loops the unit on a held device.
    """
    p = PurePosixPath(path)
    if cwd and not p.is_absolute():
        p = PurePosixPath(cwd) / p
    p = PurePosixPath(os.path.normpath(p))
    if p.name in HOLDER_SCRIPTS or p.name.startswith(HOLDER_PREFIXES):
        return True
    if p.name != CAPTURE[1]:
        return False
    unknown_dir = cwd is None and not p.is_absolute() and p.parent.name in ("", "..")
    return p.parent.name == CAPTURE[0] or unknown_dir


def own_pids() -> tuple[int, int]:
    """This process and its parent: a `bash -c` wrapper carries the same command line."""
    return os.getpid(), os.getppid()
