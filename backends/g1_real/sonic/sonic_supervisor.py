"""SONIC process supervisor — auto-load the deploy binary, keep its e-stop reachable.

Spawns `g1_deploy_onnx_ref` under a PTY so its keyboard thread stays alive: writing
'O' to the pty triggers the exact emergency-stop path a human at a terminal would.
Unload is graceful (caller sends command{stop} over ZMQ first): SIGINT, then SIGKILL.
The process is never killed as a *stop* mechanism — cutting rt/lowcmd mid-motion is
not a clean halt (damping is: SONIC's keyboard 'O', see press_o).

CRC checking stays ON (--disable-crc-check is sim-only). A load is fast once the
TensorRT engine caches exist on the Jetson.
"""

import collections
import os
import pty
import signal
import subprocess
import threading
import time

# Repo-canonical deploy dir (same binary, same path in sim and real).
# backends/g1_real/sonic/ -> <ROOT>/backends/gear_sonic/GR00T-WholeBodyControl/
# gear_sonic_deploy — identical relative path on the workstation and the robot
# (g1_real_sync.sh mirrors the repo layout to the robot's ASENA_ROOT). Install
# with scripts/install_gear_sonic.sh on each machine (builds for the host arch).
# ASENA_SONIC_DEPLOY_DIR overrides it.
_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEPLOY_DIR = os.environ.get(
    "ASENA_SONIC_DEPLOY_DIR",
    os.path.join(_ROOT, "backends", "gear_sonic",
                 "GR00T-WholeBodyControl", "gear_sonic_deploy"))
#: the robot's DDS NIC; empty = the one on the robot's 192.168.123.x switch
#: (sdk_path.resolve_iface), so no machine's NIC name is baked in here
DDS_IFACE = os.environ.get("ASENA_SONIC_IFACE", "")
# Runtime env deploy.sh's setup_env.sh would inject: the TensorRT 10.7 tarball's lib
# (the cached.trt engines were serialized with it — the system libnvinfer aborts with
# an engine-version mismatch), CUDA's lib dir (the REAL libcudla.so.1 with the cuDLA
# symbols libnvinfer.so.10 needs — must come before the nvidia dir, whose
# libcudla.so.1 is a symlink to libnvcudla.so that lacks them), then the Jetson
# DLA/tegra library path. Nonexistent entries are ignored by the loader, so the
# Jetson defaults are harmless on the x86 workstation (override TensorRT_ROOT there).
TENSORRT_ROOT = os.environ.get("TensorRT_ROOT", "/home/unitree/TensorRT-10.7.0.23")
_GS_BASE = os.path.dirname(os.path.dirname(DEPLOY_DIR))  # backends/gear_sonic
_EXTRA_LIB_PATHS = (f"{TENSORRT_ROOT}/lib:/usr/local/cuda-12.6/lib64:"
                    "/usr/lib/aarch64-linux-gnu/nvidia:"
                    # workstation build from pip wheels (install_gear_sonic.sh);
                    # nonexistent on the Jetson -> ignored by the loader
                    f"{_GS_BASE}/.tensorrt/lib:{_GS_BASE}/.cuda/lib:"
                    f"{os.path.dirname(DEPLOY_DIR)}/.onnxruntime/lib")


def _env() -> dict:
    env = dict(os.environ)
    env["TensorRT_ROOT"] = TENSORRT_ROOT
    env["LD_LIBRARY_PATH"] = _EXTRA_LIB_PATHS + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _dds_iface() -> str:
    """ASENA_SONIC_IFACE, else the NIC on the robot's switch (raises when there is none)."""
    from sdk_path import resolve_iface  # noqa: PLC0415 — beside this file, like the drive's

    return resolve_iface(DDS_IFACE)


def _cmd(zmq_port: int) -> list[str]:
    iface = _dds_iface()
    cmd = [
        "target/release/g1_deploy_onnx_ref", iface,
        "policy/release/model_decoder.onnx", "reference/example/",
        "--obs-config", "policy/release/observation_config.yaml",
        "--encoder-file", "policy/release/model_encoder.onnx",
        "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
        "--input-type", "zmq_manager", "--output-type", "all",
        "--zmq-host", "localhost", "--zmq-port", str(zmq_port),
    ]
    # Loopback DDS = the sim2sim world by definition: the upstream MuJoCo bridge
    # publishes lowstate with CRC=0 (deploy.sh sim passes this flag too). The
    # binary otherwise rejects every packet ("CRC Error - Received: 0x0").
    # Impossible to hit on the robot (its iface is the real NIC), so CRC
    # checking stays ON there.
    if iface == "lo":
        cmd.append("--disable-crc-check")
    return cmd


class SonicSupervisor:
    INIT_DONE_MARKER = "init done"  # binary prints "Init Done" after TRT load

    def __init__(self, zmq_port: int = 5556) -> None:
        self.zmq_port = zmq_port
        self._proc: subprocess.Popen | None = None
        self._master_fd: int | None = None
        self._log: collections.deque[str] = collections.deque(maxlen=200)
        self._n_lines = 0       # total lines ever drained (scan cursor for callers)
        self._init_done = False  # latched: TRT deserialize finished, control loop up
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def init_done(self) -> bool:
        return self._init_done

    def tail(self, n: int) -> list[str]:
        return list(self._log)[-n:] if n > 0 else []

    def status(self) -> dict:
        return {"loaded": self.loaded,
                "pid": self._proc.pid if self.loaded else None,
                "exit_code": (self._proc.poll() if self._proc is not None else None),
                "init_done": self._init_done,
                "log_lines": self._n_lines,
                "log_tail": list(self._log)[-5:]}

    def load(self) -> dict:
        with self._lock:
            if self.loaded:
                return {"status": "ok", "already": True}
            self._init_done = False
            master, slave = pty.openpty()
            self._proc = subprocess.Popen(
                _cmd(self.zmq_port), cwd=DEPLOY_DIR, env=_env(),
                stdin=slave, stdout=slave, stderr=slave,
                start_new_session=True)
            os.close(slave)
            self._master_fd = master
            threading.Thread(target=self._drain, args=(master,), daemon=True).start()
            return {"status": "ok", "pid": self._proc.pid}

    def _drain(self, fd: int) -> None:
        buf = b""
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode(errors="replace")[-200:]
                self._log.append(text)
                self._n_lines += 1
                if not self._init_done and self.INIT_DONE_MARKER in text.lower():
                    self._init_done = True

    def press_o(self) -> bool:
        """Trigger SONIC's own keyboard emergency stop (stops control and exits)."""
        if self._master_fd is not None and self.loaded:
            try:
                os.write(self._master_fd, b"O")
                return True
            except OSError:
                return False
        return False

    def unload(self, timeout_s: float = 8.0) -> dict:
        """Graceful termination — caller must have sent command{stop} first."""
        with self._lock:
            if self._proc is None:
                return {"status": "ok", "already": True}
            if self._proc.poll() is None:
                self._proc.send_signal(signal.SIGINT)
                t0 = time.monotonic()
                while self._proc.poll() is None and time.monotonic() - t0 < timeout_s:
                    time.sleep(0.2)
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            code = self._proc.poll()
            self._proc = None
            if self._master_fd is not None:
                try:
                    os.close(self._master_fd)
                except OSError:
                    pass
                self._master_fd = None
            return {"status": "ok", "exit_code": code}


class NullSupervisor:
    """Sim-twin stand-in: there is no deploy binary to spawn — the
    SONIC role is played by the twin's sim loop (`just groot-twin-up`).
    Same surface as SonicSupervisor; load() explains instead of failing with
    FileNotFoundError on the robot-only path."""

    loaded = False
    init_done = True  # the emulator has no TRT load phase

    def tail(self, n: int) -> list[str]:
        return []

    def status(self) -> dict:
        return {"loaded": False, "pid": None, "exit_code": None,
                "init_done": True, "log_lines": 0,
                "log_tail": [], "sim": True}

    def load(self) -> dict:
        return {"status": "error", "message":
                "sim twin: SONIC is the twin's sim loop (already running via "
                "just groot-twin-up) — nothing to load; press SONIC start"}

    def unload(self, timeout_s: float = 0.0) -> dict:
        return {"status": "ok", "already": True}

    def press_o(self) -> bool:
        return False
