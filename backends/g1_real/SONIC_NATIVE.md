# Run SONIC natively on the Thor without Docker

This document tells you how to build and start SONIC natively on the Thor, without a container. SONIC
is the whole-body controller that balances the robot (a Unitree G1 EDU) and makes it walk. It comes
from the GR00T-WholeBodyControl project (`github.com/NVlabs/GR00T-WholeBodyControl`, the
`gear_sonic_deploy` part). The native path has fewer components than the container path. See "Why
not Docker" below.

The deploy tree on the Thor is `$CAPRA_SONIC_DEPLOY` (default `$CAPRA_HOME/g1_deploy`).

---

## From scratch on a fresh Thor

If the deploy tree already exists and builds, go to "Build".

### 1. Your own checkout

Clone a SONIC deploy tree to `$CAPRA_SONIC_DEPLOY`. It must build the binary
`g1_deploy_onnx_ref` (see "Wire formats" below for the other binary, `g1_deploy`).

**The checkout must be your own.** `deploy.sh` rebuilds on every launch and writes into `target/`.
If two people share one tree, they overwrite each other's binaries.

### 2. SONIC artifacts

The clone does not contain the policy weights, and this repo does not either. Get the ONNX pair
(`model_step_100000_encoder.onnx`, `model_step_100000_decoder.onnx`) from the source of your SONIC
policy, and put it in a directory on the Thor. Then copy it into the tree, with `CAPRA_SONIC_SRC` set
to that directory:

```bash
CAPRA_SONIC_SRC=<dir> just groot-sonic-mirror
```

These five paths are necessary. The preflight checks all five:

```
policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000_decoder.onnx
policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000_encoder.onnx
policy/token/three_mode/observation_config_heading.yaml
planner/target_vel/V2/runtime_aibm_demo_another_carry.onnx
reference/all_0904_demo_4seqs/
```

The policy's run name is the `sonic_policy` variable of `just/g1-real.just`. Change it there if your
policy has another name.

### 3. Host toolchain

The build needs this toolchain on the Thor:

```
Ubuntu 24.04 (JetPack R38)      glibc 2.39
gcc / g++ 13.3                  cmake 3.28
TensorRT 10.13.3                /usr/include/aarch64-linux-gnu/NvInfer.h
OpenCV 4.8.0                    libopencv AND libopencv-dev (runtime + dev)
onnxruntime                     /usr/local/onnxruntime
ROS 2 Jazzy                     /opt/ros/jazzy   <- see THE ONE GOTCHA
```

### 4. Apply the DDS fix, then build

```bash
just groot-fix-rosdds
just groot-build-native
```

---

## THE ONE GOTCHA: read this first

**ROS has its own CycloneDDS, and it shadows the CycloneDDS of unitree.**

`/opt/ros/jazzy/lib/aarch64-linux-gnu/libddsc.so.0` is a *different build* from
`thirdparty/unitree_sdk2/thirdparty/lib/aarch64/libddsc.so.0`. `deploy.sh` sources
`scripts/setup_env.sh`. That script sources ROS, and ROS prepends the directory of its libddsc to
`LD_LIBRARY_PATH`. **`LD_LIBRARY_PATH` has priority over the `RUNPATH` of the binary.** The unitree
SDK then builds its DataWriter against the libddsc of ROS, and frees a pointer that the other
allocator owns:

```
free(): invalid pointer
#9  dds_stream_free_sample () from /opt/ros/jazzy/lib/aarch64-linux-gnu/libddsc.so.0
#17 dds_create_writer ()     from  "
#21 Dex3Hands::initialize -> DdsWriter<HandCmd_>
```

The fix is idempotent. Run it again after anything that resets the deploy tree:

```bash
just groot-fix-rosdds
```

The fix adds a filter to `setup_env.sh`. The filter removes the entries that match
`^/opt/ros/<distro>/lib/<arch>-linux-gnu$`. `/opt/ros/jazzy/lib` itself is not a problem, because it
contains no libddsc.

**Do not check this with a bare `ldd` over ssh.** A non-interactive ssh never sources ROS. The `ldd`
output then shows the unitree libraries as the winners, while the real launch loads the ROS libraries.
Check under the sourced environment:

```bash
just groot-dds-resolve      # must show unitree's paths
```

The fix lives in this repo (`backends/g1_real/sonic/fix_ros_dds.sh`), not in the deploy tree. A
checked-in copy of `setup_env.sh` goes stale, with no warning, when upstream changes the file. So the
script anchors on the existing `$SYSTEM_LIB_DIR` filter line, and it keeps working across upstream
changes. `just groot-preflight` checks for the filter and FAILS if it is missing.

---

## Build

```bash
just groot-build-native                  # default gcc (13) is fine
just groot-build-native gcc-11 g++-11    # pin a compiler if ever needed
```

The build writes into `build-native/`. The binary is `target/release/g1_deploy_onnx_ref`. A change of
compiler wipes `build-native/`, because cmake cannot change the compiler in place.

The host provides everything: TensorRT at `/usr`, the complete OpenCV 4.8 (runtime **and** dev), gcc
and cmake. You do not need to stage files or mount directories.

---

## Launch

**A person starts SONIC** in a terminal. That person owns the terminal. So the keyboard emergency stop
of SONIC (the `O` key) stays within reach, and no program can start a second writer on `rt/lowcmd`.

`just groot-sonic-cmd` prints the launch line. It has this shape:

```bash
cd $CAPRA_SONIC_DEPLOY
bash deploy.sh real \
  --cp policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000 \
  --obs-config policy/token/three_mode/observation_config_heading.yaml \
  --input-type zmq_manager --zmq-host localhost --zmq-port 5556
```

Wait for **`Init Done`**. This takes about 40 s. The cache for the TensorRT engines is in `planner/`
and `policy/`. The first build of these engines takes minutes.

Then, on the Mac:

1. Run `just groot-preflight`. Port 5557 must now read `bound (SONIC state)`. Port 5556 belongs to
   the drive: SONIC subscribes to it.
2. Open the deck. Press ARM. LOAD reads LOADED ✓ once SONIC's state reaches the drive. Then
   press START.

**Note:** The drive is the `drive_motion` unit that `just groot-up` started.

**WARNING:** The SONIC key **`O`** enters damping, and the robot collapses. Support the robot, or
have it hang, before you press `O`.

---

## Wire formats

| Binary | `:5556` wire format | Drive flag |
|---|---|---|
| `g1_deploy_onnx_ref` | 1280-byte packed header, f32 | `--wire legacy` (the default of the units) |
| `g1_deploy` | msgpack map, f64, streamed at 50 Hz | `--wire thor` |

**WARNING:** Never send a msgpack frame to `g1_deploy_onnx_ref`. It does **not** reject the frame. It
reads the bytes as a 1280-byte header. The result is garbage motion, with no error.

The two builds also anchor the heading frame differently. `g1_deploy_onnx_ref` re-anchors its heading
frame on every `start+planner=True`. `g1_deploy` anchors the frame one time per process. The drive
handles this difference per codec (`sonic_wire.py`, `thor_wire.py`).

Anything that hardcodes the binary name `g1_deploy` fails to find `g1_deploy_onnx_ref`, and gives no
error.

## Full stack bring-up

`just groot-up` (`docs/DEPLOYMENT_G1_THOR.md` §5) starts every unit through the supervisor (port
5564) in dependency order. It ends with the URL of the deck. `just groot-preflight` gates the whole
bring-up, and it must say READY first. Both drive units start with ARM off. You press ARM on the deck
as a separate, visible action.

**SONIC is NOT a unit**, by design. SONIC is the process that writes `rt/lowcmd`. So a person starts
it, and keeps the keyboard emergency stop `O` within reach. Every drive launch passes
`--keep-external-sonic`: such a drive refuses `sonic_load`, and it never ends the SONIC process
that you started. KILL and UNLOAD only send SONIC its stop command.

If the supervisor itself does not work, start the units by hand with these fallbacks:

- `just groot-drive` for telemetry only, or `just groot-drive --allow-motion`.
- `just groot-drive-upperlock`, the documented hardware fallback.
- `uv run python scripts/g1/stack_ctl.py start <unit>` for every other unit.

These fallbacks run the same fixed command lines that the supervisor runs.

## After a power cycle of the robot

Most of the setup is persistent:

| Item | Survives a reboot |
|---|---|
| `plugdev` membership, the gstthetauvc build, the DDS filter | yes |
| **The 360 camera's streaming mode** (Theta Live Streaming, X5 Webcam) | **NO. It reverts, and the stream then publishes nothing, with no error** |
| the supervisor, and every unit that it runs | no: `just groot-up` |
| SONIC | no, and you start it yourself |

**Put the 360 camera back into its streaming mode before anything else.** For a Ricoh Theta X, check
with `just groot-theta-check`: it must say `05ca:2717`. In still mode, the camera enumerates as
`05ca:0373`, the gst pipeline stops, and the camera unit publishes nothing on :5571. This looks like a
healthy port with a dead camera.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `free(): invalid pointer` in `dds_create_writer` | The ROS libddsc shadows the unitree one. Run `just groot-fix-rosdds`. |
| `tee: logs/…: Permission denied` | Root owns `logs/`, from a container build. Run `sudo chown -R unitree:unitree logs`. |
| `Permission denied` on a write to `target/` | The same cause, from a container build. Run `sudo chown -R unitree:unitree target build`. |
| `No such file or directory` on the binary | A different binary name. The native build makes `g1_deploy_onnx_ref`. |

---

## Why not Docker

A container build is a valid fallback. But on a Thor with JetPack R38 (Ubuntu 24.04), a container
based on Ubuntu 22.04 has these problems:

- It adds the **host's** Jetson repository, which is a 24.04 repository. So `libopencv-dev`
  installs, but no runtime is installable.
- A mount of the host's `/usr` as `TensorRT_ROOT` puts the host's glibc 2.39 headers over the
  container's glibc 2.35 headers. The result is hundreds of `__*_chk` errors.
- The `libcuda.so` symlink of the nvidia-container-toolkit collides with a read-only bind of
  `/usr/lib/aarch64-linux-gnu/nvidia`.
- The container builds as **root**. After that, `unitree` cannot write to `target/`, `build/` and
  `logs/`.

None of these problems exist on the native path. The host *is* 24.04, its OpenCV is complete, and
TensorRT is at `/usr` with a glibc that matches.
