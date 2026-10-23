<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SONIC on the Thor: native build and start

SONIC is the whole-body controller that balances the robot (a Unitree G1 EDU) and makes it walk. It
is the `gear_sonic_deploy` part of `github.com/NVlabs/GR00T-WholeBodyControl`. This document tells you
how to build SONIC natively on the Thor, without a container, and how to start it. The deploy tree is
`$ASENA_SONIC_DEPLOY` (default `$ASENA_HOME/g1_deploy`). Run the `just` recipes on the Mac.

**WARNING:** A person starts SONIC, in a terminal that this person owns. Nothing in the stack starts
SONIC or ends its process. The SONIC key **`O`** is the keyboard emergency stop. It enters damping,
and the robot collapses. Support the robot, or have it hang, before you press `O`.

## 1. Prerequisites

- Ubuntu 24.04 (JetPack R38, glibc 2.39), gcc / g++ 13.3, cmake 3.28
- TensorRT 10.13.3 (`/usr/include/aarch64-linux-gnu/NvInfer.h`), onnxruntime at `/usr/local/onnxruntime`
- OpenCV 4.8.0 (both `libopencv` and `libopencv-dev`), ROS 2 Jazzy (`/opt/ros/jazzy`, fix in §4)

## 2. Get the deploy tree and the model files

1. Put a SONIC deploy tree at `$ASENA_SONIC_DEPLOY`, on the branch `deploy_backup`: it builds
   `g1_deploy_onnx_ref` (`main` builds `g1_deploy`, §6). The preflight warns on another branch.
2. Put the ONNX pair of your policy (`model_step_100000_encoder.onnx` and
   `model_step_100000_decoder.onnx`) in a directory `<dir>` on the Thor. Neither the clone nor this
   repo has it.
3. Copy the pair into the tree: `ASENA_SONIC_SRC=<dir> just groot-sonic-mirror`. The recipe does not
   overwrite a file that is already there.

**CAUTION:** Use a checkout of your own. `deploy.sh` rebuilds at every launch and writes into
`target/`. Two people on one tree overwrite each other's binaries.

`just groot-preflight` checks five paths in the tree: the ONNX pair in
`policy/sonic_release_3pt_heading_thor-20260416_052919/exported/`,
`policy/token/three_mode/observation_config_heading.yaml`,
`planner/target_vel/V2/runtime_aibm_demo_another_carry.onnx` and `reference/all_0904_demo_4seqs/`.
The run name of the policy is the variable `sonic_policy` in `just/g1-real.just`. If your policy has
another name, change it there and in `scripts/groot_preflight.sh`, which holds the same name.

## 3. Build

```bash
just groot-fix-rosdds                    # first: §4
just groot-build-native                  # the default gcc / g++ (13)
just groot-build-native gcc-11 g++-11    # or pin a compiler
```

The build writes into `build-native/` and makes `target/release/g1_deploy_onnx_ref`. A change of
compiler deletes `build-native/`, because cmake cannot change the compiler in place.

## 4. The ROS CycloneDDS fix (THE ONE GOTCHA)

ROS has its own CycloneDDS (`/opt/ros/jazzy/lib/aarch64-linux-gnu/libddsc.so.0`), a different build
from the unitree one (`thirdparty/unitree_sdk2/thirdparty/lib/aarch64/libddsc.so.0`). `deploy.sh`
sources `scripts/setup_env.sh`, which sources ROS, and ROS puts its libddsc directory first on
`LD_LIBRARY_PATH`. That path has priority over the `RUNPATH` of the binary, so SONIC aborts with
`free(): invalid pointer` in `dds_stream_free_sample` / `dds_create_writer` (`Dex3Hands::initialize`).

1. Run `just groot-fix-rosdds` (idempotent). `backends/g1_real/sonic/fix_ros_dds.sh` adds a filter,
   marked `asena-ros-dds-filter`, after the `SYSTEM_LIB_DIR` line of `setup_env.sh`. The filter removes
   the entries that match `^/opt/ros/<distro>/lib/<arch>-linux-gnu$` (`/opt/ros/jazzy/lib` has no
   libddsc and stays). Without a `SYSTEM_LIB_DIR` line, the script fails and changes nothing.
2. Run `just groot-dds-resolve`. It must show the paths of unitree.

**CAUTION:** Do not check with a bare `ldd` over ssh. A non-interactive ssh does not source ROS, so
`ldd` shows the unitree libraries, while the real launch loads the ROS libraries.

The filter is an uncommitted change in the deploy tree. A fresh clone, a checkout or a stash removes
it, with no warning: run the fix again after each. `just groot-preflight` FAILS if the filter is missing.

## 5. Start SONIC

1. Support the robot (a gantry or a spotter). On the Thor, open a terminal that you keep open, for
   example a tmux session named `sonic` (`just groot-svc-clean` does not stop that session).
2. Run the launch line that `just groot-sonic-cmd` prints. The recipe never runs it:
   ```bash
   cd $ASENA_SONIC_DEPLOY
   bash deploy.sh real \
     --cp policy/sonic_release_3pt_heading_thor-20260416_052919/exported/model_step_100000 \
     --obs-config policy/token/three_mode/observation_config_heading.yaml \
     --input-type zmq_manager --zmq-host localhost --zmq-port 5556
   ```
3. Wait for **`Init Done`** (about 40 s). The first build of the TensorRT engines takes minutes. The
   engine cache is in `planner/` and `policy/`. Keep the SONIC pane in focus: `O` acts only there.
4. On the Mac, run `just groot-preflight`. It must report `READY`, and port 5557 (the SONIC state)
   must read `bound`. Port 5556 belongs to the drive (the `drive_motion` unit of `just groot-up`), and
   SONIC subscribes to it.
5. On the deck, press **1 · ARM**. **2 · LOAD** reads **LOADED ✓** when the state of SONIC reaches the
   drive (before that, it reads **2 · START SONIC IN ITS TERMINAL**). Then press **3 · START**.

Every drive launch passes `--keep-external-sonic`: the drive refuses `sonic_load`, never signals the
SONIC process, and on KILL or UNLOAD only sends SONIC its stop command. The X (HALT) and Select (KILL)
buttons of the remote act through the drive. `just thor` refuses a command that names `deploy.sh`,
`g1_deploy` or `rt/lowcmd`.

## 6. Wire formats

| Binary | `:5556` wire format | Drive flag |
|---|---|---|
| `g1_deploy_onnx_ref` | 1280-byte packed header, f32 | `--wire legacy` (the default of the units) |
| `g1_deploy` | msgpack map, f64, streamed at 50 Hz | `--wire thor` |

**WARNING:** Never send a msgpack frame to `g1_deploy_onnx_ref`. It does **not** reject the frame. It
reads the bytes as a 1280-byte header. The result is garbage motion, with no error.

**WARNING:** `g1_deploy` ends itself when it gets the stop command: control stops, and the robot
falls. KILL and UNLOAD (a press on **2 · LOADED ✓**) send that command. Then start SONIC again.

- `g1_deploy_onnx_ref` sets its heading frame again at each `start` with `planner=True`, `g1_deploy`
  one time per process. The drive handles this per codec (`sonic/sonic_wire.py`, `sonic/thor_wire.py`).
- A tool that hardcodes the name `g1_deploy` does not find `g1_deploy_onnx_ref`, and gives no error.

## 7. Troubleshooting

| Symptom | Cause and correction |
|---|---|
| `free(): invalid pointer` in `dds_create_writer` | The ROS libddsc shadows the unitree one (§4). Run `just groot-fix-rosdds`. |
| `tee: logs/…: Permission denied`, or `Permission denied` on a write to `target/` | Root owns these directories after a container build. In the deploy tree, run `sudo chown -R unitree:unitree logs target build`. |
| `No such file or directory` for the binary | The native build makes `g1_deploy_onnx_ref`, not `g1_deploy`. Check the branch (§2) and the build. |
| `top-level is not MAP` in the SONIC log | The drive sends legacy frames to `g1_deploy`, which ignores them. Start the drive with `--wire thor`, or build `g1_deploy_onnx_ref` (§2, §6). |
| After a reboot, no unit and no SONIC runs | Expected. Run `just groot-up` (`docs/DEPLOYMENT_G1_THOR.md` §5), then start SONIC (§5). The DDS filter, the `plugdev` membership and the gstthetauvc build stay. |
| After a reboot, the 360 camera publishes nothing on :5571, with no error | The camera lost its streaming mode. Set it again before anything else: Live Streaming on the Theta X (`just groot-theta-check` must show `05ca:2717`; still mode is `05ca:0373`), Webcam on the Insta360 X5. |
| The supervisor (:5564) does not answer | Run `just groot-svc-stack`. To run the drive without it: `just groot-drive` (telemetry only), `just groot-drive --allow-motion`, or `just groot-drive-upperlock` (it holds the upper-body pose across idle frames). |

A container build is only a fallback. On JetPack R38, an Ubuntu 22.04 container installs no OpenCV
runtime (it adds the 24.04 Jetson repository of the host). A mount of the host `/usr` as
`TensorRT_ROOT` puts the glibc 2.39 headers of the host over the 2.35 headers of the container
(`__*_chk` errors). The `libcuda.so` symlink of nvidia-container-toolkit collides with a read-only
bind of `/usr/lib/aarch64-linux-gnu/nvidia`. The root build leaves root-owned directories (§7).
