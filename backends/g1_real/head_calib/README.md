<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Head camera calibration

This procedure measures the pose of the head camera (an OAK-D-W, CAM_A, in the stock RealSense slot)
in `torso_link`, the frame that both arms hang from. It installs the result on the Thor as
`~/.asena/head_oak_calib.json` (schema `asena.head_oak_calib/1`, loader
`asena/sensors/head_oak_calib.py`). Without that file, `point_to_3d` and the gripper overlays refuse
("not calibrated: …"), and the head image still works.

The method is eye-to-hand, with a ChArUco board clamped to one gripper. Each pose pairs a head frame
(the board pose, by PnP) with the joint angles (the wrist pose, by FK). The solve also gives
`T_wrist_board`, but it never sees the jaws, so the grip point `grip_m` stays a prior. No program here
commands the robot. The capture reads the body wire of the drive (:5573).

**CAUTION:** A re-seated or bumped head camera keeps its device id, so nothing in the file shows that
it moved. Before the first grasp of every session, run `head_look` with `gripper="now"`, with the arm
in view. If the drawn wrist and jaws are visibly off the real ones, run `just groot-headcalib-revoke`
(it moves the file into `~/.asena/head_calib_history/`) and calibrate again.

## 1. Procedure

**WARNING:** The SONIC damping key `O` drops the robot. Do not press it while the robot stands on the
ground.

1. Put the robot on the gantry with SONIC off, so that the arms are limp and you can guide them.
   Check on site whether this robot goes limp or damps with SONIC off.
2. Run `just groot-sync` and `just groot-up none` (with SONIC down, the drive serves the joint angles).
   The head camera is exclusive: run `just groot-oak-stop`, then `just groot-oak-list`.
3. With the board in view, run `just groot-headcalib-snap 3`, and move the board a little between
   snaps. Run `just groot-headcalib-pull`, then `just groot-headcalib-board <snap_session> <square_mm>`
   (`<square_mm>`: one square, measured with a ruler or calipers). It writes `board.json`.
4. Clamp the board rigidly to the rail housing of one gripper, pattern toward the head. Do one session
   per arm: the install compares the two arms.
5. Run `just groot-headcalib-capture left` (or `right`; `--manual` captures on Enter). Guide the arm
   through about 20 poses in front of the face, 0.3 m to 0.8 m away, the board on a good part of the
   image. Hold each pose still for about 1 s: the capture triggers itself. A new pose must turn the
   wrist 12° or move it 5 cm from every captured pose. Tilt and turn the board 30° to 60° in each
   direction: pure translations make the solve degenerate.
6. Run `just groot-headcalib-pull` (Thor `~/head_calib/` to Mac `data/head_calib/`), then
   `just groot-headcalib-solve <session> data/head_calib/<snap_session>/board.json`.
7. Run `just groot-headcalib-install <left_session> <right_session>`, then the check above. With one
   arm only, `just groot-headcalib-install <session> --one-arm` installs without the cross-check.

For steps 3 and 5, a web page is an alternative: `just groot-headcalib-web` stops the camera units and
serves `http://<thor-ip>:5586` (tmux `headcalib`): the live image, STILL / MOVING, the pose count, the
rotation-axis spread, and SNAP BOARD, START LEFT / RIGHT, CAPTURE, AUTO (on by default), UNDO LAST and
FINISH (it prints the next recipes). It writes the same files, with the same gates.
`just groot-headcalib-web-stop` stops the page and frees the camera.

## 2. Read the result, and the install gates

The solve writes `<session>/result.json` and `overlays/`. `install.py` names every gate that a session
fails, and installs nothing. There is no install-anyway. The limits are constants in `install.py`.

| Item | Good value | The install refuses |
|---|---|---|
| `trustworthy` | true: position 1-sigma under 5 mm, rotation-axis spread ≥ 0.2, rotations agree, every leave-one-out solve succeeded. If false, capture more poses and read the `***` warnings | false |
| `frames_used`, `rms_px` | about 20 frames; about 1 px or less (`per_frame_rms_px` shows outliers). The solver uses the factory intrinsics: if the RMS stays high, refine them from the same frames | under 8; over 5 px |
| `leave_one_out_translation_spread_mm`, `_rotation_spread_deg` | a few mm, a few tenths of a degree. Above 10 mm or 1°, capture more varied poses. Joint-encoder zero offsets bias the result, and no refinement removes them: watch this spread | over 10 mm or 1.2° |
| `camera_position_std_mm`, `camera_rotation_std_deg` | 1-sigma per `torso_link` axis. The rotation matters: 1° is 8 mm at a 0.47 m reach | rotation over 0.5° on an axis, or absent (re-solve) |
| `consistency` | `rotation_axis_spread` ≥ 0.2: a rotation about one axis (a wrist roll alone) gives a tiny RMS with the camera cm off, so tilt AND turn. `median_rot_mismatch_deg` well under 1°; above 2° means a wrong `--side`, a joint order or sign error, or a board that slipped | (in `trustworthy`) |
| `camera` (position, view pitch) | a few cm from the stock D435 slot, about (0.058, 0.018, 0.430) m and 47.6° down (the gr00t preset of another G1: about (0.096, −0.002, 0.419) m). Check a large departure again. The installer records the distance in the provenance | over 0.20 m or 30° from the D435 slot (a transform read backwards is 0.35 m, 59° off) |
| `overlays/` | red crosses (the corners that FK and the result predict) on the green circles (the detected corners). The axes are the predicted wrist frame | |
| `intrinsics.json` | a Perspective lens with all 14 coefficients, and frames (`frame_geometry`) that are the image it describes | another model or count. Frames of another size or model, zero coefficients on a distorted lens (depthai undistorted it), fx, fy, cx or cy over 0.5 % off (scaled or cropped), a coefficient over 1e-4 off (another lens). No record, or depthai's default (identity K, no coefficients, 0x0), passes |
| Sessions | two different sessions of one camera, sides `left` and `right`, within 10 mm and 1°. The installer installs the one with the tighter position 1-sigma, with `cross_checked: true`. `--one-arm` installs one session with `cross_checked: false` and a warning: an encoder offset on that arm moves the camera unseen | the same session twice, one arm twice, no side, more than two, one session without `--one-arm` |

The installed file merges the result (with `solved_at`, `git`, `fk_source`, `side`) and
`intrinsics.json` (K, 14 coefficients, size, device id). The loader of the device server checks it,
and also refuses a lens model that it cannot invert over the whole frame. The recipe sends the file
over ssh (umask 077). The Thor checks its sha256, keeps a copy in the history and moves it into place;
a cut transfer leaves nothing. The device server reads it at its next call, and applies the
frame-geometry rule to every live frame.

## 3. Files

| File | Runs on | What |
|---|---|---|
| `capture.py`, `calib_web.py` | Thor, `backends/g1_real/venv` (depthai v3) | The capture: CAM_A at the native 1280×800 with the factory intrinsics (14 coefficients), the joint angles, the stillness gate |
| `cam_a.py` | Thor | The one CAM_A construction, shared with the `oak` / `oak_stereo` units: native size, undistortion off |
| `board.py`, `solve.py`, `install.py` | Mac, the repo `.venv` (OpenCV ≥ 4.7, SciPy) | The board spec, detection and `identify`. The solve: ChArUco PnP, `calibrateRobotWorldHandEye` (Shah and Li seeds), a Huber reprojection refinement over every corner with every recorded lens coefficient, the checks, leave-one-out, overlays. The gates, the merge, the install |
| `fk.py`, `g1_arm_chain.json` | both | numpy FK from `torso_link` to the wrist: the G1 URDF, or the vendored chain where the gitignored URDF is absent (the Thor) |

`ArmFK.point(side, q7, "grip")` (or `"tip"`, `"wrist"`) reads `grip_m`, `tip_m` and the axes from
`refs/robot/gripper_yam.json` through `load_gripper()`, like the solver model. Without `refs/`
(`just groot-sync` syncs only `backends/g1_real/`), it reads the `"gripper"` block of
`g1_arm_chain.json`, and `source` says so. If the grip in the spec changes, run this command and
commit the new chain: `uv run --no-sync python backends/g1_real/head_calib/fk.py --export-chain`.
