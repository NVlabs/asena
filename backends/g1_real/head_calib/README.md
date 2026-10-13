# Head camera to torso calibration

This document tells you how to measure where the head camera sits on
`torso_link`. It also tells you how to install the result on the robot (a
Unitree G1 EDU). The head camera is an OAK-D-W (CAM_A) in the stock
RealSense slot. `torso_link` is the frame that both arms hang from.

The method is eye-to-hand. You clamp a ChArUco board **rigidly** to one
gripper. You guide the arm **by hand** through many poses. Each pose pairs
one head camera frame with the measured arm joint angles. The frame gives the
board pose by PnP. The joint angles give the wrist pose by FK.

The solve returns the camera pose in the torso. As a by-product, it also
returns where the board sits on the wrist (`T_wrist_board`). This is not the
grip point of the gripper. The solve never sees the jaws. So `grip_m` stays a
prior until it is measured on the robot.

No program in this directory commands the robot. The capture only opens the
head camera and listens to the body wire.

## Lab procedure

**WARNING:** Do not use SONIC's damping key while the robot stands on the
ground. The damping key drops the robot.

1. **Robot**: put the robot on the gantry. SONIC must be **off**, so that the
   arms are limp and you can guide them. Check on site how this robot behaves
   with SONIC off: damping or limp.
2. **Thor**: run `just groot-sync`. Then run `just groot-up none`. With SONIC
   down, the drive unit serves the joint angles on:5573. Then run
   `just groot-oak-stop`. Access to the head camera is exclusive. The recipe
   stops the `oak` / `oak_stereo` units through the supervisor, so that the
   STACK panel does not read the stop as a crash. Then it stops any
   hand-launched server. Then run `just groot-oak-list`.
3. **Board**: run `just groot-headcalib-snap 3` with the board in view. Move
   the board a little between the snaps. Then, on the Mac, run
   `just groot-headcalib-pull`. Then run
   `just groot-headcalib-board <snap_session> <square_mm>`. Measure one square
   with a ruler or calipers. The recipe writes `board.json` with the
   dictionary, the grid, the legacy flag and the marker size.
4. **Clamp** the board to the rail housing of one gripper. The clamp must be
   rigid. The pattern must face the head. Calibrate one arm per session, and
   run **one session per arm**. The install cross-checks the result of the
   left arm against the result of the right arm.
5. **Capture**: run `just groot-headcalib-capture left` (or `right`). Guide
   the arm through about 20 poses in front of the face. Hold each pose still
   for about 1 s. The capture triggers on its own. It tells you if a pose is
   too close to an earlier one. **Vary the wrist orientation a lot.** Tilt
   and turn the board by 30° to 60° in each direction. Pure translations make
   the solve degenerate. The board must fill a good part of the image, at
   0.3 m to 0.8 m.
6. **Solve** on the Mac: run `just groot-headcalib-pull`. Then run
   `just groot-headcalib-solve <session> data/head_calib/<snap_session>/board.json`.
7. **Install** on the Thor from the Mac: run
   `just groot-headcalib-install <left_session> <right_session>`. Then check
   the gripper overlay (see below). If you calibrated only one arm,
   `just groot-headcalib-install <session> --one-arm` installs it **without**
   the cross-check, and says so.

## The calibration web page

`just groot-headcalib-web` stops the head camera units and starts
`calib_web.py` on the Thor, in tmux `headcalib` with the camera venv. Open
`http://192.168.123.166:5586` on the Mac, or on a phone on the robot LAN. The
page shows the head camera live. It also shows STILL / MOVING from the body
wire of the drive, the pose count, the rotation-axis spread and a hint. The
solve needs a spread of at least 0.2. The page has these buttons:

- SNAP BOARD: the snaps of step 3, into `<stamp>_snap`.
- START LEFT / START RIGHT.
- CAPTURE.
- AUTO: on by default. It captures a still pose by itself, if the pose is new
  enough.
- UNDO LAST.
- FINISH: prints the recipes to run next on the Mac.

The page writes exactly the files that `capture.py` writes, with the same
gates. So steps 6-7 do not change. `just groot-headcalib-web-stop` closes the
page and frees the camera.

## Read the result (`<session>/result.json`, `overlays/`)

- `trustworthy` is true only if four conditions hold. The 1-sigma of the
  camera position is under 5 mm. The wrist rotated about several axes. The
  rotations agree. Every leave-one-out solve succeeded. If `trustworthy` is
  false, capture more poses and read the `***` warnings.
- `consistency.rotation_axis_spread` must be at least 0.2. A rotation of the
  board about only one axis can give a tiny RMS with a camera position
  several cm off. An example is a roll of the wrist alone. Tilt it AND turn
  it.
- `camera_position_std_mm` and `camera_rotation_std_deg` are the 1-sigma of
  the camera position and rotation per `torso_link` axis. They come from the
  Jacobian of the solve. The rotation matters as much as the position: 1° is
  8 mm at a 0.47 m reach.

- A good result has `consistency.median_rot_mismatch_deg` well under 1°. A
  mismatch above 2° means a wrong `--side`, a joint order or sign problem, or
  a board that slipped. `solve.py` computes this value before it runs any
  solve.
- `rms_px`: about 1 px or less is good. Look at `per_frame_rms_px` for
  outliers.
- `leave_one_out_translation_spread_mm` and `leave_one_out_rotation_spread_deg`
  (from 8 frames): a few mm and a few tenths of a degree are good. Above
  10 mm or 1°, capture more varied poses.
- `solved_at`, `git` (`sha`, `dirty`), `fk_source` (`urdf` or `vendored`) and
  `side` say where the result came from. The installer copies them into the
  provenance of the installed file.
- `camera`: the position in `torso_link` and the view pitch. The stock D435
  slot is about 47.6° down at (0.058, 0.018, 0.430). The gr00t preset from
  another G1 robot puts the head camera at (0.096, −0.002, 0.419), 46.8°
  down. Check a large departure a second time before you trust it.
- `overlays/`: the green circles are the detected corners. The red crosses
  are the corners predicted from FK and the result. The axes are the
  predicted wrist frame. In a good result, red sits on green.

## Install the result

`result.json` lives only on the Mac. `just groot-headcalib-install <left_session>
<right_session>` (or `<session> --one-arm`) turns it into the ONE file that the
robot reads: `~/.capra/head_oak_calib.json` on the Thor. The schema is
`capra.head_oak_calib/1` (see `capra/sensors/head_oak_calib.py`). The install
has these steps:

1. `install.py` gates each session beyond `trustworthy`. The `trustworthy`
   flag alone passes a 6-frame result that never ran leave-one-out. The gates
   are:
   - At least 8 frames.
   - An rms of at most 5 px.
   - A leave-one-out spread of at most 10 mm and 1.2°.
   - A camera rotation 1-sigma of at most 0.5° on every axis.
   - All 14 lens coefficients of a Perspective model.
   - The rotation sigma present at all. A result from an older `solve.py`
     lacks it: re-solve.

   The limits are module constants in `install.py`. In real sessions, with a
   taped board that flexed, the two arms agreed within 4.4 mm and 0.95°. The
   limits sit above those numbers. Check them against your own
   numbers.

   The installer also refuses a capture whose frames say that they are not
   the image that the intrinsics describe. The source of this check is
   `frame_geometry` in `intrinsics.json`, what each frame's own
   ImgTransformation says. The refused cases are:
   - Another size.
   - A model other than Perspective.
   - All-zero coefficients on a distorted lens. This means that depthai
     undistorted them.
   - fx, fy, cx or cy more than 0.5 % off. This means a scaled or cropped
     image.
   - Any coefficient more than 1e-4 off. This means another lens.

   The installer does not refuse a record that says nothing. Such a record is
   none, or depthai's default: identity K, no coefficients, 0x0. The device
   server applies the same rule to every live frame
   (`head_oak_calib.frame_geometry_mismatch`, behind `calib_matches`).
2. The installer prints how far the camera sits from the stock D435-slot
   prior and keeps that distance in the provenance. It refuses only a gross
   miss: more than 0.20 m or 30°. A real mount sits a few cm off the slot. A
   transform read backwards lands 0.35 m and 59° off.
3. Two sessions calibrate the same camera from both arms. The installer needs
   two different session directories from the same head camera. The
   `result.json` of one says side `left`, the other says `right`. The two
   results must agree within 10 mm and 1°. The installer installs the one
   with the tighter position 1-sigma. It records both. The provenance says
   `cross_checked: true`. The installer refuses the same session twice, two
   sessions of one arm, a result that names no arm, and more than two
   sessions. It refuses a single session unless you give `--one-arm`. With
   `--one-arm`, it installs with `cross_checked: false` and prints a warning,
   because nothing checked the result against the other arm. An encoder
   offset on that arm moves the camera unseen.
4. The installer merges the result with the `intrinsics.json` of the capture:
   K, all 14 coefficients, size, device id. It checks the file with the
   loader of the device server. That loader also refuses a lens model that it
   cannot invert over the whole frame.
5. The recipe sends the file over ssh stdin (umask 077) only after these
   checks. The Thor writes the received file to its own temporary file beside the
   target. It checks the sha256 of the received file against the one that install.py
   sent. It keeps a history copy in `~/.capra/head_calib_history/`. Then it
   swaps the file in with `mv`. Two installs at the same time each swap in
   their own bytes. A failed or cut transfer leaves no temporary file. The
   device server reads the file on its next call. Every refusal names the
   gate that failed and installs nothing.

If no installed calibration loads, the head image still works. But
`point_to_3d` and the gripper overlays refuse, and say why ("not calibrated:
…"). There is no install-anyway. `just groot-headcalib-revoke` moves the
installed file into the history. The refusals start at the next call.

**Check the calibration in every session, before the first grasp.** A
re-seated or bumped head camera keeps its device id. So nothing in the file
can tell that the camera moved. The check:

1. With the arm in view, draw the gripper at its current pose over the head
   image. Use `head_look` with the gripper overlay at "now".
2. Check that the drawn wrist and jaws sit on the real ones.
3. If they are visibly off, revoke and recalibrate.

## Files

- `capture.py` (Thor, `backends/g1_real/venv`, depthai v3): opens the head
  camera CAM_A at the native 1280×800 with the factory intrinsics (14
  coefficients). It reads the joint angles from the body wire. Stillness
  gates the auto-capture.
- `board.py`: the board spec, the ChArUco / chessboard detection, and
  `identify` for an unknown board.
- `solve.py` (Mac, OpenCV ≥ 4.7 + SciPy): ChArUco PnP, then
  `calibrateRobotWorldHandEye` (Shah and Li seeds), then a Huber reprojection
  refinement over every corner. It also does the consistency checks, the
  leave-one-out and the overlays. It uses every lens coefficient that the
  capture recorded. A synthetic solve under the 14-coefficient model of the
  head camera recovers the camera within 1 mm and 0.05°
  (`tests/test_head_calib.py`).
- `install.py` (Mac, the `.venv` of the repo): the gates, the merge and the
  install above. Its test is `tests/test_head_calib_install.py`.
- `fk.py` + `g1_arm_chain.json`: numpy FK from `torso_link` to the wrist. The
  source is the G1 URDF, or the vendored extract if the gitignored URDF is
  absent, for example on the Thor. The FK agrees with the solver's MuJoCo
  model (`g1_with_yam.xml`) to 0.00057 mm and 8.3e-5° over 500 random poses,
  for both sources.
- The grip point: `ArmFK.point(side, q7, "grip")` (and `"tip"`, `"wrist"`)
  reads `grip_m`, `tip_m` and the axes from `refs/robot/gripper_yam.json`
  through `load_gripper()`. The solver builds its model from the same file. The grip point matches the grip site of the MuJoCo model to
  0.00081 mm. `just groot-sync` syncs only `backends/g1_real/`. If `refs/` is not on
  the machine, `load_gripper()` falls back to the copy vendored in
  `g1_arm_chain.json`. That copy is the `"gripper"` block of the chain file,
  and `source` says which copy it read. The grip is a prior until it is
  measured on the robot. The solve above does not measure it. **If the grip
  in the spec changes**, re-run
  `uv run --no-sync python backends/g1_real/head_calib/fk.py --export-chain`
  and commit the regenerated chain. `tests/test_torso_frame_and_landing.py` pins
  the copy to the spec and fails until you do. The old rail-mount frame
  `gripper_mount()` no longer exists. It sat 0.092 m out, with its z axis
  back toward the wrist. `mount_xyz` stays documented in the spec.

Known limits: the solver uses the factory intrinsics as they are. If the RMS
stays high, refine them from the same frames. Joint-encoder zero offsets bias
the result in a way that no refinement can remove. So watch the leave-one-out
spread.
