<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Upper-body poses you can picture (rendered from the MuJoCo model, validated)

This document shows the upper-body poses that you can picture: renders from
the MuJoCo model, validated. The render is `neutral_vs_tucked.png` (front
and left side). The renders in this directory show an earlier pair of
hands. The arm poses in them are current, and the widths in the table are
with the YAM grippers.

The joint vectors are in SONIC order (`refs/robot.md`). The order is: waist
yaw/roll/pitch, shoulder pitch L/R, shoulder roll L/R, shoulder yaw L/R,
elbow L/R, wrist roll L/R, wrist pitch L/R, wrist yaw L/R. A positive
shoulder pitch swings the arm BACK, and a negative one brings the hand
forward. Elbow 0 is the forearm horizontal and forward, and a positive
elbow folds it down. The idle elbow of SONIC, about 1.05, is nearly
straight. All four poses pass the validator from neutral in 3 s.

| pose | what it looks like | left hand (x fwd, z up) | arm span |
|---|---|---|---|
| `neutral` | The arms down, the grippers beside the hips. 66 cm across. Straight wrists point the jaws sideways. | x +0.05, z 0.74 | 0.66 m |
| `tucked_mild` | The `envelope.json` candidate: the arms swept BACK, the wrists 12 cm behind the shoulder line, the forearms a little more folded. 57 cm across. | x -0.12, z 0.73 | 0.57 m |
| `narrow` | The arms hang nearly straight, swung a little forward: the grippers sit in front of the hips, close to the body. 48 cm across. | x +0.15, z 0.74 | 0.48 m |
| `belly` | The wrists forward at belly height, 23 cm ahead: a reach pose. 66 cm across. | x +0.23, z 0.80 | 0.66 m |

The torso itself is 33 cm. The drive pins `neutral` while you WALK.

`tucked_mild` looks almost like neutral. It is NOT a forward tuck. `narrow`
is the narrowest of these poses, and not a folded tuck.

```json
"neutral": [0.0, 0.0, 0.0, 0.2, 0.2, 0.2, -0.2, 0.0, 0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
"tucked_mild": [0.0, 0.0, 0.0, 0.35, 0.35, 0.12, -0.12, 0.0, 0.0, 1.55, 1.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
"narrow": [0.0, 0.0, 0.0, -0.3, -0.3, 0.05, -0.05, 0.0, 0.0, 1.4, 1.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
"belly": [0.0, 0.0, 0.0, -0.6, -0.6, 0.25, -0.25, 0.0, 0.0, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

`poses.json` carries the same vectors. A forward tuck, with the forearms
across the belly, is not in this table yet. The agent designs it from the
measured joints: elbows near 0, shoulders yawed inward, hands ≥ 3 cm off the
trunk. Its own `upper_body_check.py` skill validates and records it.

## Designed gestures (`gestures.json`, `designed_gestures.png`)

`asena.device.upper_body.solve_hands` solved these gestures from the
MEASURED pose of SONIC at rest (`upper_body.SONIC_IDLE`). In that pose, the
shoulders are vertical, rolled out 0.27 and yawed inward 0.55. The elbows
are at 1.04 to 1.06, the wrists are turned, and the waist pitch is 0.14.
This pose is the median of still-standing samples in two sessions. The
hands hang 6 cm to 9 cm in front of the hips.

The platform validates the gestures in the YAM-gripper model. The
validation is 2.5 s of approach, 1 s of hold and 2.5 s of return. The
stored motions were built with gain 1.3. Design yours with gain 1.0
(`../../robot.md`).

The targets are WRIST positions: x forward, y left, z up from the floor
under your soles.

Your YAM grippers reach 0.205 m beyond the wrists. The grip point between
the jaws is at 0.175 m (`gestures.json` "*_grip"). The grippers are 14 cm
across the jaw axis. The validator checks them against your body and
against each other.

Both tucks keep the wrists 0.36 m apart. The grippers that hang down overlap each other only below about 0.19 m, and the
validator refuses that. The wrists themselves are not
turned, because the targets are positions. So the grippers hang, with the
fingers down.

| gesture | wrist targets (L / R) | what it looks like |
|---|---|---|
| `tuck_forward` | (0.22, +0.18, 0.8118) / (0.22, −0.18, 0.8118) | The forearms forward, the wrists in front of the belly 36 cm apart, the grippers hang down |
| `hands_low_front` | (0.20, +0.18, 0.7518) / (0.20, −0.18, 0.7518) | The same, but lower: the wrists at hip height in front, 36 cm apart |
| `wave_right` | none / (0.15, −0.35, 1.2418) | The right hand raised beside the head, the forearm up |
| `point_right` | none / (0.40, −0.15, 0.9418) | The right arm out ahead at chest height |
| `reach_both` | (0.35, +0.20, 0.8918) / (0.35, −0.20, 0.8918) | Both hands forward at chest height, 40 cm apart |
| `arms_out` | (0.30, +0.30, 1.0418) / (0.30, −0.30, 1.0418) | Both arms forward and wide: a "stop" gesture |
| `present_right` | none / (0.38, −0.12, 1.0418) | The right hand out ahead at shoulder height, to the person, for a hand-off. It ends there (no return) |

`tuck_forward` is the forward tuck, as wide as the grippers allow.

`present_right` is the exception to the rules above.
`solve_hands` solved it in the YAM-gripper model. It has gain 1.0,
with the 1 s hold and no return. It ends at the hand-off pose, so the keep of
a chain can hold it there while the RELEASE card waits (`../grasp/README.md`).

The pose at rest comes from a measurement, not from an assumption: a guess
with the arms beside the hips is wrong, because the forearms point forward.
Before you propose, re-solve from YOUR measured joints
(`solve_hands(targets, q_now)`). The vectors in the file are for the
measured pose at rest, and row 0 must match the current position of the
arms.

Replays as video: `scripts/motion_library/replay_video.py`. It shows the
front and the side, with the targets marked, for the commanded motion. The
arms reach 86 % to 111 % of the commanded motion (`../../robot.md`).
