<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Saved motions: replay by name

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
| `tuck_forward` | 6.0 s | Validated only | The forearms forward, the wrists in front of the belly 36 cm apart, the grippers hang down |
| `hands_low_front` | 6.0 s | Validated only | The same, but lower: the wrists at hip height in front, 36 cm apart |
| `point_right` | 6.0 s | Validated only | The right arm out ahead at chest height |
| `reach_both` | 6.0 s | Validated only | Both hands forward at chest height, 40 cm apart |
| `arms_out` | 6.0 s | Validated only | Both arms forward and wide, a 'stop' gesture |
| `wave_right` | 7.7 s | Yes | The right hand raised beside the head, the forearm swung 2.5 times, then back down the same path |
| `yes_circle` | 7.0 s | Yes (2 cm off, 97 %) | YES: both arms raised into an arch, the grippers near each other at head height (a circle) |
| `no_shake` | 4.4 s | Validated only | NO: the upper body shakes 'no'. The waist turns left and right twice. The arms ease 0.12 rad out: the grippers clear the hips |
| `present_right` | 3.5 s | Validated only | The right hand out ahead at shoulder height, to the person, for a hand-off. It ends there (no return) |

Most of these motions return to where they began. `present_right` does
not. It ends AT the hand-off pose. In a chain, the drive keeps the arm there
while the next card waits, until the release, a stop or the end of the keep
window. A declined card does not end the keep. After a motion outside a
chain, the drive is silent, and SONIC relaxes the arms to its idle within a
second.

The files are in the `upper_body` trajectory format, plus a description and
a provenance. **Save your own motion** after a motion played well:

```python
from asena.device import upper_body as ub
ub.save_motion("<workspace>/motions/<name>.json", "<name>", "one line on what it does", traj,
               targets_m=..., played="approved and played, landed within 4 cm")
```

The platform searches `<workspace>/motions/` after this directory. So your
names must not clash with these names. The platform re-validates a motion
at every replay. If your arms are far from the saved start, the first
second carries that offset too. Then the speed check can refuse the motion,
with the reason. Move the arms first.
