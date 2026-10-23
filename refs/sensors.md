<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sensor facts (frozen)

Frozen. The numbers come from measurements on this robot, not from datasheets.

This document tells you what each sensor can and cannot do. Every number
below comes from a measurement on the robot (a Unitree G1 EDU), unless it
says "nominal". You do not have to rediscover any of this. You must not assume better values.

## The lidar (a Livox Mid-360), mounted UPSIDE DOWN inside the head shell

- **Where it is.** 1.23 m above the floor when the robot stands. It is the
  only sensor that you can trust for distances.
- **Where it looks.** Downward. Its field of view runs from about 7° above
  the horizon down to −51°. It sees the floor, desks, chairs, partitions,
  the bodies of people and the lower half of walls. It does NOT see the
  ceiling nearby (only beyond about 11 m). It does NOT see the tops of tall
  objects close to you, signs and pictures high on walls, or anything above
  head height. If a column of returns stops at about 1.6 m, the
  object can continue upward.
- **It is not level, and not fixed.** When the robot stands, the sensor
  frame has a pitch of about 4° and a roll of about 2° against gravity. A
  walk adds the tilt of the gait. The tilt of the SLAM pose is wrong by
  about 4°, and its height drifts about a metre over twenty minutes. **Fit
  the floor around yourself in every frame and trust that fit. Never trust
  the SLAM tilt or height.** Fuse frames only while you stand still.
- **Blind sphere: everything inside 0.55 m is your own body.** Your own
  body here means the shoulders, the arms and the torso under the head. You
  get no information about anything closer than 0.55 m. A door frame at
  0.4 m is invisible. Move so that the object you must see is farther than
  0.55 m, or look with the camera.
- **Two blind wedges.** The head skeleton blocks the upper part of the view
  at bearings of about **±40° to ±55°**, front-left and front-right. At
  those bearings, the lidar sees only the low part: below about −25° on
  the right, and below about −4° on the left. The rear also has thin
  coverage, at −146° to −120° and at +132° to +136°. The lidar sees
  objects at those bearings late, or only low down.
- **Range and rate.** The lidar gives 10 windows per second. Each window
  has about 14k points (x, y, z, intensity) in your body frame (x forward,
  y left, z up). Returns reach 20 m and more. But a map must use only the
  points within about 10 m of you. The tilt error grows with range: 1.5° is
  25 cm at 10 m.
- Its own IMU runs at 200 Hz inside the sensor. SLAM uses it, and you do
  not see it. Instead you get your gravity-aligned pose from SLAM, and the
  IMU of the body (roll, pitch, yaw, gyro) inside the body state.

## The 360 camera: the Insta360 X5, with the Theta X as the fallback

- **The image.** An equirectangular JPEG, a 360° panorama, in the frame of
  the CAMERA. It is not levelled, and the tilt is NOT a constant. In one
  session the tilt was 2.8° of pitch and 1.5° of roll. In the next it was
  7.2° nose-up. The camera and the lidar can sit differently in every
  session. Measure the tilt in each session before you project anything into
  the image. It is possible that a
  saved skill of yours already does this.
- **Two ways to get the image.** If the X5 is up, the camera wire carries
  2880×1440. The `pano` tool shows YOU a reduced copy, at most 1600 px
  wide: enough to look, not to measure. The raw endpoint
  (`Robot.raw_pano()`) hands you the frame of the camera wire untouched. Read the size of
  the frame itself in both cases. Never assume it. With the robot still,
  the horizon sat 2.8° (pitch) and 1.5° (roll) off the middle row. A walk
  adds the sway of the body. About 2 frames per second reach you.
- **Where it is.** On top of your head, 1.47 m above the floor (±0.05). It
  is 0.23 m ABOVE the lidar, and 6 cm to 8 cm in front of the head centre.
  These values come from your own silhouette against the MuJoCo model.
  Behind you, below about −54° of elevation, the image is your head and
  its mount (azimuth 180° ± 40°). The shoulder pads appear at azimuth ±105°
  to ±145°, around −60°. Straight down, the stitch of the two lenses paints
  the floor under the mount. The bottom part of the image, about 25°, is
  neither you nor a measurement.
- **Its alignment to the lidar is rough and stays rough.** The yaw offset
  is 180.4° (±1° to 2°). The pitch and the roll are off by a few degrees,
  and they change with the posture. The position relative to the lidar is
  good to about 5 cm. The lens distortion is not calibrated. Use the camera
  to say WHAT an object is, and approximately WHERE it is in the image.
  **Never measure a distance or a size from the image.** The lidar measures.

## The pose: SLAM on the lidar, 10 Hz

- The x, y and heading in the map frame are good: millimetre-stable over a
  100 m walk. **The height and the tilt are not good** (see the lidar). Use
  the pose for your position on the floor plan. Use the floor for level and
  height.
- There is one frame for everything that you see and send: `refs/frames.md`.

## Your body: 20 Hz

- The body state carries 29 joint positions and velocities, the IMU
  (quaternion, roll, pitch, yaw, gyro), the odometry and the mode. The
  joint order equals the hinge order of the MuJoCo model (`refs/robot/`).
  So forward kinematics works directly on this vector.
- Your envelope numbers are in `refs/robot.md`.

## The head camera: the OAK-D-W in your head, pointed down at your hands

- **On demand.** Its unit does not run by default. If a task needs it, the
  person starts `oak` (colour) or `oak_stereo` (colour and depth) from the
  STACK panel of the deck. If no unit is up, `head_look` says which unit it
  needs.
- **The image is RAW and wide.** It is 1280×800 and not undistorted:
  straight lines bow near the edges, and the corners look about 75° off
  the axis. Every pixel that you read or send is a full-frame camera pixel:
  u to the right, v down, centres at whole numbers. Read the pixels off the
  rulers of `head_look` as they are. A pixel is never a 0..1 fraction, and
  never rescaled from the size of the picture.
- **What it measures, and only with a calibration.** The person installs a
  calibration of the camera to your torso. `Robot.raw_oak_calib()` hands it
  to your code. `head_look` says whether a calibration fits the frame. With
  a calibration, `point_to_3d` turns a pixel or a box into a point in your
  TORSO frame, with a 1-sigma per axis. The pixel or box belongs to a frame
  that you looked at. Also, the gripper drawings put your jaws into the
  picture. Without a calibration, both refuse by name, and the picture
  still works. Never derive the pose of the camera yourself: not from the
  camera slot of the MuJoCo model, and not from an old session. The platform
  refuses, and does not guess. You must do the same.
- **Depth is stereo, and it has holes.** Shiny or crinkled film, glass and
  screens leave holes or false matches exactly where a snack bag is.
  `point_to_3d` says how full its window was. It flags a window across two
  surfaces as MIXED. It falls back to the counter plane, fitted from the
  depth around the object, or from a counter height that you give. A MIXED
  window is never within the grasp budget.
- **A frame is a moment.** `head_look` pins the frame with your joints and
  IMU at its capture time. `point_to_3d(frame=N)` measures in that moment.
  If your body has moved since (pelvis, waist or odometry), it refuses.
  Frame numbers restart when the unit restarts. The tool refuses a number
  that names two pinned frames. Then look again.
- **Your own code** reads the frame untouched through `Robot.raw_oak()`. It
  reads the depth through `Robot.raw_oak_depth()`. The depth pixels are NOT
  the pixels of the colour frame: map them through
  `asena.sensors.oak_geometry`. It reads the calibration through
  `Robot.raw_oak_calib()`.

## Your ears: the listening tool

- The tool records the microphone of the camera on the robot, for the
  number of seconds that you ask (2 to 15). It is a QUIET microphone: a
  still room reads −57 dBFS, and speech needs 20 to 50 times more amplification. So
  a speech gate refuses to transcribe silence. An ASR that receives
  amplified silence invents words. Recognition runs on the robot (NVIDIA
  Parakeet), in English.
- You hear a person only while the tool records. Nothing listens between
  your calls.
- Ask short questions. A person waits while the recording runs.

## Your mouth: `say(text)`

- The tool speaks through the speaker of the robot (neural TTS on the
  robot). Speech is not motion: you can speak while ARM is off. Long
  sentences are slow. A person stands and waits while you talk. Say one
  thing at a time.

## What to conclude

The lidar is the geometry. The camera names things. Within your reach, a
calibrated head camera measures too, and says how sure it is.

You hear a person only when you call the listening tool. The pose is x, y
and heading only. There are a 0.55 m sphere and two ±45° wedges
that you cannot see into. This matters exactly when you pass through a
narrow door.
