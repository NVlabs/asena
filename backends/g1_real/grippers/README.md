<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The YAM grippers

Two YAM parallel grippers sit on the wrists of the robot (a Unitree G1 EDU). Each has a Damiao DM4310
motor (stroke 0 mm to 92.5 mm) on its own CANable 2.0 dongle (candleLight / gs_usb firmware) on the
USB hub of the Thor: MIT mode, classic CAN, 1 Mbit/s. A negative shaft angle opens the gripper.

| Side | Interface | Motor id / feedback id | Service REP / PUB (127.0.0.1) | Units |
|---|---|---|---|---|
| right | `can_right` | 0x07 / 0x17 | :5575 / :5576 | `grippers`, `grippers_motion` |
| left | `can_left` | 0x07 / 0x17 | :5577 / :5578 | `grippers_left`, `grippers_left_motion` |

**WARNING:** The jaws open only to grasp. They rest at 26 mm: after `home` and after every release,
run `just groot-gripper open <side> --width-mm 26`. A width of 20 mm freezes the motor.

**WARNING:** The deck and the remote reach the jaws only through the drive (`--grippers right,left`).
HALT, STOP, the X button and the battery floor FREEZE the jaws: a hold keeps its grip, never tighter,
and a motion stops, damped. KILL and the Select button make them LIMP. `gripper_release` and RELEASE R
(the deck, right side only) open them. With the drive down or restarting, nothing on the deck or the
remote reaches the jaws: never run `just groot-up` or restart the drive while a gripper holds
something. `just groot-gripper kill <side>` (limp) and `just groot-gripper release <side>` go
straight to the service, with no token.

## 1. Install and check

```bash
just thor 'lsusb -v -d 1d50:606f | grep iSerial'      # the serials of the plugged-in CANables
export ASENA_GRIPPER_SERIAL_RIGHT=<serial> ASENA_GRIPPER_SERIAL_LEFT=<serial>   # on the Mac
just groot-sync
just groot-grippers-install    # ONE TIME, sudo on the Thor; --uninstall removes the files
just groot-grippers            # READ-ONLY status (groot-up step 4b runs it); --full: every register
```

The recipe passes the serials on the sudo command line: sudo drops exported variables, and root does
not read `~/.asena/grippers.json`. `install_grippers.sh` refuses another udev rule that names a
serial or `can_right` / `can_left`, and a dongle in use. It installs
`/etc/udev/rules.d/90-asena-grippers.rules` (names by serial, raw USB node 0600 root, link up at
boot through `/usr/local/sbin/asena-can-up.sh`, which takes only the two names and checks the USB id
and the serial) and `/etc/tmpfiles.d/asena-grippers.conf` (the lock directory `/run/asena-grippers`,
2770 root:unitree). If the kernel has no `gs_usb`, it builds one for the running kernel into
`/lib/modules/<kernel>/updates/asena/`, loaded at boot by `/etc/modules-load.d/asena-gs_usb.conf`.
Then it renames and brings up each dongle. The Thor kernel has `CONFIG_CAN_GS_USB` unset:
`gs_usb/gs_usb.c` is an unmodified copy of the driver from NVIDIA's L4T R38.2.1 kernel source
(`gs_usb/SOURCE.md`).

The service and the motion test open `can_right` / `can_left`. The probe finds each dongle by its
serial (from the Mac, or else `{"right": "<serial>", "left": "<serial>"}` in
`~/.asena/grippers.json` on the Thor). So, before the install, it also finds a dongle under another
name, if you load `gs_usb.ko` by hand (`sudo insmod`) and bring the link up. Its first section
prints `***` warnings, which leave the exit code alone, for a live `yam_gripper_server.service` or
`.timer` (it auto-calibrates any `can_gripper_l` / `_r` link: full open, full close), another udev
rule that names a dongle, a dongle under the wrong name, or a raw USB node that is not 0600 root
(the jailed agent could reach the dongle).

**WARNING:** If the probe shows a `***`, do not power the grippers or start the service until you
resolve it. Never let another gripper server drive these grippers while the service runs: two
programs on one bus fight for the motor.

## 2. The gripper service

The gripper units are not in `groot-up`: start them by hand. The verb comes first, then the side
(default `right`), then the flags. `home`, `calibrate`, `open`, `close` and `reset` need the gate
token (`~/.asena/gate_token`). `state`, `watch`, `release`, `halt`, `stop` and `kill` do not.

```bash
just groot-gripper-service motion                             # right; `motion left`; `telemetry` never enables the motor
just groot-gripper home right                                 # MOVES to the open stop (jaws clear); after every service start
just groot-gripper calibrate right --yes --w-stroke-mm 92.1   # MOVES end to end: empty jaws only
just groot-gripper open right --width-mm 26                   # the rest width
just groot-gripper close right --hold-nm 0.4 --expect-mm 40   # ends HOLDING or EMPTY; hold 0.05 to 0.5 Nm
just groot-gripper release right                              # opens fully
just groot-gripper state right                                # or `watch right`: the telemetry
just groot-gripper-service-stop                               # at the end of the session
```

- `--w-stroke-mm` is the opening at the open stop, by calipers (50 to 120). The calibration goes to
  `~/.asena/grippers/<side>.json`, for that motor serial only. Without it, HOLDING is unreliable.
- `gripper_server.py` holds the bus of its side for its life, and sends at most 0.5 Nm. A hold never
  outlives it: a 0.3 s timer ends a stalled process, and the comm-loss watchdog of the motor
  (TIMEOUT 8000, 400 ms) then damps the motor. A motion, not a hold, freezes after 3 s of silence.
- A fault (motor status, lost feedback, velocity, temperature, travel outside the stroke) disables the
  motor, checks the disable and latches. A person runs `reset`, then `home`.
- The tools hold a per-side `flock` in `/run/asena-grippers/`: while the service runs, the probe and
  the motion test report its side busy. The agent user `asena-agent` cannot take a lock, and the
  seccomp filter of the agent jail (`scripts/g1/jail/`) keeps it off the CAN buses.

## 3. Files

| File | What |
|---|---|
| `dmcan.py` | The CAN layer (standard library only): serials, Damiao frames, the send allow-list, a SocketCAN bus, the generators of the installed rule, helper and tmpfiles entry |
| `gripper_core.py` | The logic: the states (OFF, READY, HOMING, CALIBRATING, MOVING, GRASPING, HOLDING, EMPTY, RELEASING, FROZEN, FAULT), homing, the calibration sweep, the width, the grasp signal (HOLDING / EMPTY / LOST), the stop tiers |
| `gripper_server.py`, `link.py`, `gripper_ctl.py` | The service; the drive's client (it retries a stop until the service acknowledges it); the CLI of `just groot-gripper` |
| `probe.py` | The read-only status (§1) |
| `gentle_move.py` | The motion test. MOVES: `just groot-gripper-test <side>` (or `groot-gripper-right`, `-left`) opens 0.5 rad (about 9 mm) and returns, at most 0.5 Nm. Flags (the defaults): `--delta-rad -0.5 --speed 0.5 --kp 6 --kd 0.08 --max-torque 0.5`. It checks every frame and confirms the disable |
| `install_grippers.sh`, `gs_usb/` | The one-time root install; the driver source and `SOURCE.md` |
