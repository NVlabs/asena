# The YAM grippers on the robot

This document describes the two YAM-style parallel grippers on the wrists of
the robot (a Unitree G1 EDU), and their tools. Each gripper has a Damiao
DM4310 motor and a stroke of 0 mm to 92.5 mm. Each gripper has its own
CANable 2.0 dongle (candleLight / gs_usb firmware, flashed at the factory) on
the USB hub of the Thor:

| side  | interface | motor id / feedback id |
|-------|-----------|------------------------|
| right | can_right | 0x07 / 0x17            |
| left  | can_left  | 0x07 / 0x17            |

The installer names each dongle by its USB serial. The serials belong to
your robot, so set them on the Mac before the install:

```bash
just thor 'lsusb -v -d 1d50:606f | grep iSerial'   # the serials of the plugged-in CANables
export CAPRA_GRIPPER_SERIAL_RIGHT=<serial> CAPRA_GRIPPER_SERIAL_LEFT=<serial>
```

`just groot-grippers-install` passes the two variables on the sudo command
line, because sudo drops an exported variable and root does not read your
`~/.capra/grippers.json`. The read-only probe (`just groot-grippers`) reads
the same variables from the Mac, or else `{"right": "<serial>", "left":
"<serial>"}` in `~/.capra/grippers.json` on the Thor. The service and the
motion test need no serial. They open the installed names `can_right` and
`can_left`, and the udev rule gives each name only to the dongle with its serial.

Both motors run in MIT mode on classic CAN at 1 Mbit/s. The comm-loss
watchdog is on (TIMEOUT 8000). A negative shaft angle opens the gripper.

## Recipes (from the Mac)

```bash
just groot-sync                  # this directory reaches the Thor with backends/g1_real
just groot-grippers-install      # ONE-TIME, sudo: driver + names + bring-up at boot
just groot-grippers              # READ-ONLY status (also runs as groot-up step 4b)
just groot-grippers --full       # every motor register
just groot-gripper-right         # MOVES: open 0.5 rad and back, <= 0.5 Nm (= groot-gripper-test right)
just groot-gripper-left --delta-rad -1.0 --speed 0.5
just groot-gripper-left --kp 4 --kd 0.05 --max-torque 0.3   # gains / torque for tuning
```

## The gripper service

```bash
just groot-gripper-service motion   # or: telemetry (never enables the motor)
just groot-gripper home             # MOVES: opens to the open stop (every session: position is lost at power-off)
just groot-gripper calibrate right --yes --w-stroke-mm 92.1   # MOVES end to end, jaws clear; stores ~/.capra/grippers/right.json
just groot-gripper close right --hold-nm 0.4 --expect-mm 40   # HOLDING 40 mm / EMPTY
just groot-gripper release          # opens (tokenless, like halt / kill)
just groot-gripper watch            # the telemetry lane
```

`gripper_server.py` owns the bus of one side for its whole life (the side
lock). It is single-threaded and runs at 200 Hz. In each tick it answers the
requests, sends one torque frame and publishes the telemetry. The torque frame
never exceeds 0.5 Nm and goes through the same send allow-list. A 0.3 s timer
hard-exits a stalled loop, and the motor's own 400 ms watchdog then damps the
motor. So a hold never outlives the process.

The drive (`--grippers right,left`) is the gateway of the gripper service. HALT,
STOP, the X button of the remote and the battery floor FREEZE the jaws. A
frozen hold keeps its grip and never becomes tighter. A jaw in motion stops,
damped. KILL and the Select button of the remote make the jaws LIMP.
`gripper_release` opens the jaws without a token.

A fault disables the motor, with a check that the disable took effect, and
latches until a person resets it. The faults are: the motor status, lost
feedback, velocity, temperature, and travel outside the stroke.

- `gripper_core.py`: pure logic, with the time passed in. The states are OFF,
  READY, HOMING, CALIBRATING, MOVING, GRASPING, HOLDING, EMPTY, RELEASING,
  FROZEN and FAULT. The module also holds the homing, the guarded calibration
  sweep, the width, the grasp signal (HOLDING / EMPTY / LOST) and the stop
  tiers.
- `gripper_server.py`: the process. It owns the CAN bus, the REP socket:5575
  (left:5577) and the PUB socket:5576 (left:5578).
- `link.py`: the client that the drive holds. It retries the stop tiers until
  the service acknowledges them.
- `gripper_ctl.py`: the operator CLI behind `just groot-gripper`.

Before the one-time install, you can load the driver by hand with
`sudo insmod …/gs_usb.ko` and start the CAN links. Then the probe finds each
dongle by its serial under any name (for example can4/can5). The service and
the motion test need the installed names.

## Files

- `dmcan.py`: the shared layer. It reads the dongle serials (`gripper_serial`),
  and it holds the Damiao frame encoding, the send allow-list, and a
  standard-library SocketCAN bus. It
  needs no python-can.
- `probe.py`: the read-only status. It sends register reads (0x7FF, 0x33)
  only. It refuses a busy bus and stops at the first unacknowledged frame. It
  prints the coexistence section first (see "Another gripper server on the Thor").
- `gentle_move.py`: the motion test. It is single-threaded. It clamps the
  torque at the wire-code level. It checks every received frame (fault,
  travel, velocity). A target counts only after the gripper reaches it AND is
  still. It checks the disable against fresh feedback. The default gains are
  KP 6 / KD 0.08. The package's own gains (20 / 0.3) limit-cycled.
- `install_grippers.sh`: the one-time root install. It generates
  `/usr/local/sbin/capra-can-up.sh` from `dmcan.py`. The udev rule runs that
  helper to start a CAN link. The helper accepts only can_right / can_left.
  It checks the USB id and the serial of the dongle before it touches the
  link. The installer also installs `/etc/tmpfiles.d/capra-grippers.conf`,
  which `dmcan.py --tmpfiles` generates.
- `gs_usb/`: NVIDIA's L4T R38.2.1 `gs_usb.c`. The Thor kernel does not include
  it. The installer builds it out of tree. See `gs_usb/SOURCE.md`.

## The per-side lock

The probe, the motion test and the installer each hold a per-side `flock` on
`/run/capra-grippers/capra-gripper-<side>.lock` while they use a gripper. The
directory is `2770 root:unitree`, and systemd-tmpfiles creates it at every
boot. The user of the coding agent (`capra-agent`) is not in the group
`unitree`. So the agent cannot enter the directory, cannot hold a lock, and
cannot make every tool report Busy.

The tools refuse to run if the lock directory is unsafe. They report
`LockDirUnsafe`, like Busy. The directory is unsafe if it is missing, is not
a directory, is open to all users, or does not belong to root. There is no
fallback to the world-writable `/run/lock`.

The lock only coordinates Capra's own tools. It is advisory and does nothing
against a raw socket. The seccomp filter of the agent's jail
(`scripts/g1/jail/`) keeps the agent off the CAN buses. While the
gripper service runs, it holds the lock of the right side. So
`just groot-grippers` and `groot-gripper-test` report that gripper as busy.

## Another gripper server on the Thor

Another YAM gripper server can be installed on the Thor, for example a
`yam_gripper_server` systemd unit with auto-start. Such a server can grab the
CAN buses, and it can calibrate the grippers on its own (full open, full
close) as soon as it finds them. Such a server looks for `can_gripper_l` /
`can_gripper_r`. This repo names the interfaces `can_right` and `can_left`, so
that server does not find the grippers.

**WARNING:** Do not point another gripper server at these grippers while the
gripper service of this repo runs. Two programs on one bus fight for the
motor.

The probe checks this coexistence in every session. It prints the result
before its per-side rows. The operator reads it in `just groot-grippers`
(groot-up step 4b). The probe prints `***` in these cases:

- `yam_gripper_server.service` or `.timer` is live. Stop and disable it
  before you power the grippers.
- A `*.rules` file under `/etc/udev/rules.d` or `/lib/udev/rules.d`, other
  than `90-capra-grippers.rules`, mentions a dongle serial or assigns
  `can_right` / `can_left`. The installer refuses this only when it runs.
- The serial of a dongle resolves to an interface that is not its name in the
  table above. Another rule renamed it, or the installer has not installed
  the names yet.

These lines are warnings. The exit code still says only whether every
requested gripper answered.
