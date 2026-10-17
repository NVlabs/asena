"""Is the 360 camera actually PUBLISHING? (not merely "started")

A camera unit that started is not a camera that publishes. The X5
enumerates over USB only in webcam mode, so the lsusb-based pick can be
correct at boot and wrong a minute later; the theta unit then polls
forever for a Ricoh that is not there. Everything downstream —
pano — i.e. every look the operator takes — fails with
"no rgb360 frame yet" while the bring-up says ok.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

#: the same ssh alias the rest of the tooling uses (just/g1-real.just
#: groot_host); a bare user@dns fails host-key verification
HOST = os.environ.get("ASENA_THOR_HOST", "thor")
#: the runtime venv's python ON THE THOR (ASENA_PY, as the recipes read it)
THOR_PY = os.environ.get(
    "ASENA_PY", os.environ.get("ASENA_HOME", "/home/unitree/asena") + "/.venv/bin/python")
PROBE = """
import json, zmq
c = zmq.Context.instance()
s = c.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 4000); s.setsockopt(zmq.LINGER, 0)
s.connect("tcp://127.0.0.1:5566")
s.send_json({"action": "pano", "params": {}})
try:
    r = s.recv_json()
    print(json.dumps({"ok": r.get("status") == "ok",
                      "age": r.get("age_s"), "msg": r.get("message", "")[:90]}))
except Exception as e:
    print(json.dumps({"ok": False, "msg": str(e)[:90]}))
"""


def main() -> int:
    py = THOR_PY
    deadline = time.time() + 40
    last = {}
    while time.time() < deadline:
        # code over STDIN, never as a quoted argv string: nested quotes in
        # the probe get mangled by the remote shell and the check then
        # reports a camera failure that is really a quoting failure
        r = subprocess.run(["ssh", HOST, py, "-"], input=PROBE,
                           capture_output=True, text=True, timeout=30)
        try:
            last = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            last = {"ok": False, "msg": (r.stderr or r.stdout)[-90:]}
        if last.get("ok"):
            print(f"[up]     camera VERIFIED — frames flowing "
                  f"(age {last.get('age')}s)")
            return 0
        time.sleep(4)
    # name WHICH failure it is: "no camera on USB" and "camera on USB but
    # the wrong unit is running" need different hands-on actions, and a
    # single message sends someone to restart a unit when the real answer
    # is to wake the camera
    usb = subprocess.run(["ssh", HOST, "lsusb"], capture_output=True,
                         text=True, timeout=20).stdout
    x5, theta = "2e1a:0005" in usb, "05ca:2717" in usb
    if not x5 and "070a:4027" in usb:
        # a THIRD state: the X5 present but enumerated as 070a:4027 —
        # its file-transfer/U-disk mode. "No camera" advice would send the
        # human to wake a camera that is already awake.
        print("[up] *** the X5 IS on USB but in FILE-TRANSFER mode "
              "(070a:4027), not webcam mode. On the camera's screen, "
              "choose 'Webcam' in the USB mode dialog, then re-run "
              "`just groot-up`.", flush=True)
        return 1
    print(f"[up] *** CAMERA NOT PUBLISHING: {last.get('msg')}", flush=True)
    print("[up] *** pano and every operator look will fail.",
          flush=True)
    if not x5 and not theta:
        print("[up] *** NO 360 camera is on USB at all. The X5 leaves "
              "webcam mode when it sleeps or its battery dies — wake it, "
              "hold Mode until the screen says Webcam, then re-run "
              "`just groot-up`.", flush=True)
        return 1
    # SELF-HEAL the one case that is unambiguous: a camera is on USB and
    # the other unit is running. The X5 enumerates only in webcam mode, so
    # groot-up's lsusb pick is a snapshot that goes stale the moment the
    # camera sleeps — making a human retype the fix every time is how a
    # session gets lost to a green light.
    want = "insta" if x5 else "theta"
    other = "theta" if x5 else "insta"
    print(f"[up] *** a camera IS on USB ({want}) but nothing is "
          f"publishing — switching from {other} to {want} and retrying",
          flush=True)
    import pathlib
    ctl = str(pathlib.Path(__file__).with_name("stack_ctl.py"))
    for verb, unit in (("stop", other), ("start", want)):
        subprocess.run([sys.executable, ctl, verb, unit],
                       capture_output=True, text=True, timeout=90)
    time.sleep(8)
    r = subprocess.run(["ssh", HOST, py, "-"], input=PROBE,
                       capture_output=True, text=True, timeout=30)
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        got = {"ok": False}
    if got.get("ok"):
        print(f"[up]     camera VERIFIED after switching to {want} "
              f"(age {got.get('age')}s)", flush=True)
        return 0
    print(f"[up] *** still not publishing after switching to {want} — "
          "wake the camera (hold Mode until the screen says Webcam) and "
          "re-run `just groot-up`.", flush=True)
    return 1



if __name__ == "__main__":
    sys.exit(main())
