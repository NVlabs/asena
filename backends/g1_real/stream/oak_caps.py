"""What sensors does this OAK have, and what can each actually do?

Run when the RGB preview looks dark, noisy, or lower-resolution than expected.

Context: an OAK server streams CAM_A (the COLOUR sensor — correct; the other
two lenses are mono, used for stereo depth). With `sensorResolution`
UNPINNED, depthai auto-selects a sensor mode, and its own
docstring warns that mode can differ between runs AND changes the field of
view. A low mode also means fewer photons per output pixel, which reads as
"dark and noisy" long before it reads as "wrong resolution".

Must be run with every OAK server STOPPED — depthai access is exclusive.
`just groot-oak-caps` stops them first (the oak / oak_stereo units through the
supervisor, then a hand-launched OAK server).
"""

from __future__ import annotations

import depthai as dai

# OpenCV's order, which depthai's Perspective model uses (cv2.projectPoints' 14-vector)
COEFF_NAMES = tuple("k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tauX tauY".split())


def main() -> None:
    with dai.Device() as d:
        name = getattr(d, "getDeviceName", lambda: "?")()
        print(f"  device: {name}")
        # USB link speed, because it silently halves the useful frame rate and
        # is invisible in every other symptom. An OAK-D-W on HIGH (USB 2.0)
        # still streams and still reports the same intrinsics, it just starves
        # under load — which looks like a flaky camera, not a cabling problem.
        # `lsusb` showing the device under the 2.0 root hub is the other tell.
        try:
            speed = d.getUsbSpeed().name
            note = {
                "SUPER": "USB 3.0 — full bandwidth",
                "SUPER_PLUS": "USB 3.1+ — full bandwidth",
                "HIGH": "USB 2.0 — DEGRADED: reseat, or try another "
                "cable/port (OAK needs a USB3 data cable, and "
                "charge-only or long cables silently fall back)",
                "FULL": "USB 1.1 — unusable",
                "LOW": "USB 1.0 — unusable",
            }.get(speed, "")
            print(f"  usb speed: {speed}   {note}")
        except Exception as e:
            print(f"  usb speed: unavailable ({e})")
        print("  connected cameras:")
        for c in d.getConnectedCameraFeatures():
            modes = sorted({(cf.width, cf.height) for cf in c.configs})
            types = ",".join(t.name for t in c.supportedTypes)
            print(f"    {c.socket.name:8s} {c.sensorName:12s} {types:8s}")
            print(f"             modes: {modes[-8:]}")
        print()
        # THE important number. gr00t's nav_utils hardcodes fx=338.17 at
        # 640x480 -> 86.837 deg HFOV — the NARROW OAK-D figure. This device
        # reports OAK-D-W (wide), so ask the camera for its own calibration
        # rather than trusting a constant (capra/sensors/oak.py records what it reports).
        import math

        calib = d.readCalibration()
        for sock, label in ((dai.CameraBoardSocket.CAM_A, "CAM_A (colour)"),):
            for w, h in ((640, 400), (1280, 800)):
                try:
                    K = calib.getCameraIntrinsics(sock, w, h)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {label} {w}x{h}: no calibration ({exc})")
                    continue
                fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
                hfov = 2 * math.degrees(math.atan(w / (2 * fx)))
                vfov = 2 * math.degrees(math.atan(h / (2 * fy)))
                print(f"  {label} {w}x{h}: fx={fx:.2f} fy={fy:.2f} cx={cx:.1f} cy={cy:.1f}")
                print(f"           -> HFOV {hfov:.1f} deg   VFOV {vfov:.1f} deg")
        try:
            print(
                f"  device-reported FOV (CAM_A): "
                f"{calib.getFov(dai.CameraBoardSocket.CAM_A):.1f} deg"
            )
        except Exception:  # noqa: BLE001
            pass
        # Lens coverage vs RECTILINEAR coverage are different numbers, and the
        # gap is the whole question. getFov() reports what the LENS sees; the
        # pinhole fx above describes the UNDISTORTED projection, which is
        # narrower because a rectilinear model cannot represent a fisheye edge.
        #
        # ALL the coefficients, not the first 8: depthai's Perspective
        # model has 14, and the calibration and the head OAK unit use all of
        # them. Whether the thin-prism and tilt tail is non-zero on this unit is
        # exactly what a [:8] slice would hide. %g, not round(.., 5):
        # a 1e-6 tilt is not zero.
        try:
            dist = [float(c) for c in calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A)]
            model = calib.getDistortionModel(dai.CameraBoardSocket.CAM_A)
            print(f"  distortion model: {model}")
            names = [COEFF_NAMES[i] if i < len(COEFF_NAMES) else f"c{i}" for i in range(len(dist))]
            print(f"  coeffs ({len(dist)}):")
            for i in range(0, len(dist), 4):
                row = zip(names[i : i + 4], dist[i : i + 4])
                print("    " + "  ".join(f"{n}={c:.6g}" for n, c in row))
        except Exception as exc:  # noqa: BLE001
            print(f"  distortion: unavailable ({exc})")
        print()
        print("  (the narrow OAK-D figure gr00t assumes: HFOV 86.837 deg, fx=338.17 @640)")
        print()
        print("  NOTE: CAM_A is the colour sensor and is what we stream.")
        print("        CAM_B / CAM_C are mono (stereo pair) — not a better RGB.")


if __name__ == "__main__":
    main()
