#!/usr/bin/env python3
"""Robot-mic capture on the Thor: record -> gate -> gain -> ASR.

Run ON the Thor by the drive server's `listen` action. Prints one JSON line:
{"text", "rms", "gain", "seconds"} or {"error"}.

THREE THINGS THIS FILE IS CAREFUL ABOUT:

*Native format.* The Theta X's mic is a quiet device — a still room reads
-57 dBFS — so the audio needs 20-50x gain before an ASR can use it.
Capturing at its native S24_3LE/48 kHz instead of letting ALSA hand us
16-bit leaves eight more bits below the signal, which is the difference
between amplifying speech and amplifying quantization noise.

*A speech gate.* Whisper hallucinates fluently from amplified silence: an
empty room can come back as "Hey," repeated two hundred times. So we compare the
loudest short window against the quiet ones and refuse to transcribe when
nothing stands out — an honest "no speech" beats a confident lie.

*Whole seconds.* arecord's -d rejects "6.0" and returns no audio at all,
which looks like a USB fault of the camera.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np

NATIVE_RATE = 48_000
OUT_RATE = 16_000
TARGET_RMS = 3000.0        # in 16-bit units, what the ASR likes
MAX_GAIN = 60.0            # safe because the source is 24-bit
#: Speech gate: the loudest 300 ms window must stand this far above the
#: quiet ones. 1.5, not 2.5 — this mic runs heavy AGC, so real speech lifts
#: the ratio only to ~1.3-2.0 (measured on the robot) while a still room
#: sits near 1.1. The repetition guard below is the second line
#: of defence against whatever slips through.
SPEECH_RATIO = 1.5
WIN_S = 0.3


def find_capture_card() -> int | None:
    """ALSA card index of the USB mic (not the Jetson's own APE/HDA codecs)."""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return None
    for line in out.splitlines():
        m = re.match(r"card (\d+): (\S+)", line)
        if m and "APE" not in m.group(2) and "HDA" not in m.group(2):
            return int(m.group(1))
    return None


def record(card: int, seconds: int) -> tuple[bytes, str]:
    """(raw S24_3LE bytes, why-it-is-short). One retry: the endpoint is
    briefly busy right after the camera re-enumerates."""
    err = ""
    for attempt in (1, 2):
        p = subprocess.run(
            ["arecord", "-D", f"plughw:{card},0", "-f", "S24_3LE",
             "-r", str(NATIVE_RATE), "-c", "1", "-d", str(seconds), "-t", "raw"],
            capture_output=True, timeout=seconds + 20)
        if len(p.stdout) >= NATIVE_RATE:
            return p.stdout, ""
        lines = (p.stderr or b"").decode(errors="replace").strip().splitlines()
        err = lines[-1] if lines else f"arecord exit {p.returncode}"
        if attempt == 1:
            time.sleep(0.6)
    return b"", err


def to_float(raw: bytes) -> np.ndarray:
    """S24_3LE little-endian 3-byte frames -> float32 in [-1, 1]."""
    b = np.frombuffer(raw[:len(raw) - len(raw) % 3], np.uint8)
    b = b.reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v & 0x800000, v - (1 << 24), v)
    return v.astype(np.float32) / 8388608.0


def speech_present(x: np.ndarray, rate: int) -> tuple[bool, float]:
    """(has speech, loudest-window / quiet-floor ratio)."""
    n = max(1, int(WIN_S * rate))
    usable = (len(x) // n) * n
    if usable < n * 3:
        return False, 0.0
    w = x[:usable].reshape(-1, n)
    rms = np.sqrt((w.astype(np.float64) ** 2).mean(axis=1)) + 1e-9
    ratio = float(rms.max() / np.percentile(rms, 25))
    return ratio >= SPEECH_RATIO, ratio


def looks_hallucinated(text: str) -> bool:
    """Whisper's silence tic: one short token repeated to fill the clip."""
    words = [w.strip(" ,.!?").lower() for w in text.split() if w.strip(" ,.!?")]
    if len(words) < 8:
        return False
    top = max(set(words), key=words.count)
    return words.count(top) / len(words) > 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--stt", default="http://127.0.0.1:8095/transcribe")
    a = ap.parse_args()
    secs = max(1, int(round(a.seconds)))     # arecord -d takes whole seconds

    card = find_capture_card()
    if card is None:
        print(json.dumps({"error": "no USB capture card — is the Theta in "
                                   "LIVE mode? (its audio interfaces go away "
                                   "when it drops off USB)"}))
        return 1
    raw, why = record(card, secs)
    if not raw:
        print(json.dumps({"error": f"mic capture failed on card {card}: {why}"}))
        return 1

    x = to_float(raw)
    ok, ratio = speech_present(x, NATIVE_RATE)
    rms16 = float(np.sqrt((x.astype(np.float64) ** 2).mean()) * 32768)
    if not ok:
        print(json.dumps({"text": "", "note": "no speech detected",
                          "rms": round(rms16, 1), "ratio": round(ratio, 2),
                          "seconds": secs}))
        return 0

    # 48k -> 16k by 3x block mean (cheap anti-alias, plenty for speech)
    keep = (len(x) // 3) * 3
    y = x[:keep].reshape(-1, 3).mean(axis=1)
    gain = min(MAX_GAIN, TARGET_RMS / max(rms16, 1.0))
    pcm = np.clip(y * gain * 32768.0, -32768, 32767).astype(np.int16).tobytes()

    try:
        req = urllib.request.Request(
            a.stt, data=pcm,
            headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            out = json.loads(resp.read())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": f"stt sidecar: {type(e).__name__}: {e}"}))
        return 1

    text = str(out.get("text", "")).strip()
    res = {"text": text, "rms": round(rms16, 1), "gain": round(gain, 1),
           "ratio": round(ratio, 2), "seconds": secs}
    if looks_hallucinated(text):
        res["text"] = ""
        res["note"] = "discarded a repetition loop (too quiet to trust)"
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
