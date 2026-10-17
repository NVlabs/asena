#!/usr/bin/env python3
"""Speech-to-text sidecar for the Thor — the backend of the `listen` tool.

A model loaded ONCE behind plain HTTP, so a transcription costs inference
(~0.3 s) rather than a 30 s model load, and the processes that ask for one
(the drive's `listen` action through mic_capture.py) stay free of torch/CUDA.

    POST /transcribe   raw 16 kHz mono s16le PCM body -> {"text": ...}
    GET  /health       {"ok": true, "model": ..., "device": ...}

Model: NVIDIA Parakeet (parakeet-tdt-0.6b-v2 by default) via transformers —
English with punctuation, small enough to sit beside the grasp lane's models on
the Thor's GPU. --model swaps it (any transformers ASR checkpoint;
openai/whisper-* works and is the fallback when Parakeet's architecture is
unavailable).

    $ASENA_PY stt_service.py --port 8095      # the runtime venv's python
"""

from __future__ import annotations

import argparse
import io
import json
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 16_000
_ASR: dict = {"pipe": None, "name": "", "device": ""}


def _load(model: str) -> None:
    import torch
    from transformers import pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _ASR["pipe"] = pipeline(
        "automatic-speech-recognition", model=model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device=0 if device == "cuda" else -1)
    _ASR["name"], _ASR["device"] = model, device
    print(f"[stt] {model} ready on {device}", flush=True)


def _pcm_to_float(pcm: bytes):
    """s16le bytes -> float32 [-1, 1] mono at SAMPLE_RATE."""
    import numpy as np
    a = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], np.int16)
    return a.astype("float32") / 32768.0


def _wav_bytes(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            self._json(200, {"ok": _ASR["pipe"] is not None,
                             "model": _ASR["name"], "device": _ASR["device"]})
        else:
            self._json(404, {"error": "GET /health"})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/transcribe"):
            self._json(404, {"error": "POST /transcribe"})
            return
        n = int(self.headers.get("Content-Length", 0))
        pcm = self.rfile.read(n) if n else b""
        # An empty/short body is a caller bug, not a model failure — say so
        # rather than letting the ASR hallucinate words out of silence.
        if len(pcm) < SAMPLE_RATE // 4 * 2:      # < 0.25 s
            self._json(400, {"error": "need >=0.25 s of 16 kHz s16le PCM"})
            return
        try:
            out = _ASR["pipe"](_pcm_to_float(pcm))
            self._json(200, {"text": str(out.get("text", "")).strip(),
                             "seconds": round(len(pcm) / 2 / SAMPLE_RATE, 2)})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *_args) -> None:  # keep the console for real events
        return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v2")
    ap.add_argument("--fallback", default="openai/whisper-small.en",
                    help="used when --model cannot be loaded")
    a = ap.parse_args()
    try:
        _load(a.model)
    except Exception as e:  # noqa: BLE001
        print(f"[stt] {a.model} failed ({e}); falling back to {a.fallback}",
              flush=True)
        _load(a.fallback)
    print(f"[stt] serving on :{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), Handler).serve_forever()  # noqa: S104
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
