# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ASENA-VLN: load the checkpoint, build the prompt for a step, generate and decode.

    from asena_vln import ASENAVLN

    model = ASENAVLN.from_pretrained("path/to/asenavln-4b")
    pred = model.predict(frames, instruction)     # frames: every RGB frame of the episode so far
    pred.waypoints                                # (K, 3) x, y, theta in the current body frame
    pred.stop                                     # True if the route ends inside the window
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import prompt, tokens

MAX_NEW_TOKENS = 48


@dataclass
class Prediction:
    waypoints: np.ndarray
    stop: bool
    head: dict = field(default_factory=dict)
    frame_ids: list[int] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)


class ASENAVLN:
    def __init__(self, model, processor, base_id: int, device: str):
        self.model = model
        self.processor = processor
        self.base_id = int(base_id)
        self.device = device
        ip = processor.image_processor
        self.factor = int(getattr(ip, "patch_size", 16)) * int(getattr(ip, "merge_size", 2))

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cuda", dtype: str = "bfloat16",
                        attn_implementation: str = "sdpa") -> ASENAVLN:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=getattr(torch, dtype), attn_implementation=attn_implementation)
        model = model.to(device).eval()
        processor = AutoProcessor.from_pretrained(path)
        base_id = getattr(model.config, "asena_base_id", None)
        if base_id is None:
            base_id = getattr(model.config, "capraxl_base_id", None)
        if base_id is None:
            raise ValueError("Checkpoint config must define asena_base_id or capraxl_base_id.")
        return cls(model, processor, base_id, device)

    def build_inputs(self, frames: list[Image.Image], instruction: str,
                     t_now: int | None = None) -> tuple[str, list[Image.Image], list[int]]:
        """The chat text, the resized images and their frame indices for step ``t_now``."""
        t_now = len(frames) - 1 if t_now is None else int(t_now)
        frame_ids = prompt.history_frames(t_now)
        images = []
        for t, n_tok in zip(frame_ids, prompt.allocate_tokens(len(frame_ids))):
            src = frames[t].convert("RGB") if frames[t].mode != "RGB" else frames[t]
            h, w = prompt.image_size_for_tokens(n_tok, src.size[1], src.size[0], self.factor)
            images.append(src.resize((w, h), Image.BILINEAR) if (w, h) != src.size else src)
        return prompt.build_chat(instruction, frame_ids), images, frame_ids

    def predict(self, frames: list[Image.Image], instruction: str,
                t_now: int | None = None) -> Prediction:
        """Predict from the frames of the episode so far; frame 0 is the start view."""
        import torch

        chat, images, frame_ids = self.build_inputs(frames, instruction, t_now)
        inputs = self.processor(text=[chat], images=[images], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                      do_sample=False, num_beams=1)
        new_ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        local = [i - self.base_id for i in new_ids]
        head = tokens.decode_head(local)
        waypoints, stop = tokens.decode_trajectory(local)
        return Prediction(waypoints=waypoints, stop=stop, head=head,
                          frame_ids=frame_ids, token_ids=new_ids)
