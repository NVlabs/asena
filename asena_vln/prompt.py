# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prompt of ASENA-VLN: which frames it sees, at what resolution, and the chat text.

At step t the model sees at most 8 frames of the episode: frame t and seven frames spread
evenly over [0, t-1]. Later frames get more visual tokens. The budget follows the
allocation the model was trained with: 4096 tokens over a four-view rig with a temporal
decay of 3, of which the front view keeps its share. Each frame is resized to fit its
budget.

The user turn puts the instruction and the task first, then one line per frame:

    You are given a navigation instruction, then a history of egocentric observations.

    Navigation instruction: {"goal":"<instruction>","quality":5}

    Please output the pixel goal and heading, then output the future trajectory.

    Observations:
    Time step 0 Front View <image>
    ...
    Time step 23 Front View <image>
"""

from __future__ import annotations

import json
import math

import numpy as np

SYSTEM = "You are a multimodal assistant for embodied navigation and visual understanding."
INTRO = "You are given a navigation instruction, then a history of egocentric observations."
TASK = "Please output the pixel goal and heading, then output the future trajectory."
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"

MAX_FRAMES = 8
TOKEN_BUDGET = 4096
GAMMA = 3.0
MIN_TOKENS, MAX_TOKENS = 64, 256
VIEW_ORDER = ("left", "front", "right", "back")
VIEW_WEIGHTS = {"left": 1.0, "front": 2.0, "right": 1.0, "back": 0.5}


def instruction_text(instruction: str, quality: int = 5) -> str:
    """The instruction as the model reads it. The text is kept verbatim."""
    return json.dumps({"goal": instruction, "quality": int(quality)},
                      ensure_ascii=False, separators=(",", ":"))


def history_frames(t_now: int, max_frames: int = MAX_FRAMES) -> list[int]:
    """Frame t_now and up to ``max_frames - 1`` frames spread evenly over [0, t_now - 1]."""
    n = min(t_now + 1, max_frames)
    if t_now == 0 or n == 1:
        return [t_now]
    hist = np.unique(np.linspace(0, t_now - 1, n - 1, dtype=np.int32)).tolist()
    return hist + [t_now]


def allocate_tokens(n_frames: int) -> list[int]:
    """Visual tokens of the front view for each of ``n_frames`` frames, oldest first.

    Algorithm 1 of the training recipe: every (frame, view) cell starts at the floor, and the
    rest of the budget goes out in proportion to exp(gamma * t / (T - 1)) times the view weight,
    capped per cell. Only the front column is kept.
    """
    n_views = len(VIEW_ORDER)
    cells = n_frames * n_views
    budget = max(cells * MIN_TOKENS, min(cells * MAX_TOKENS, TOKEN_BUDGET))
    alloc = np.full((n_frames, n_views), MIN_TOKENS, dtype=np.int64)
    remaining = budget - cells * MIN_TOKENS

    if n_frames <= 1:
        omega = np.ones(1, dtype=np.float64)
    else:
        omega = np.exp(GAMMA * np.arange(n_frames, dtype=np.float64) / (n_frames - 1))
    weights = np.outer(omega, np.array([VIEW_WEIGHTS[v] for v in VIEW_ORDER], dtype=np.float64))

    open_cells = np.ones_like(alloc, dtype=bool)
    while remaining > 0 and open_cells.any():
        w = weights * open_cells
        total = w.sum()
        if total <= 0:
            break
        add = np.minimum(np.floor(w / total * remaining).astype(np.int64), MAX_TOKENS - alloc)
        if add.sum() <= 0:
            for k in w.flatten().argsort()[::-1]:
                ti, ci = divmod(int(k), n_views)
                if alloc[ti, ci] < MAX_TOKENS:
                    take = min(int(remaining), MAX_TOKENS - int(alloc[ti, ci]))
                    alloc[ti, ci] += take
                    remaining -= take
                    if remaining <= 0:
                        break
            break
        alloc += add
        remaining -= int(add.sum())
        open_cells = alloc < MAX_TOKENS
    return alloc[:, VIEW_ORDER.index("front")].tolist()


def image_size_for_tokens(n_tokens: int, height: int, width: int,
                          factor: int = 32) -> tuple[int, int]:
    """(height, width) that keeps the aspect ratio and uses at most ``n_tokens`` tokens."""
    n = max(1, int(n_tokens))
    aspect = height / max(width, 1)
    h_cells = max(1, int(math.sqrt(n * aspect)))
    w_cells = max(1, int(math.sqrt(n / max(aspect, 1e-6))))
    return h_cells * factor, w_cells * factor


def build_chat(instruction: str, frame_ids: list[int], quality: int = 5) -> str:
    """The full chat text, up to the assistant turn, with one image slot per frame."""
    head = [INTRO, "", f"Navigation instruction: {instruction_text(instruction, quality)}",
            "", TASK, "", "Observations:"]
    user = "\n".join(head + [f"Time step {t} Front View {IMAGE}" for t in frame_ids])
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")
