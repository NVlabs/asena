# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ASENA-VLN inference without the model: the frames it sees, the prompt, the decoding of its
output and the walker. The values are the ones the checkpoint was trained and evaluated with."""

from __future__ import annotations

import numpy as np

from asena_vln import prompt, tokens, walker


def test_history_frames_and_token_budget():
    assert prompt.history_frames(0) == [0]
    assert prompt.history_frames(23) == [0, 3, 7, 11, 14, 18, 22, 23]
    assert prompt.history_frames(150) == [0, 24, 49, 74, 99, 124, 149, 150]
    assert prompt.allocate_tokens(8) == [81, 91, 106, 129, 164, 220, 256, 256]
    assert prompt.allocate_tokens(1) == [256]
    assert prompt.image_size_for_tokens(256, 720, 720) == (512, 512)
    assert prompt.image_size_for_tokens(64, 480, 640) == (192, 288)


def test_chat_puts_the_instruction_first_and_keeps_it_verbatim():
    chat = prompt.build_chat("Go to the kitchen. ", [0, 3, 7])
    assert chat.startswith(f"<|im_start|>system\n{prompt.SYSTEM}<|im_end|>\n<|im_start|>user\n")
    assert chat.endswith("<|im_end|>\n<|im_start|>assistant\n")
    user = chat.split("<|im_start|>user\n")[1].split("<|im_end|>")[0].split("\n")
    assert user[:7] == [prompt.INTRO, "",
                        'Navigation instruction: {"goal":"Go to the kitchen. ","quality":5}',
                        "", prompt.TASK, "", "Observations:"]
    assert user[7:] == [f"Time step {t} Front View {prompt.IMAGE}" for t in (0, 3, 7)]


def _stream():
    return [tokens.U_BASE + 64, tokens.V_BASE + 300, tokens.R_BASE + 11, tokens.LAST_BASE + 1,
            tokens.TRAJ_START,
            tokens.X_BASE + 30, tokens.Y_BASE + 128, tokens.TH_BASE + 72,
            tokens.X_BASE + 60, tokens.Y_BASE + 128, tokens.TH_BASE + 80,
            tokens.STOP, tokens.TRAJ_END]


def test_decode_head_and_trajectory():
    head = tokens.decode_head(_stream())
    assert head["kind"] == "goal" and head["is_last"] and head["yaw_deg"] == -15.0
    assert abs(head["u"] - 503.90625) < 1e-9 and abs(head["v"] - 586.9140625) < 1e-9
    poses, stop = tokens.decode_trajectory(_stream())
    assert stop and poses.shape == (2, 3)
    assert np.allclose(poses[1], [0.30537109375, 0.004296875, np.radians(15.0)])
    assert tokens.decode_head([tokens.PG_STOP, tokens.TRAJ_START])["kind"] == "stop"
    run = [tokens.ACT_BASE + tokens.ACT_LEFT, tokens.RUN_BASE + 2, tokens.TRAJ_START]
    assert tokens.decode_head(run) == {"kind": "none", "actions": [2, 2, 2], "n": 2}
    assert tokens.decode_trajectory(_stream()[:9])[0].shape == (1, 3)


def test_walker():
    poses, stop = tokens.decode_trajectory(_stream())
    assert walker.waypoints_to_actions(poses, stop) == [tokens.ACT_FORWARD, tokens.ACT_STOP]
    ahead = np.array([[0.25 * (k + 1), 0.0, 0.0] for k in range(8)])
    assert walker.waypoints_to_actions(ahead, True) == [tokens.ACT_FORWARD] * 4
    turn = np.array([[0.0, 0.0, -np.radians(15.0) * (k + 1)] for k in range(2)])
    assert walker.waypoints_to_actions(turn, False) == [tokens.ACT_RIGHT] * 2
    assert walker.waypoints_to_actions(np.zeros((0, 3)), True) == []
    assert walker.waypoints_to_actions(np.zeros((0, 3)), False) == [tokens.ACT_FORWARD]
