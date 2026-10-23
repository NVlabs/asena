# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline scoring of the deck's flight-recorder bags (``asena.eval.bag``).

The bag reader + extractors score a recorded session (incidents, locomotion and
gating, the guard's alarm profile, explored area, SLAM health) after the fact; the
deck's /api/evaluate runs ``scripts/eval/bag_eval.py`` on the Thor over the same
package.
"""
