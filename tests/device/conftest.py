# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-test isolation for the call-scoped image slot.

_CALL_IMAGES is a module-global contextvar. In PRODUCTION each request is
its own asyncio task, so a .set() inside one never escapes to another —
that is the isolation the design relies on. Under pytest every sync test
shares one context, so a test that stages images without taking them
leaves its slot visible to the next test. Reset per test: the fixture
enforces in the harness what tasks enforce at runtime.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _fresh_image_slot():
    from asena.device import tools
    tools._CALL_IMAGES.set(None)
    yield
    tools._CALL_IMAGES.set(None)
