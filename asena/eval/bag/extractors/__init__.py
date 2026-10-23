# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One extractor per concern; each owns its topics and its aggregates."""
from asena.eval.bag.extractors.incidents import IncidentsExtractor
from asena.eval.bag.extractors.locomotion import LocomotionExtractor
from asena.eval.bag.extractors.perception import PerceptionExtractor
from asena.eval.bag.extractors.safety import SafetyExtractor
from asena.eval.bag.extractors.session import SessionExtractor
from asena.eval.bag.extractors.slamhealth import SlamHealthExtractor

DEFAULT = [SessionExtractor, LocomotionExtractor, SafetyExtractor,
           IncidentsExtractor, PerceptionExtractor, SlamHealthExtractor]
