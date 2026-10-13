"""One extractor per concern; each owns its topics and its aggregates."""
from capra.eval.bag.extractors.incidents import IncidentsExtractor
from capra.eval.bag.extractors.locomotion import LocomotionExtractor
from capra.eval.bag.extractors.perception import PerceptionExtractor
from capra.eval.bag.extractors.safety import SafetyExtractor
from capra.eval.bag.extractors.session import SessionExtractor
from capra.eval.bag.extractors.slamhealth import SlamHealthExtractor

DEFAULT = [SessionExtractor, LocomotionExtractor, SafetyExtractor,
           IncidentsExtractor, PerceptionExtractor, SlamHealthExtractor]
