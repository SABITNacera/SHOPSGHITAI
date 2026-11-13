"""Perception : detection de personnes et suivi multi-objets.

Le paquet conserve le contrat public historique ``shopsight.perception``
(``Detection``, ``PersonDetector``, ``resolve_model_path``) tout en separant la
configuration du tracker dans ``tracker.py``, comme prevu par MS3.
"""

from shopsight.perception.detector import (
    PERSON_CLASS_ID,
    Detection,
    PersonDetector,
    _default_project_root,
    resolve_model_path,
)
from shopsight.perception.tracker import (
    REQUIRED_KEYS,
    TrackerConfigError,
    TrackerFingerprint,
    load_tracker_config,
    parse_tracker_yaml,
    resolve_tracker_path,
    sha256_file,
    tracker_fingerprint,
    validate_tracker_config,
)

__all__ = [
    "PERSON_CLASS_ID",
    "REQUIRED_KEYS",
    "Detection",
    "PersonDetector",
    "TrackerConfigError",
    "TrackerFingerprint",
    "_default_project_root",
    "load_tracker_config",
    "parse_tracker_yaml",
    "resolve_model_path",
    "resolve_tracker_path",
    "sha256_file",
    "tracker_fingerprint",
    "validate_tracker_config",
]
