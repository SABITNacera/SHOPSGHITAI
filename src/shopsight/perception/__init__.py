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
from shopsight.perception.linkage import (
    LINK_METHOD_RAW,
    LINK_METHOD_REID,
    Tracklet,
    build_tracklets,
    build_visits,
    candidate_links,
    select_links,
)
from shopsight.perception.reid import (
    DESCRIPTOR_DIMS,
    TrackDescriptor,
    TrackDescriptorAccumulator,
    cosine_similarity,
    describe_crop,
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
    "DESCRIPTOR_DIMS",
    "LINK_METHOD_RAW",
    "LINK_METHOD_REID",
    "PERSON_CLASS_ID",
    "REQUIRED_KEYS",
    "Detection",
    "PersonDetector",
    "TrackDescriptor",
    "TrackDescriptorAccumulator",
    "TrackerConfigError",
    "TrackerFingerprint",
    "Tracklet",
    "_default_project_root",
    "build_tracklets",
    "build_visits",
    "candidate_links",
    "cosine_similarity",
    "describe_crop",
    "load_tracker_config",
    "parse_tracker_yaml",
    "resolve_model_path",
    "resolve_tracker_path",
    "select_links",
    "sha256_file",
    "tracker_fingerprint",
    "validate_tracker_config",
]
