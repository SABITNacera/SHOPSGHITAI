"""Indicateurs spatiaux : zones, segments, dwell, flux, evenements.

Le paquet remplace l'ancien module plat ``spatial.py`` tout en conservant son
contrat public. La separation suit la feuille de route MS4 :

- ``zones.py`` : affectation d'un point de pied a une zone par couche ;
- ``indicators.py`` : segments de visite, indicateurs par zone, transitions,
  matrice de flux et evenements de zone.

Toutes les unites par defaut restent en **pixels** et en **secondes video** :
aucune calibration metrique n'est disponible par defaut, donc aucune distance en
metres n'est produite. ``distance.py`` expose une conversion optionnelle qui
n'emet ``distance_m`` que si un ``pixels_per_meter`` explicite est fourni.
"""

from shopsight.spatial.distance import TrackDistance, TrackPoint, track_distances
from shopsight.spatial.indicators import (
    EVENT_TYPES,
    Segment,
    build_segments,
    flow_matrix,
    segment_evidence,
    total_tracks,
    zone_events,
    zone_metrics,
    zone_transitions,
)
from shopsight.spatial.zones import Observation, assign_zones

__all__ = [
    "EVENT_TYPES",
    "Observation",
    "Segment",
    "TrackDistance",
    "TrackPoint",
    "assign_zones",
    "build_segments",
    "flow_matrix",
    "segment_evidence",
    "total_tracks",
    "track_distances",
    "zone_events",
    "zone_metrics",
    "zone_transitions",
]
