# ══════════════════════════════════════════════════════════════════════════════
# Personnel — separation heuristique par zone designee
# ══════════════════════════════════════════════════════════════════════════════
"""Separe le personnel des clients sans reconnaissance de personne.

Une zone avec ``employee_zone: true`` (la caisse) designe le personnel. Des
qu'une piste y pose son point de pied, elle reste employee pour tout le run.
C'est une heuristique : un client qui traverse la caisse peut etre classe
employe. Aucune verite terrain n'etant disponible, aucune justesse
d'identification n'est revendiquee.
"""

from typing import Dict, Iterable, List, Set, Tuple

import cv2
import numpy as np

EMPLOYEE_RULE = (
    "zone employee_zone=true ; une detection dont le point de pied est dans la "
    "zone classe la piste entiere comme employe (heuristique)"
)


def employee_zones(zones: Iterable) -> list:
    """Zones marquees ``employee_zone`` (objets Zone ou dictionnaires)."""
    return [zone for zone in zones if _flag(zone)]


def employee_zone_names(zones: Iterable) -> List[str]:
    return [_name(zone) for zone in employee_zones(zones)]


def _flag(zone) -> bool:
    if isinstance(zone, dict):
        return bool(zone.get("employee_zone", False))
    return bool(getattr(zone, "employee_zone", False))


def _name(zone) -> str:
    if isinstance(zone, dict):
        return str(zone.get("name", "zone"))
    return str(getattr(zone, "name", "zone"))


def _contains(zone, x: float, y: float) -> bool:
    if hasattr(zone, "contains_point"):
        return bool(zone.contains_point(x, y))
    polygon = zone.get("polygon", zone.get("points", [])) if isinstance(zone, dict) else []
    points = np.asarray(polygon, dtype=np.int32)
    if len(points) < 3:
        return False
    return cv2.pointPolygonTest(points, (float(x), float(y)), False) >= 0


def update_employee_ids(detections, zones, known_ids: Set[int]) -> Set[int]:
    """Ajoute aux identifiants connus les pistes vues en zone employe."""
    identifiers = set(known_ids)
    staff_zones = employee_zones(zones)
    if not staff_zones:
        return identifiers
    for detection in detections:
        if detection.track_id in identifiers:
            continue
        x, y = detection.foot_point
        if any(_contains(zone, x, y) for zone in staff_zones):
            identifiers.add(detection.track_id)
    return identifiers


def split_detections(detections, employee_ids: Set[int]) -> Tuple[List, List]:
    """Retourne ``(employes, clients)`` en preservant l'ordre des detections."""
    staff = [det for det in detections if det.track_id in employee_ids]
    customers = [det for det in detections if det.track_id not in employee_ids]
    return staff, customers


def employee_engagement_summary(
    scores: Dict[int, object], zone_counts: Dict[str, int] | None = None
) -> Dict[str, object]:
    """Compteur employe et score DST moyen, pour la fenetre de dashboard."""
    usable = [score for score in scores.values() if score is not None]
    mean_score = (
        round(float(sum(score.final_score for score in usable) / len(usable)), 4)
        if usable else None
    )
    return {
        "n_tracks": int(len(scores)),
        "mean_score": mean_score,
        "zone_counts": dict(zone_counts or {}),
    }
