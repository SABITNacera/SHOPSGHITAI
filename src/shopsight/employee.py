"""Classification heuristique du personnel par zone designee.

Une zone porte ``employee_zone: true`` lorsqu'elle est reservee aux employes
(ex. ``caisse``). Des qu'une piste y est observee, **toute la piste** est
classee employe : cela evite qu'un meme identifiant change de population d'une
frame a l'autre. Cette regle est une heuristique de zone, pas une reconnaissance
de personne : un client qui traverse la caisse peut etre classe employe. Aucune
justesse d'identite n'est revendiquee faute de verite terrain annotee.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from shopsight.spatial import Observation
from shopsight.zones import LAYERS, ZoneSet

#: Regle appliquee, reportee dans le manifeste pour tracabilite.
EMPLOYEE_RULE = (
    "zone employee_zone=true ; une observation confirme dans cette zone classe "
    "la piste entiere comme employe (heuristique, pas une identification)"
)

EMPLOYEE_TRACK_COLUMNS = [
    "employee_zone_layer",
    "employee_zone_id",
    "employee_zone_name",
    "track_uid",
    "n_observations",
    "dwell_s",
    "mean_weighted_score",
    "mean_belief_e",
    "mean_uncertainty",
    "decision",
]


def employee_zones(zone_set: ZoneSet) -> list:
    """Zones declarees pour le personnel, toutes couches confondues."""
    return [zone for zone in zone_set.zones if zone.employee_zone]


def employee_zone_refs(zone_set: ZoneSet) -> dict[tuple[str, int], str]:
    """Index ``(layer, zone_id) -> nom`` des zones employes."""
    return {(zone.layer, zone.zone_id): zone.name for zone in employee_zones(zone_set)}


def employee_track_ids(
    observations: Iterable[Observation], zone_set: ZoneSet
) -> set[int]:
    """Identifiants des pistes ayant au moins une observation en zone employe."""
    refs = employee_zone_refs(zone_set)
    if not refs:
        return set()
    identifiers: set[int] = set()
    for observation in observations:
        for layer in LAYERS:
            zone_id = observation.zone_for(layer)
            if zone_id is not None and (layer, zone_id) in refs:
                identifiers.add(observation.track_id)
                break
    return identifiers


def employee_track_ids_from_frame(
    frame: pd.DataFrame, refs: dict[tuple[str, int], str]
) -> set[int]:
    """Variante sur une table d'observations deja chargee."""
    required = {"layer", "zone_id", "track_uid"}
    if frame.empty or not refs or not required <= set(frame.columns):
        return set()
    identifiers: set[int] = set()
    for layer, zone_id, track_uid in zip(
        frame["layer"], frame["zone_id"], frame["track_uid"], strict=True
    ):
        if pd.isna(track_uid) or pd.isna(zone_id):
            continue
        if (str(layer), int(zone_id)) in refs:
            identifiers.add(int(track_uid))
    return identifiers


def customer_frame(
    frame: pd.DataFrame, identifiers: set[int], column: str = "track_uid"
) -> pd.DataFrame:
    """Retire les pistes employes d'une table, sans la modifier sur place."""
    if not identifiers or column not in frame.columns:
        return frame.copy()
    return frame[~frame[column].isin(identifiers)].copy()


def employee_summary(
    observations: pd.DataFrame,
    refs: dict[tuple[str, int], str],
    identifiers: set[int],
) -> pd.DataFrame:
    """Une ligne par ``(zone employe, piste)`` avec son score d'engagement."""
    rows: list[dict[str, object]] = []
    required = {
        "layer", "zone_id", "zone_name", "track_uid",
        "dwell_s", "weighted_score", "dst_belief", "dst_uncertainty", "decision",
    }
    if observations.empty or not refs or not identifiers or not required <= set(observations.columns):
        return pd.DataFrame(columns=EMPLOYEE_TRACK_COLUMNS)

    restricted = observations[observations["track_uid"].isin(identifiers)]
    for (layer, zone_id), name in refs.items():
        zone_rows = restricted[
            (restricted["layer"] == layer) & (restricted["zone_id"] == zone_id)
        ]
        if zone_rows.empty:
            continue
        for track_uid, group in zone_rows.groupby("track_uid", sort=True):
            decision = str(group["decision"].value_counts().index[0])
            rows.append(
                {
                    "employee_zone_layer": layer,
                    "employee_zone_id": zone_id,
                    "employee_zone_name": name,
                    "track_uid": int(track_uid),
                    "n_observations": int(len(group)),
                    "dwell_s": round(float(group["dwell_s"].sum()), 3),
                    "mean_weighted_score": round(float(group["weighted_score"].mean()), 6),
                    "mean_belief_e": round(float(group["dst_belief"].mean()), 6),
                    "mean_uncertainty": round(float(group["dst_uncertainty"].mean()), 6),
                    "decision": decision,
                }
            )
    return pd.DataFrame(rows, columns=EMPLOYEE_TRACK_COLUMNS)
