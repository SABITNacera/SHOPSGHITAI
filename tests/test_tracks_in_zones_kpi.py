"""TDD — KPI « Tracks observés dans au moins une zone » (calcul dédié).

L'ancien KPI « Tracks detected in the areas » et sa fonction restent intacts
(D-31) : le premier test verrouille explicitement cette compatibilité.
"""

from __future__ import annotations

import pandas as pd

from shopsight.dashboard.data import (
    TRACKS_IN_ZONES_LABEL,
    TRACKS_OBSERVED_IN_ZONE_LABEL,
    tracks_in_zones,
    tracks_observed_in_zone,
)


def test_historical_kpi_remains_unchanged() -> None:
    assert TRACKS_IN_ZONES_LABEL == "Tracks detected in the areas"
    observations = pd.DataFrame({"track_uid": [7, 8]})

    assert tracks_in_zones(observations) == 2
    assert tracks_in_zones(pd.DataFrame()) is None


def test_new_kpi_label_is_the_requested_french_name() -> None:
    assert TRACKS_OBSERVED_IN_ZONE_LABEL == "Tracks observés dans au moins une zone"


def test_track_in_several_valid_zones_is_counted_once() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional", "functional", "commercial"],
            "zone_id": [0, 1, 0],
            "zone_name": ["caisse", "centre", "point_de_vente"],
            "track_uid": [7, 7, 7],
        }
    )

    assert tracks_observed_in_zone(observations) == 1


def test_track_without_valid_zone_is_not_counted() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional", None, "commercial"],
            "zone_id": [0, None, None],
            "zone_name": ["caisse", None, None],
            "track_uid": [7, 8, 9],
        }
    )

    assert tracks_observed_in_zone(observations) == 1


def test_repeated_observations_do_not_create_duplicates() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional"] * 4,
            "zone_id": [0] * 4,
            "zone_name": ["caisse"] * 4,
            "track_uid": [3, 3, 3, 3],
        }
    )

    assert tracks_observed_in_zone(observations) == 1


def test_zone_id_zero_is_a_valid_zone() -> None:
    observations = pd.DataFrame(
        {"layer": ["functional"], "zone_id": [0], "track_uid": [3]}
    )

    assert tracks_observed_in_zone(observations) == 1


def test_empty_file_returns_zero() -> None:
    frame = pd.DataFrame(columns=["layer", "zone_id", "zone_name", "track_uid"])

    assert tracks_observed_in_zone(frame) == 0


def test_missing_or_invalid_data_is_explicit() -> None:
    assert tracks_observed_in_zone(pd.DataFrame()) is None
    assert tracks_observed_in_zone(pd.DataFrame({"track_id": [1, 2]})) is None
    assert tracks_observed_in_zone(
        pd.DataFrame(
            {
                "layer": ["functional"],
                "zone_id": [0],
                "zone_name": ["caisse"],
                "track_uid": [None],
            }
        )
    ) is None


def test_older_runs_fall_back_to_zone_name() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional", "functional"],
            "zone_name": ["caisse", None],
            "track_uid": [4, 5],
        }
    )

    assert tracks_observed_in_zone(observations) == 1


def test_employee_tracks_are_excluded() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional", "functional"],
            "zone_id": [0, 0],
            "track_uid": [10, 11],
            "is_employee": [False, True],
        }
    )

    assert tracks_observed_in_zone(observations) == 1
