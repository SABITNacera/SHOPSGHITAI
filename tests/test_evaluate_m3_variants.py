"""Tests des metriques etiquetees des variantes M0 / M1 / M2."""

from __future__ import annotations

import pandas as pd
import pytest
from scripts.evaluate_m3_variants import (
    _label_report,
    _load_labels,
    _score,
    _variants,
)


def _frame() -> pd.DataFrame:
    rows = []
    for index in range(6):
        engaged = index % 2 == 0
        rows.append(
            {
                "layer": "commercial",
                "zone_id": 0,
                "track_id": index,
                "v_T": 0.95 if engaged else 0.05,
                "v_D": 0.90 if engaged else 0.10,
                "v_V": 0.0,
                "revisits": 0,
                "decision": "E" if engaged else "not_E",
                "mean_shelf_norm": 0.10 if engaged else 0.50,
                "mean_shelf_px": 20.0 if engaged else 100.0,
                "radius": 50.0,
            }
        )
    return pd.DataFrame(rows)


def _labels() -> dict[str, int]:
    return {f"commercial:0:{index}": 1 if index % 2 == 0 else 0 for index in range(6)}


def test_score_adds_observation_id_and_continuous_scores() -> None:
    scored = _score(_frame(), "M0", {})
    assert list(scored["observation_id"]) == [f"commercial:0:{index}" for index in range(6)]
    assert scored["observation_id"].is_unique
    for column in ("belief_e", "weighted_score", "conflict", "uncertainty"):
        assert column in scored.columns
        assert scored[column].between(0.0, 1.0).all()
    assert list(scored["stored_decision"]) == ["E", "not_E", "E", "not_E", "E", "not_E"]


def test_label_report_measures_auc_and_grouped_folds() -> None:
    scored = _score(_frame(), "M0", {})
    # Deux observations par piste : les folds groupes restent exploitables.
    scored["track_id"] = [0, 0, 1, 1, 2, 2]
    report = _label_report(
        scored, _labels(), min_labels=4, n_bootstrap=100, seed=0
    )
    assert report["status"] == "MEASURED"
    assert report["n_matched"] == 6
    assert report["n_positive"] == 3 and report["n_negative"] == 3
    assert report["metrics"]["auc_dst"] == pytest.approx(1.0)
    assert report["confidence_intervals"]["method"] == "cluster_bootstrap"
    assert report["grouped_folds"]["summary"] is not None


def test_label_report_is_pending_without_labels_or_below_minimum() -> None:
    scored = _score(_frame(), "M0", {})
    assert _label_report(scored, None, min_labels=4, n_bootstrap=10, seed=0)["status"] == (
        "PENDING"
    )
    labels = {"commercial:0:0": 1, "commercial:0:1": 0}
    report = _label_report(scored, labels, min_labels=4, n_bootstrap=10, seed=0)
    assert report["status"] == "PENDING"
    assert report["n_matched"] == 2


def test_variants_expose_per_row_scores_for_every_variant() -> None:
    summaries, row_frames = _variants(
        _frame(),
        run_id="run",
        dref={"median": 0.2},
        labels=_labels(),
        min_labels=4,
        n_bootstrap=50,
        seed=0,
    )
    # M0 + 3 M1_radius + 1 M1_dref + 9 M2.
    assert len(summaries) == 14
    assert len(row_frames) == 14
    assert all(len(frame) == 6 for frame in row_frames)
    assert summaries[0]["model"] == "M0"
    assert summaries[0]["label_status"] == "MEASURED"
    assert summaries[0]["auc_dst"] == pytest.approx(1.0)
    assert "auc_dst_ci_low" in summaries[0]
    assert "folds_auc_dst_mean" in summaries[0]
    combined = pd.concat(row_frames, ignore_index=True)
    assert combined["model"].nunique() == 4
    assert combined["observation_id"].nunique() == 6


def test_load_labels_skips_empty_rows_and_rejects_invalid_values(tmp_path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text(
        "observation_id,label\ncommercial:0:0,1\ncommercial:0:1,\ncommercial:0:2,0\n",
        encoding="utf-8",
    )
    assert _load_labels(path) == {"commercial:0:0": 1, "commercial:0:2": 0}

    invalid = tmp_path / "invalid.csv"
    invalid.write_text("observation_id,label\ncommercial:0:0,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalide"):
        _load_labels(invalid)

    contradictions = tmp_path / "contradictions.csv"
    contradictions.write_text(
        "observation_id,label\ncommercial:0:0,1\ncommercial:0:0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contradictoires"):
        _load_labels(contradictions)


def test_load_labels_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("observation_id,label\ncommercial:0:0,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="aucune"):
        _load_labels(path)


def test_variants_reject_unknown_model() -> None:
    with pytest.raises(ValueError, match="inconnu"):
        _score(_frame(), "M9", {})
