"""Tests des mesures M3 : invariants, accord et calibration conditionnelle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shopsight.m3_metrics import (
    REQUIRED_COLUMNS,
    brier_score,
    calibration_report,
    check_invariants,
    evaluate_observations,
    roc_auc,
    summarize_observations,
    validate_labels,
)


def _row(
    observation_id: str,
    *,
    belief: float,
    uncertainty: float,
    weighted: float,
    decision: str,
    weighted_decision: str,
    agreement: str,
    conflict: float = 0.10,
) -> dict[str, object]:
    return {
        "observation_id": observation_id,
        "layer": "functional",
        "zone_id": 0,
        "zone_name": "zone",
        "track_uid": int(observation_id[-1]),
        "visit_id": f"V{observation_id[-1]}",
        "n_visits": 1,
        "revisits": 0,
        "dwell_s": 5.0,
        "mean_dist_norm": 0.2,
        "v_T": 0.5,
        "v_D": 0.8,
        "v_V": 0.0,
        "weighted_score": weighted,
        "weighted_decision": weighted_decision,
        "m_e": belief,
        "m_n": round(1.0 - belief - uncertainty, 10),
        "m_u": uncertainty,
        "dst_belief": belief,
        "dst_plausibility": round(belief + uncertainty, 10),
        "dst_uncertainty": uncertainty,
        "dst_conflict": conflict,
        "decision": decision,
        "agreement": agreement,
    }


def _frame() -> pd.DataFrame:
    rows = [
        _row("o1", belief=0.90, uncertainty=0.10, weighted=0.90, decision="E",
             weighted_decision="E", agreement="agree"),
        _row("o2", belief=0.10, uncertainty=0.10, weighted=0.10, decision="not_E",
             weighted_decision="not_E", agreement="agree"),
        _row("o3", belief=0.45, uncertainty=0.20, weighted=0.50, decision="undecided",
             weighted_decision="undecided", agreement="agree"),
        _row("o4", belief=0.45, uncertainty=0.20, weighted=0.90, decision="undecided",
             weighted_decision="E", agreement="partial"),
        _row("o5", belief=0.90, uncertainty=0.10, weighted=0.10, decision="E",
             weighted_decision="not_E", agreement="disagree"),
    ]
    return pd.DataFrame(rows, columns=sorted(REQUIRED_COLUMNS))


def test_validate_labels_accepts_and_deduplicates() -> None:
    rows = [
        {"observation_id": "o1", "label": 1},
        {"observation_id": "o2", "label": 0},
        {"observation_id": "o1", "label": 1},
    ]
    labels = validate_labels(rows, {"o1", "o2"})
    assert labels == {"o1": 1, "o2": 0}


@pytest.mark.parametrize(
    "rows",
    [
        [{"observation_id": "unknown", "label": 1}],
        [{"observation_id": "o1", "label": 2}],
        [{"observation_id": "", "label": 1}],
        [{"observation_id": "o1", "label": 1}, {"observation_id": "o1", "label": 0}],
        [{"observation_id": "o1"}],
    ],
)
def test_validate_labels_rejects_invalid_rows(rows) -> None:
    with pytest.raises(ValueError):
        validate_labels(rows, {"o1"})


def test_roc_auc_perfect_reversed_and_ties() -> None:
    labels = np.array([1, 1, 0, 0])
    assert roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == pytest.approx(1.0)
    assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == pytest.approx(0.0)
    assert roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == pytest.approx(0.5)


def test_roc_auc_is_undefined_with_one_class() -> None:
    assert roc_auc(np.array([0.1, 0.2]), np.array([1, 1])) is None


def test_brier_score_matches_manual_computation() -> None:
    probabilities = np.array([0.9, 0.2, 0.6])
    labels = np.array([1, 0, 1])
    expected = ((0.9 - 1) ** 2 + (0.2 - 0) ** 2 + (0.6 - 1) ** 2) / 3
    assert brier_score(probabilities, labels) == pytest.approx(expected)


def test_brier_rejects_out_of_range_probability() -> None:
    with pytest.raises(ValueError):
        brier_score(np.array([1.2]), np.array([1]))


def test_summarize_observations_counts_and_rates() -> None:
    summary = summarize_observations(_frame(), u_max=0.50)
    assert summary["n_observations"] == 5
    assert summary["dst_engaged"] == 2
    assert summary["dst_not_engaged"] == 1
    assert summary["dst_undecided"] == 2
    assert summary["engagement_rate"] == pytest.approx(2 / 3)
    assert summary["agree"] == 3
    assert summary["partial"] == 1
    assert summary["disagree"] == 1
    assert summary["agreement_rate"] == pytest.approx(0.6)
    assert summary["n_high_uncertainty"] == 0
    assert summary["indeterminacy_rate"] == 0.0
    assert summary["max_uncertainty"] == pytest.approx(0.20)


def test_summarize_empty_frame_is_explicit() -> None:
    summary = summarize_observations(pd.DataFrame(columns=sorted(REQUIRED_COLUMNS)), u_max=0.5)
    assert summary["n_observations"] == 0
    assert summary["agreement_rate"] == 0.0


def test_invariants_pass_on_consistent_frame() -> None:
    checks = check_invariants(_frame(), u_max=0.50)
    assert checks
    assert all(check["ok"] for check in checks), [c for c in checks if not c["ok"]]


def test_invariants_detect_engaged_above_u_max() -> None:
    frame = _frame()
    frame.loc[0, "dst_uncertainty"] = 0.80
    frame.loc[0, "m_u"] = 0.80
    frame.loc[0, "m_n"] = -0.70
    checks = {check["name"]: check for check in check_invariants(frame, u_max=0.50)}
    assert checks["no_engaged_above_u_max"]["ok"] is False


def test_invariants_detect_unnormalized_masses() -> None:
    frame = _frame()
    frame.loc[0, "m_e"] = float(frame.loc[0, "m_e"]) + 0.10
    checks = {check["name"]: check for check in check_invariants(frame, u_max=0.50)}
    assert checks["masses_normalized"]["ok"] is False


def test_invariants_detect_duplicate_ids() -> None:
    frame = _frame()
    frame.loc[1, "observation_id"] = frame.loc[0, "observation_id"]
    checks = {check["name"]: check for check in check_invariants(frame, u_max=0.50)}
    assert checks["observation_ids_unique"]["ok"] is False


def test_calibration_is_pending_without_labels() -> None:
    report = calibration_report(_frame(), None)
    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert "aucune etiquette" in report["reason"]


def test_calibration_is_pending_when_set_is_too_small() -> None:
    labels = {"o1": 1, "o2": 0, "o3": 1, "o4": 0, "o5": 1}
    report = calibration_report(_frame(), labels, min_labels=50)
    assert report["status"] == "PENDING"
    assert report["metrics"] is None


def test_calibration_is_pending_when_mono_class() -> None:
    labels = {f"o{index}": 1 for index in range(1, 6)}
    report = calibration_report(_frame(), labels, min_labels=5)
    assert report["status"] == "PENDING"
    assert report["metrics"] is None


def test_calibration_is_measured_with_enough_labels() -> None:
    labels = {"o1": 1, "o2": 0, "o3": 1, "o4": 0, "o5": 1}
    report = calibration_report(_frame(), labels, min_labels=5)
    assert report["status"] == "MEASURED"
    metrics = report["metrics"]
    assert 0.0 <= metrics["auc_dst"] <= 1.0
    assert 0.0 <= metrics["auc_weighted"] <= 1.0
    assert 0.0 <= metrics["brier_dst"] <= 1.0
    assert 0.0 <= metrics["brier_weighted"] <= 1.0


def test_calibration_rejects_unknown_observation_ids() -> None:
    with pytest.raises(ValueError, match="absentes"):
        calibration_report(_frame(), {"unknown": 1}, min_labels=1)


def test_evaluate_observations_reports_pass_with_pending_calibration() -> None:
    report = evaluate_observations(_frame(), None, u_max=0.50)
    assert report["status"] == "PASS"
    assert report["calibration"]["status"] == "PENDING"
    assert report["agreement"]["n_observations"] == 5


def test_evaluate_observations_reports_fail_on_invariant() -> None:
    frame = _frame()
    frame.loc[0, "dst_uncertainty"] = 0.80
    frame.loc[0, "m_u"] = 0.80
    frame.loc[0, "m_n"] = -0.70
    report = evaluate_observations(frame, None, u_max=0.50)
    assert report["status"] == "FAIL"
    assert report["checks_failed"] >= 1


def test_evaluate_observations_fails_on_empty_artifact() -> None:
    report = evaluate_observations(
        pd.DataFrame(columns=sorted(REQUIRED_COLUMNS)), None, u_max=0.50
    )
    assert report["status"] == "FAIL"
    assert report["n_observations"] == 0
