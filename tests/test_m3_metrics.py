"""Tests des mesures M3 : invariants, accord et calibration conditionnelle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shopsight.m3_metrics import (
    REQUIRED_COLUMNS,
    bootstrap_metric_ci,
    brier_score,
    calibration_report,
    check_invariants,
    cohen_kappa,
    evaluate_observations,
    grouped_fold_metrics,
    kappa_confidence_interval,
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


def test_cohen_kappa_perfect_and_disagreement() -> None:
    labels_a = {"o1": 1, "o2": 0, "o3": 1, "o4": 0}
    perfect = cohen_kappa(labels_a, labels_a)
    assert perfect["kappa"] == pytest.approx(1.0)
    assert perfect["n_disagreements"] == 0

    labels_b = {"o1": 1, "o2": 0, "o3": 0, "o4": 0}
    report = cohen_kappa(labels_a, labels_b)
    assert report["n_common"] == 4
    assert report["n_disagreements"] == 1
    assert report["observed_agreement"] == pytest.approx(0.75)
    assert report["kappa"] == pytest.approx(0.5)


def test_cohen_kappa_is_undefined_when_both_sets_are_constant() -> None:
    report = cohen_kappa({"o1": 1, "o2": 1}, {"o1": 1, "o2": 1})
    assert report["kappa"] is None
    assert "constants" in report["reason"]


def test_cohen_kappa_rejects_invalid_label() -> None:
    with pytest.raises(ValueError, match="invalide"):
        cohen_kappa({"o1": 2}, {"o1": 1})


def test_kappa_confidence_interval_is_deterministic_and_clustered() -> None:
    labels_a = {f"o{index}": index % 2 for index in range(20)}
    labels_b = {
        f"o{index}": (index + (1 if index % 5 == 0 else 0)) % 2 for index in range(20)
    }
    groups = {f"o{index}": index % 4 for index in range(20)}
    first = kappa_confidence_interval(
        labels_a, labels_b, groups=groups, n_bootstrap=200, seed=7
    )
    second = kappa_confidence_interval(
        labels_a, labels_b, groups=groups, n_bootstrap=200, seed=7
    )
    assert first == second
    assert first["method"] == "cluster_bootstrap"
    assert first["interval"] is not None
    assert -1.0 <= first["interval"][0] <= first["interval"][1] <= 1.0
    with pytest.raises(ValueError):
        kappa_confidence_interval(labels_a, labels_b, n_bootstrap=0)


def test_bootstrap_metric_ci_rejects_size_mismatch() -> None:
    with pytest.raises(ValueError, match="tailles"):
        bootstrap_metric_ci(np.array([0.1]), np.array([1]), np.array([1, 2]))


def test_grouped_fold_metrics_keeps_groups_together() -> None:
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    groups = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    report = grouped_fold_metrics(scores, scores, labels, groups, n_splits=2, seed=0)
    assert report["summary"] is not None
    assert report["summary"]["auc_dst"]["mean"] == pytest.approx(1.0)
    assert report["summary"]["brier_dst"]["mean"] == pytest.approx(0.075)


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


def test_calibration_reports_cluster_bootstrap_intervals() -> None:
    labels = {"o1": 1, "o2": 0, "o3": 1, "o4": 0, "o5": 1}
    report = calibration_report(_frame(), labels, min_labels=5, n_bootstrap=100, seed=0)
    intervals = report["confidence_intervals"]
    assert intervals["method"] == "cluster_bootstrap"
    assert intervals["group"] == "track_uid"
    assert intervals["n_bootstrap"] == 100
    for name in ("auc_dst", "brier_dst", "auc_weighted", "brier_weighted"):
        interval = intervals[name]
        assert interval is not None
        assert interval[0] <= interval[1]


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
