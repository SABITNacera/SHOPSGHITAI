"""Tests des mesures Re-ID sur paires annotees (MS5)."""

from __future__ import annotations

import numpy as np
import pytest

from shopsight.reid_metrics import (
    MIN_PAIRS,
    evaluate_pairs,
    precision_recall,
    rank1_and_map,
    validate_pairs,
)


def _descriptors(groups: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {track_id: vector for track_id, vector in groups.items()}


def test_validate_pairs_normalizes_order_and_deduplicates() -> None:
    descriptors = {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}
    rows = [
        {"track_a": 2, "track_b": 1, "label": 1},
        {"track_a": 1, "track_b": 2, "label": 1},
    ]

    pairs = validate_pairs(rows, descriptors)

    assert pairs == [(1, 2, 1)]


def test_validate_pairs_rejects_invalid_rows() -> None:
    descriptors = {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}

    with pytest.raises(ValueError):
        validate_pairs([{"track_a": 1, "track_b": 1, "label": 1}], descriptors)
    with pytest.raises(ValueError):
        validate_pairs([{"track_a": 1, "track_b": 2, "label": 2}], descriptors)
    with pytest.raises(ValueError):
        validate_pairs([{"track_a": 1, "track_b": 3, "label": 1}], descriptors)
    with pytest.raises(ValueError):
        validate_pairs(
            [
                {"track_a": 1, "track_b": 2, "label": 1},
                {"track_a": 1, "track_b": 2, "label": 0},
            ],
            descriptors,
        )


def test_rank1_and_map_rewards_positive_first() -> None:
    pairs = [(1, 2, 1), (1, 3, 0)]
    similarities = np.array([0.9, 0.2])

    rank1, mean_ap = rank1_and_map(pairs, similarities)

    assert rank1 == pytest.approx(1.0)
    assert mean_ap == pytest.approx(1.0)


def test_rank1_and_map_penalizes_positive_second() -> None:
    # Les paires sont non ordonnees : l'ancre 1 classe le positif en second,
    # l'ancre 3 n'a qu'un partenaire positif. La moyenne porte sur les deux.
    pairs = [(1, 2, 0), (1, 3, 1)]
    similarities = np.array([0.9, 0.2])

    rank1, mean_ap = rank1_and_map(pairs, similarities)

    assert rank1 == pytest.approx(0.5)
    assert mean_ap == pytest.approx(0.75)


def test_rank1_and_map_without_positive_is_undefined() -> None:
    assert rank1_and_map([(1, 2, 0)], np.array([0.1])) == (None, None)


def test_precision_recall_confusion() -> None:
    pairs = [(1, 2, 1), (1, 3, 0), (1, 4, 1), (1, 5, 0)]
    similarities = np.array([0.9, 0.8, 0.2, 0.1])

    precision, recall, confusion = precision_recall(pairs, similarities, 0.75)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert confusion == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 1,
    }


def test_precision_recall_without_prediction_is_null() -> None:
    pairs = [(1, 2, 1)]
    precision, recall, _ = precision_recall(pairs, np.array([0.1]), 0.75)

    assert precision is None
    assert recall == pytest.approx(0.0)


def _separable_pairs() -> tuple[list[tuple[int, int, int]], dict[int, np.ndarray]]:
    descriptors: dict[int, np.ndarray] = {}
    for track_id in range(1, 9):
        descriptors[track_id] = np.array([1.0, 0.0])
    for track_id in range(9, 17):
        descriptors[track_id] = np.array([0.0, 1.0])

    pairs: list[tuple[int, int, int]] = []
    for left in range(1, 17):
        for right in range(left + 1, 17):
            same_group = (left <= 8) == (right <= 8)
            pairs.append((left, right, 1 if same_group else 0))
    return pairs, descriptors


def test_evaluate_pairs_without_enough_pairs_is_pending() -> None:
    descriptors = {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}
    report = evaluate_pairs([(1, 2, 0)], descriptors)

    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert report["pair_count"] == 1
    assert str(MIN_PAIRS) in report["reason"]


def test_evaluate_pairs_requires_both_classes() -> None:
    descriptors = {track_id: np.array([1.0, 0.0]) for track_id in range(1, 17)}
    pairs = [(left, right, 1) for left in range(1, 17) for right in range(left + 1, 17)]

    report = evaluate_pairs(pairs, descriptors)

    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert report["negative_pairs"] == 0


def test_evaluate_pairs_separable_set_passes() -> None:
    pairs, descriptors = _separable_pairs()

    report = evaluate_pairs(pairs, descriptors, threshold=0.75)

    assert report["pair_count"] >= MIN_PAIRS
    assert report["status"] == "PASS"
    metrics = report["metrics"]
    assert metrics is not None
    assert metrics["rank1"] == pytest.approx(1.0)
    assert metrics["map"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_evaluate_pairs_indistinguishable_set_fails() -> None:
    pairs, _ = _separable_pairs()
    descriptors = {track_id: np.array([1.0, 0.0]) for track_id in range(1, 17)}

    report = evaluate_pairs(pairs, descriptors, threshold=0.75)

    assert report["status"] == "FAIL"
    metrics = report["metrics"]
    assert metrics is not None
    assert metrics["precision"] < 0.90
    assert metrics["recall"] == pytest.approx(1.0)
    assert report["gate"]["passed"] is False
