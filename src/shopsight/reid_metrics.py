"""Mesures Re-ID sur paires annotees same-camera (MS5).

Deux familles de mesures, explicitement separees :

- **classement** : Rank-1 et mAP sur les paires annotees, en traitant chaque
  track comme une requete et ses partenaires annotes comme le catalogue. Les
  paires non annotees ne sont ni positives ni negatives : elles sont ignorees.
- **classification** : precision et rappel au seuil de similarite, sur les
  seules paires annotees.

Sans fichier de paires (au moins 100, avec positifs et negatifs), aucun score
n'est produit : ``metrics = None`` et statut ``PENDING``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from shopsight.perception.reid import cosine_similarity

MIN_PAIRS = 100


def validate_pairs(
    rows: list[dict[str, Any]],
    descriptors: dict[int, np.ndarray],
) -> list[tuple[int, int, int]]:
    """Valide et normalise les paires ; leve ``ValueError`` si invalides.

    Chaque paire est non ordonnee. Un label doit valoir 0 ou 1. Un track
    reference doit exister dans ``descriptors``. Une paire repetee avec un
    label contradictoire est rejetee.
    """
    normalized: dict[tuple[int, int], int] = {}
    for row in rows:
        try:
            left = int(row["track_a"])
            right = int(row["track_b"])
            label = int(row["label"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"paire invalide : {row}") from error
        if left == right:
            raise ValueError(f"paire identite interdite : {left}")
        if label not in (0, 1):
            raise ValueError(f"label invalide pour ({left}, {right}) : {label}")
        for track_id in (left, right):
            if track_id not in descriptors:
                raise ValueError(f"track absent du run : {track_id}")
        key = (min(left, right), max(left, right))
        if key in normalized and normalized[key] != label:
            raise ValueError(f"labels contradictoires pour la paire {key}")
        normalized[key] = label

    pairs = [(left, right, label) for (left, right), label in sorted(normalized.items())]
    return pairs


def pair_similarities(
    pairs: list[tuple[int, int, int]],
    descriptors: dict[int, np.ndarray],
) -> np.ndarray:
    """Similarite cosinus de chaque paire, dans l'ordre fourni."""
    return np.array(
        [cosine_similarity(descriptors[left], descriptors[right]) for left, right, _ in pairs],
        dtype=np.float64,
    )


def rank1_and_map(
    pairs: list[tuple[int, int, int]],
    similarities: np.ndarray,
) -> tuple[float | None, float | None]:
    """Rank-1 et mAP moyens sur les tracks ayant au moins un positif annote."""
    adjacency: dict[int, dict[int, int]] = {}
    similarity_by_pair: dict[tuple[int, int], float] = {}
    for (left, right, label), similarity in zip(pairs, similarities, strict=True):
        adjacency.setdefault(left, {})[right] = int(label)
        adjacency.setdefault(right, {})[left] = int(label)
        similarity_by_pair[(min(left, right), max(left, right))] = float(similarity)

    rank1_scores: list[float] = []
    average_precisions: list[float] = []
    for anchor in sorted(adjacency):
        partners = adjacency[anchor]
        positives = sum(1 for label in partners.values() if label == 1)
        if positives == 0:
            continue
        ranked = sorted(
            partners.items(),
            key=lambda item: (
                -similarity_by_pair[(min(anchor, item[0]), max(anchor, item[0]))],
                item[0],
            ),
        )
        labels = [label for _, label in ranked]
        rank1_scores.append(1.0 if labels[0] == 1 else 0.0)
        hits = 0
        precision_sum = 0.0
        for position, label in enumerate(labels, start=1):
            if label == 1:
                hits += 1
                precision_sum += hits / position
        average_precisions.append(precision_sum / positives)

    if not rank1_scores:
        return None, None
    return (
        round(float(np.mean(rank1_scores)), 6),
        round(float(np.mean(average_precisions)), 6),
    )


def precision_recall(
    pairs: list[tuple[int, int, int]],
    similarities: np.ndarray,
    threshold: float,
) -> tuple[float | None, float | None, dict[str, int]]:
    """Precision et rappel au seuil, avec le detail de la matrice de confusion."""
    predicted = similarities >= threshold
    truth = np.array([label == 1 for _, _, label in pairs], dtype=bool)
    true_positive = int(np.sum(predicted & truth))
    false_positive = int(np.sum(predicted & ~truth))
    false_negative = int(np.sum(~predicted & truth))
    true_negative = int(np.sum(~predicted & ~truth))
    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) > 0
        else None
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) > 0
        else None
    )
    return (
        None if precision is None else round(float(precision), 6),
        None if recall is None else round(float(recall), 6),
        {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
    )


def evaluate_pairs(
    pairs: list[tuple[int, int, int]],
    descriptors: dict[int, np.ndarray],
    *,
    threshold: float = 0.75,
    min_pairs: int = MIN_PAIRS,
) -> dict[str, Any]:
    """Rapport complet, ou ``PENDING`` si le jeu de paires est insuffisant."""
    n_pairs = len(pairs)
    n_positive = sum(1 for _, _, label in pairs if label == 1)
    n_negative = n_pairs - n_positive
    report: dict[str, Any] = {
        "pair_count": n_pairs,
        "positive_pairs": n_positive,
        "negative_pairs": n_negative,
        "minimum_pairs": min_pairs,
        "threshold": threshold,
        "metrics": None,
        "status": "PENDING",
    }
    if n_pairs < min_pairs:
        report["reason"] = (
            f"jeu insuffisant : {n_pairs} paires annotees < {min_pairs} requises ; "
            "aucun score n'est revendique"
        )
        return report
    if n_positive == 0 or n_negative == 0:
        report["reason"] = (
            "jeu de paires incomplet : il faut au moins un positif et un negatif "
            "pour mesurer precision et rappel"
        )
        return report

    similarities = pair_similarities(pairs, descriptors)
    rank1, mean_ap = rank1_and_map(pairs, similarities)
    precision, recall, confusion = precision_recall(pairs, similarities, threshold)
    report["metrics"] = {
        "rank1": rank1,
        "map": mean_ap,
        "precision": precision,
        "recall": recall,
        "confusion": confusion,
        "mean_similarity_positive": round(
            float(np.mean(similarities[[label == 1 for _, _, label in pairs]])), 6
        ),
        "mean_similarity_negative": round(
            float(np.mean(similarities[[label == 0 for _, _, label in pairs]])), 6
        ),
    }
    report["gate"] = {
        "precision_min": 0.90,
        "recall_min": 0.60,
        "passed": (
            precision is not None
            and recall is not None
            and precision >= 0.90
            and recall >= 0.60
        ),
    }
    report["status"] = "PASS" if report["gate"]["passed"] else "FAIL"
    return report
