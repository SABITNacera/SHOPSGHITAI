"""Mesures M3 : accord score pondere / DST et calibration conditionnelle.

MS6 compare deux lectures construites sur les **memes** evidences :

- **score pondere** : reference additive, decision tri-etat dediee ;
- **Dempster-Shafer** : ``Bel(E)``, ``Pl(E)``, ignorance ``U``, conflit ``K``.

Sans etiquette ``observation_id,label``, seuls l'accord et l'indeterminacy sont
mesures. AUC et Brier restent alors ``None`` et la calibration est ``PENDING`` :
aucun score n'est invente. Avec un jeu suffisant (au moins 50 observations, les
deux classes), le rapport fournit AUC et Brier pour les deux lectures, avec des
IC95 par bootstrap **par piste**. L'accord entre deux annotateurs est mesure
separement par le kappa de Cohen et son IC95. Aucune porte de qualite n'est
definie par MS6 : le rapport mesure, il ne certifie pas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from shopsight.fusion import AGREEMENTS, OBSERVATION_DECISIONS

TOL = 1e-6
MIN_LABELS = 50

REQUIRED_COLUMNS = {
    "observation_id",
    "layer",
    "zone_id",
    "track_uid",
    "visit_id",
    "v_T",
    "v_D",
    "v_V",
    "weighted_score",
    "weighted_decision",
    "m_e",
    "m_n",
    "m_u",
    "dst_belief",
    "dst_plausibility",
    "dst_uncertainty",
    "dst_conflict",
    "decision",
    "agreement",
}
NUMERIC_COLUMNS = [
    "weighted_score",
    "m_e",
    "m_n",
    "m_u",
    "dst_belief",
    "dst_plausibility",
    "dst_uncertainty",
    "dst_conflict",
]


def validate_labels(
    rows: list[dict[str, Any]],
    observation_ids: set[str],
) -> dict[str, int]:
    """Valide ``observation_id,label`` et retourne un dictionnaire trie.

    ``label = 1`` signifie « engage », ``0`` « non engage ». Un identifiant
    inconnu, un label hors ``{0, 1}`` ou deux labels contradictoires pour la
    meme observation levent ``ValueError``.
    """
    normalized: dict[str, int] = {}
    for row in rows:
        try:
            observation_id = str(row["observation_id"]).strip()
            label = int(row["label"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"etiquette invalide : {row}") from error
        if not observation_id:
            raise ValueError("observation_id vide")
        if label not in (0, 1):
            raise ValueError(f"label invalide pour {observation_id} : {label}")
        if observation_id not in observation_ids:
            raise ValueError(f"observation absente du run : {observation_id}")
        if observation_id in normalized and normalized[observation_id] != label:
            raise ValueError(f"labels contradictoires pour {observation_id}")
        normalized[observation_id] = label
    return dict(sorted(normalized.items()))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """AUC ROC par Mann-Whitney, avec rangs moyens pour les ex aequo.

    Retourne ``None`` si une seule classe est presente : l'AUC n'est alors pas
    definie, et aucune valeur par defaut n'est inventee.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    if scores.size != labels.size:
        raise ValueError("scores et labels de tailles differentes")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < scores.size:
        end = start
        while end + 1 < scores.size and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        # Rang moyen 1-based du bloc d'ex aequo.
        ranks[order[start : end + 1]] = (start + end + 2) / 2.0
        start = end + 1

    rank_sum = float(ranks[positive].sum())
    auc = (rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)
    return float(auc)


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Brier score moyen ``mean((p - y)^2)`` ; les probabilites doivent etre dans [0,1]."""
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    if probabilities.size != labels.size:
        raise ValueError("probabilites et labels de tailles differentes")
    if probabilities.size == 0:
        raise ValueError("le Brier score exige au moins une observation")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilites hors de [0, 1]")
    return float(np.mean((probabilities - labels.astype(np.float64)) ** 2))


def cohen_kappa(labels_a: dict[str, int], labels_b: dict[str, int]) -> dict[str, Any]:
    """Kappa de Cohen entre deux jeux d'etiquettes, sur leur intersection.

    ``kappa = (Po - Pe) / (1 - Pe)``. Le calcul est refuse si ``Pe = 1``
    (les deux jeux sont constants et identiques) : le kappa n'est alors pas
    defini, et aucune valeur par defaut n'est inventee.
    """
    for name, labels in (("A", labels_a), ("B", labels_b)):
        for observation_id, value in labels.items():
            try:
                normalized = int(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"label {name} invalide pour {observation_id} : {value}"
                ) from error
            if normalized not in (0, 1):
                raise ValueError(f"label {name} invalide pour {observation_id} : {value}")

    common = sorted(set(labels_a) & set(labels_b))
    report: dict[str, Any] = {
        "n_common": len(common),
        "n_only_a": len(set(labels_a) - set(labels_b)),
        "n_only_b": len(set(labels_b) - set(labels_a)),
        "observed_agreement": None,
        "expected_agreement": None,
        "kappa": None,
        "reason": None,
    }
    if not common:
        report["reason"] = "aucune observation commune"
        return report

    values_a = np.array([int(labels_a[key]) for key in common], dtype=np.int64)
    values_b = np.array([int(labels_b[key]) for key in common], dtype=np.int64)
    observed = float(np.mean(values_a == values_b))
    positive_a = float(np.mean(values_a == 1))
    positive_b = float(np.mean(values_b == 1))
    expected = positive_a * positive_b + (1.0 - positive_a) * (1.0 - positive_b)
    report["observed_agreement"] = round(observed, 6)
    report["expected_agreement"] = round(expected, 6)
    report["n_disagreements"] = int((values_a != values_b).sum())
    if abs(1.0 - expected) <= TOL:
        report["reason"] = "accord attendu = 1 : les deux jeux sont constants et identiques"
        return report
    report["kappa"] = round((observed - expected) / (1.0 - expected), 6)
    return report


def kappa_confidence_interval(
    labels_a: dict[str, int],
    labels_b: dict[str, int],
    *,
    groups: dict[str, Any] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """IC95 du kappa de Cohen par bootstrap, sur les observations communes.

    Si ``groups`` est fourni (par exemple ``observation_id -> track_uid``), les
    grappes sont tirees avec remise : les observations d'une meme piste ne sont
    pas independantes. Sinon les observations sont tirees seules. Les tirages ou
    ``Pe = 1`` sont ignores ; si aucun tirage valide ne reste, l'intervalle est
    ``None`` et la raison est explicite.
    """
    point = cohen_kappa(labels_a, labels_b)
    report: dict[str, Any] = {
        "kappa": point["kappa"],
        "interval": None,
        "n_common": point["n_common"],
        "n_valid": 0,
        "method": None,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "reason": None,
    }
    if point["kappa"] is None:
        report["reason"] = point["reason"] or "kappa non defini"
        return report
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap doit etre strictement positif")

    common = sorted(set(labels_a) & set(labels_b))
    values_a = np.array([int(labels_a[key]) for key in common], dtype=np.int64)
    values_b = np.array([int(labels_b[key]) for key in common], dtype=np.int64)
    if groups is None:
        group_values = np.array(common)
        report["method"] = "observation_bootstrap"
    else:
        group_values = np.array([groups.get(key, key) for key in common])
        report["method"] = "cluster_bootstrap"

    unique_groups = np.unique(group_values)
    indices = {group: np.flatnonzero(group_values == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    kappa_values: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_groups, size=unique_groups.size, replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        sampled_a = values_a[selected]
        sampled_b = values_b[selected]
        observed = float(np.mean(sampled_a == sampled_b))
        positive_a = float(np.mean(sampled_a == 1))
        positive_b = float(np.mean(sampled_b == 1))
        expected = positive_a * positive_b + (1.0 - positive_a) * (1.0 - positive_b)
        if abs(1.0 - expected) <= TOL:
            continue
        kappa_values.append((observed - expected) / (1.0 - expected))

    report["n_valid"] = len(kappa_values)
    report["interval"] = _percentile_interval(kappa_values)
    if report["interval"] is None:
        report["reason"] = "aucun reechantillonnage valide : kappa non defini sur tous les tirages"
    return report


def _percentile_interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    return [
        round(float(np.percentile(values, 2.5)), 6),
        round(float(np.percentile(values, 97.5)), 6),
    ]


def bootstrap_metric_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """IC95 de l'AUC et du Brier par bootstrap **par grappe** (``groups``).

    Les observations d'une meme piste ne sont pas independantes : reechantillonner
    les lignes seules sous-estimerait la variance. Chaque grappe est tiree avec
    remise, puis toutes ses observations sont reprises. Les tirages mono-classe
    sont ignores ; si aucun tirage valide ne reste, l'intervalle est ``None``.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    groups = np.asarray(groups).ravel()
    if not (scores.size == labels.size == groups.size):
        raise ValueError("scores, labels et groupes de tailles differentes")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap doit etre strictement positif")
    if scores.size == 0:
        return {
            "auc": None,
            "brier": None,
            "n_valid": 0,
            "method": "cluster_bootstrap",
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        }

    unique_groups = np.unique(groups)
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    auc_values: list[float] = []
    brier_values: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_groups, size=unique_groups.size, replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        truth = labels[selected]
        if np.unique(truth).size < 2:
            continue
        auc = roc_auc(scores[selected], truth)
        if auc is not None:
            auc_values.append(float(auc))
        brier_values.append(brier_score(scores[selected], truth))

    return {
        "auc": _percentile_interval(auc_values),
        "brier": _percentile_interval(brier_values),
        "n_valid": len(brier_values),
        "method": "cluster_bootstrap",
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def grouped_fold_metrics(
    scores_dst: np.ndarray,
    scores_weighted: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """AUC/Brier par fold, avec les plis **groupes par piste**.

    Les groupes sont melanges de facon deterministe puis repartis en round-robin.
    Un fold mono-classe est ignore. Le resume donne moyenne et ecart-type des
    folds valides : c'est une mesure de dispersion, pas une validation externe.
    """
    scores_dst = np.asarray(scores_dst, dtype=np.float64).ravel()
    scores_weighted = np.asarray(scores_weighted, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    groups = np.asarray(groups).ravel()
    if not (scores_dst.size == scores_weighted.size == labels.size == groups.size):
        raise ValueError("scores, labels et groupes de tailles differentes")
    if n_splits < 2:
        raise ValueError("n_splits doit etre >= 2")

    unique_groups = np.unique(groups)
    n_folds = min(n_splits, int(unique_groups.size))
    if n_folds < 2:
        return {
            "n_splits": n_folds,
            "folds": [],
            "summary": None,
            "reason": "moins de deux groupes : aucun fold groupe possible",
        }

    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)
    fold_of_group = {group: index % n_folds for index, group in enumerate(shuffled)}
    fold_index = np.array([fold_of_group[group] for group in groups], dtype=np.int64)

    rows: list[dict[str, Any]] = []
    for fold in range(n_folds):
        mask = fold_index == fold
        truth = labels[mask]
        if truth.size < 2 or np.unique(truth).size < 2:
            continue
        rows.append(
            {
                "fold": fold,
                "n": int(truth.size),
                "auc_dst": roc_auc(scores_dst[mask], truth),
                "brier_dst": brier_score(scores_dst[mask], truth),
                "auc_weighted": roc_auc(scores_weighted[mask], truth),
                "brier_weighted": brier_score(scores_weighted[mask], truth),
            }
        )

    if not rows:
        return {
            "n_splits": n_folds,
            "folds": [],
            "summary": None,
            "reason": "aucun fold ne contient les deux classes",
        }

    summary: dict[str, dict[str, float | int | None]] = {}
    for metric in ("auc_dst", "brier_dst", "auc_weighted", "brier_weighted"):
        values = [float(row[metric]) for row in rows if row[metric] is not None]
        summary[metric] = {
            "mean": round(float(np.mean(values)), 6) if values else None,
            "std": round(float(np.std(values, ddof=1)), 6) if len(values) > 1 else None,
            "n": len(values),
        }
    return {
        "n_splits": n_folds,
        "folds": rows,
        "summary": summary,
        "reason": None,
    }



def summarize_observations(observations: pd.DataFrame, u_max: float) -> dict[str, Any]:
    """Compteurs d'accord, d'indecision et d'ignorance pour ``observations.parquet``."""
    if observations.empty:
        return {
            "n_observations": 0,
            "weighted_engaged": 0,
            "weighted_not_engaged": 0,
            "weighted_undecided": 0,
            "dst_engaged": 0,
            "dst_not_engaged": 0,
            "dst_undecided": 0,
            "engagement_rate": 0.0,
            "weighted_engagement_rate": 0.0,
            "agree": 0,
            "partial": 0,
            "disagree": 0,
            "agreement_rate": 0.0,
            "mean_uncertainty": 0.0,
            "max_uncertainty": 0.0,
            "mean_conflict": 0.0,
            "n_high_uncertainty": 0,
            "indeterminacy_rate": 0.0,
            "u_max": float(u_max),
        }

    weighted = observations["weighted_decision"].value_counts()
    dst = observations["decision"].value_counts()
    agreement = observations["agreement"].value_counts()
    n = len(observations)

    dst_engaged = int(dst.get("E", 0))
    dst_not_engaged = int(dst.get("not_E", 0))
    dst_decided = dst_engaged + dst_not_engaged
    weighted_engaged = int(weighted.get("E", 0))
    weighted_not_engaged = int(weighted.get("not_E", 0))
    weighted_decided = weighted_engaged + weighted_not_engaged
    n_high_uncertainty = int((observations["dst_uncertainty"] > u_max).sum())

    return {
        "n_observations": n,
        "weighted_engaged": weighted_engaged,
        "weighted_not_engaged": weighted_not_engaged,
        "weighted_undecided": int(weighted.get("undecided", 0)),
        "dst_engaged": dst_engaged,
        "dst_not_engaged": dst_not_engaged,
        "dst_undecided": int(dst.get("undecided", 0)),
        "engagement_rate": round(dst_engaged / dst_decided, 6) if dst_decided else 0.0,
        "weighted_engagement_rate": (
            round(weighted_engaged / weighted_decided, 6) if weighted_decided else 0.0
        ),
        "agree": int(agreement.get("agree", 0)),
        "partial": int(agreement.get("partial", 0)),
        "disagree": int(agreement.get("disagree", 0)),
        "agreement_rate": round(float(agreement.get("agree", 0)) / n, 6),
        "mean_uncertainty": round(float(observations["dst_uncertainty"].mean()), 6),
        "max_uncertainty": round(float(observations["dst_uncertainty"].max()), 6),
        "mean_conflict": round(float(observations["dst_conflict"].mean()), 6),
        "n_high_uncertainty": n_high_uncertainty,
        "indeterminacy_rate": round(n_high_uncertainty / n, 6),
        "u_max": float(u_max),
    }


def check_invariants(observations: pd.DataFrame, u_max: float) -> list[dict[str, Any]]:
    """Verifie les invariants M3 ; retourne une liste de controles nommes."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    missing = sorted(REQUIRED_COLUMNS - set(observations.columns))
    add(
        "columns_present",
        not missing,
        "toutes les colonnes M3 sont presentes" if not missing else f"manquantes : {missing}",
    )
    if missing:
        return checks

    add("not_empty", not observations.empty, f"{len(observations)} observation(s)")
    if observations.empty:
        return checks

    numeric = observations[NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    finite = bool(np.isfinite(numeric).all())
    add("values_finite", finite, "toutes les valeurs numeriques sont finies")

    masses = observations[["m_e", "m_n", "m_u"]].to_numpy(dtype=np.float64)
    normalized = bool(np.all(np.abs(masses.sum(axis=1) - 1.0) <= TOL))
    bounded_masses = bool(np.all((masses >= -TOL) & (masses <= 1.0 + TOL)))
    add("masses_normalized", normalized, f"ecart max = {np.abs(masses.sum(axis=1) - 1).max():.3e}")
    add("masses_bounded", bounded_masses, "chaque masse est dans [0,1]")

    belief_delta = float(np.max(np.abs(observations["dst_belief"] - observations["m_e"])))
    add("belief_is_mass_e", belief_delta <= TOL, f"ecart max = {belief_delta:.3e}")

    uncertainty_delta = float(
        np.max(np.abs(observations["dst_uncertainty"] - observations["m_u"]))
    )
    add("uncertainty_is_mass_ignorance", uncertainty_delta <= TOL, f"ecart max = {uncertainty_delta:.3e}")

    plausibility_delta = float(
        np.max(
            np.abs(
                observations["dst_plausibility"]
                - (observations["dst_belief"] + observations["dst_uncertainty"])
            )
        )
    )
    add("plausibility_equals_belief_plus_uncertainty", plausibility_delta <= TOL, f"ecart max = {plausibility_delta:.3e}")

    plausibility_ordering = bool(
        (observations["dst_plausibility"] + TOL >= observations["dst_belief"]).all()
    )
    add("plausibility_dominates_belief", plausibility_ordering, "Pl >= Bel partout")

    conflict_ok = bool(
        ((observations["dst_conflict"] >= -TOL) & (observations["dst_conflict"] <= 1.0 + TOL)).all()
    )
    add("conflict_in_unit_interval", conflict_ok, "K dans [0,1]")

    weighted_ok = bool(
        ((observations["weighted_score"] >= -TOL) & (observations["weighted_score"] <= 1.0 + TOL)).all()
    )
    add("weighted_score_in_unit_interval", weighted_ok, "score pondere dans [0,1]")

    dst_domain = set(observations["decision"].unique()) <= set(OBSERVATION_DECISIONS)
    add("dst_decisions_in_domain", dst_domain, f"valeurs = {sorted(set(observations['decision'].unique()))}")

    weighted_domain = set(observations["weighted_decision"].unique()) <= set(OBSERVATION_DECISIONS)
    add(
        "weighted_decisions_in_domain",
        weighted_domain,
        f"valeurs = {sorted(set(observations['weighted_decision'].unique()))}",
    )

    agreement_domain = set(observations["agreement"].unique()) <= set(AGREEMENTS)
    add("agreement_in_domain", agreement_domain, f"valeurs = {sorted(set(observations['agreement'].unique()))}")

    gate_violations = int(
        ((observations["decision"] == "E") & (observations["dst_uncertainty"] > u_max)).sum()
    )
    add(
        "no_engaged_above_u_max",
        gate_violations == 0,
        f"{gate_violations} decision(s) E avec U > {u_max}",
    )

    unique_ids = not observations["observation_id"].duplicated().any()
    add(
        "observation_ids_unique",
        unique_ids,
        f"{observations['observation_id'].nunique()} identifiant(s) unique(s)",
    )

    visit_ids = observations["visit_id"].astype("string")
    missing_visits = int(visit_ids.isna().sum() + (visit_ids.fillna("").str.len() == 0).sum())
    add("visit_ids_present", missing_visits == 0, f"{missing_visits} observation(s) sans visit_id")

    return checks


def calibration_report(
    observations: pd.DataFrame,
    labels: dict[str, int] | None = None,
    *,
    min_labels: int = MIN_LABELS,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """AUC/Brier si les labels existent, sinon ``PENDING`` explicite."""
    n_positive = 0 if labels is None else sum(1 for label in labels.values() if label == 1)
    n_negative = 0 if labels is None else len(labels) - n_positive
    report: dict[str, Any] = {
        "status": "PENDING",
        "label_count": 0 if labels is None else len(labels),
        "positive_labels": n_positive,
        "negative_labels": n_negative,
        "minimum_labels": min_labels,
        "metrics": None,
    }
    if labels is None:
        report["reason"] = (
            "aucune etiquette observation_id,label : AUC et Brier ne peuvent pas "
            "etre mesures ; la calibration n'est pas revendiquee"
        )
        return report
    unknown = sorted(set(labels) - set(observations["observation_id"]))
    if unknown:
        raise ValueError(f"observations absentes du run : {unknown[:5]}")
    if len(labels) < min_labels:
        report["reason"] = (
            f"jeu insuffisant : {len(labels)} etiquettes < {min_labels} requises ; "
            "aucune calibration n'est revendiquee"
        )
        return report
    if n_positive == 0 or n_negative == 0:
        report["reason"] = (
            "jeu mono-classe : il faut au moins une observation engagee et une non "
            "engagee pour calculer AUC et Brier"
        )
        return report

    indexed = observations.set_index("observation_id")
    ordered_ids = list(labels)
    truth = np.array([labels[observation_id] for observation_id in ordered_ids], dtype=np.int64)
    dst_belief = np.array(
        [float(indexed.at[observation_id, "dst_belief"]) for observation_id in ordered_ids],
        dtype=np.float64,
    )
    weighted = np.array(
        [float(indexed.at[observation_id, "weighted_score"]) for observation_id in ordered_ids],
        dtype=np.float64,
    )
    report["metrics"] = {
        "auc_dst": None if (auc := roc_auc(dst_belief, truth)) is None else round(auc, 6),
        "brier_dst": round(brier_score(dst_belief, truth), 6),
        "auc_weighted": None if (auc := roc_auc(weighted, truth)) is None else round(auc, 6),
        "brier_weighted": round(brier_score(weighted, truth), 6),
    }
    groups = np.array(
        [int(indexed.at[observation_id, "track_uid"]) for observation_id in ordered_ids],
        dtype=np.int64,
    )
    dst_ci = bootstrap_metric_ci(
        dst_belief, truth, groups, n_bootstrap=n_bootstrap, seed=seed
    )
    weighted_ci = bootstrap_metric_ci(
        weighted, truth, groups, n_bootstrap=n_bootstrap, seed=seed
    )
    report["confidence_intervals"] = {
        "method": "cluster_bootstrap",
        "group": "track_uid",
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "auc_dst": dst_ci["auc"],
        "brier_dst": dst_ci["brier"],
        "auc_weighted": weighted_ci["auc"],
        "brier_weighted": weighted_ci["brier"],
        "n_valid": min(dst_ci["n_valid"], weighted_ci["n_valid"]),
    }
    report["status"] = "MEASURED"
    report["note"] = (
        "MS6 ne definit aucune porte de qualite : AUC et Brier sont rapportes, "
        "pas interpretes comme une validation terrain ; les IC95 proviennent d'un "
        "bootstrap par piste (track_uid), pas d'un split independant"
    )
    return report


def evaluate_observations(
    observations: pd.DataFrame,
    labels: dict[str, int] | None = None,
    *,
    u_max: float = 0.50,
    min_labels: int = MIN_LABELS,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Rapport MS6 complet : invariants, accord et calibration conditionnelle."""
    checks = check_invariants(observations, u_max)
    failures = [check for check in checks if not check["ok"]]
    return {
        "milestone": "MS6",
        "evaluation_scope": "same_clip",
        "n_observations": int(len(observations)),
        "u_max": float(u_max),
        "checks": checks,
        "checks_failed": len(failures),
        "status": "PASS" if not failures else "FAIL",
        "agreement": summarize_observations(observations, u_max),
        "calibration": calibration_report(
            observations,
            labels,
            min_labels=min_labels,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
