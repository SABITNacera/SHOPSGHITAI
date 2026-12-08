"""Evaluation M3 : accord score pondere / DST et calibration conditionnelle (MS6).

Le rapport verifie d'abord les invariants de ``observations.parquet`` :
masses normalisees, ``Bel/Pl/U/K`` finis et dans ``[0,1]``, ``Pl = Bel + U``,
aucune decision ``E`` au-dela de ``u_max``, identifiants uniques et visite
rattachee. Il mesure ensuite l'accord entre les deux lectures et le taux
d'indetermination.

Sans fichier ``observation_id,label``, AUC et Brier restent ``None`` et la
calibration est ``PENDING`` : aucun score n'est invente. Avec au moins 50
etiquettes des deux classes, AUC et Brier sont rapportes pour le score pondere
et pour ``Bel(E)``, avec des IC95 obtenus par bootstrap **par piste**
(``track_uid``). Un second fichier ``--labels-b`` mesure l'accord entre deux
annotateurs (kappa de Cohen et son IC95) sans entrer dans la calibration.
MS6 ne definit aucune porte de qualite : le rapport mesure, il ne certifie pas.

Usage :
    python scripts/evaluate_m3.py --run runs/<id>
    python scripts/evaluate_m3.py --run runs/<id> --labels annotations/m3_labels.csv
    python scripts/evaluate_m3.py --run runs/<id> --labels annotations/annotateur_a.csv `
        --labels-b annotations/annotateur_b.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from shopsight.artifacts import write_json
from shopsight.m3_metrics import (
    MIN_LABELS,
    cohen_kappa,
    evaluate_observations,
    kappa_confidence_interval,
    validate_labels,
)

ANNOTATION_SPEC: dict[str, Any] = {
    "format": "CSV",
    "columns": ["observation_id", "label"],
    "separator": "virgule",
    "label": "1 = engagement observe, 0 = non engagement",
    "observation_id": "identifiant exact de observations.parquet (layer:zone_id:track_uid)",
    "minimum_labels": MIN_LABELS,
    "classes": "au moins un label 0 et un label 1",
    "protocol": [
        "visionner le passage correspondant a l'observation avant de l'etiqueter ;",
        "ne jamais deduire le label de la decision du modele ni du score ;",
        "conserver hors du jeu les observations ambigus plutot que de deviner ;",
        "annoter des observations des deux classes pour rendre AUC et Brier calculables.",
    ],
    "inter_annotator": {
        "inputs": "--labels (annotateur A ou label arbitre) et --labels-b (annotateur B)",
        "metric": "kappa de Cohen sur les observations communes, IC95 par bootstrap",
        "clusters": "track_uid (les observations d'une meme piste ne sont pas independantes)",
        "indicative_thresholds": {
            "good": 0.70,
            "acceptable_with_adjudication": 0.60,
            "reannotate_below": 0.60,
        },
        "note": "les desaccords sont arbitres ; conserver les labels bruts et le label arbitre",
    },
    "gate": None,
    "note": (
        "MS6 ne definit aucune porte de qualite : AUC et Brier sont rapportes "
        "comme mesures, pas comme une validation terrain"
    ),
}


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_observations(run_dir: str | Path) -> pd.DataFrame:
    """Charge ``observations.parquet`` ; erreur explicite si absent."""
    path = Path(run_dir) / "observations.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"artefact M3 introuvable : {path}")
    return pd.read_parquet(path)


def load_labels(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"fichier d'etiquettes introuvable : {target}")
    frame = pd.read_csv(target)
    required = {"observation_id", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"colonnes manquantes dans le CSV d'etiquettes : {sorted(missing)}"
        )
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        value = record.get("label")
        if pd.isna(value) or str(value).strip() == "":
            continue
        rows.append(record)
    if not rows:
        raise ValueError(
            f"aucune etiquette remplie dans {target} : la feuille est encore vide"
        )
    return rows


def load_u_max(run_dir: str | Path) -> float:
    """Lit ``u_max`` dans le manifeste ; retombe sur 0,50 s'il est absent."""
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        return 0.50
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return 0.50
    value = manifest.get("m3", {}).get("u_max", 0.50)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.50


def build_report(
    run_dir: str | Path,
    labels_path: str | Path | None = None,
    *,
    labels_b_path: str | Path | None = None,
    min_labels: int = MIN_LABELS,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Construit le rapport MS6 complet sans ecrire de fichier.

    ``labels_path`` porte les etiquettes de reference (ou le label arbitre).
    ``labels_b_path`` porte celles d'un second annotateur : il ne sert qu'a
    mesurer l'accord inter-annotateurs (kappa de Cohen et son IC95), jamais a
    la calibration. Fournir ``labels_b_path`` sans ``labels_path`` est refuse.
    """
    if labels_b_path is not None and labels_path is None:
        raise ValueError("--labels-b exige --labels (annotateur A ou label arbitre)")
    observations = load_observations(run_dir)
    u_max = load_u_max(run_dir)
    observation_ids = set(observations["observation_id"].astype(str))
    labels = None
    if labels_path is not None:
        labels = validate_labels(load_labels(labels_path), observation_ids)
    annotation_agreement = None
    if labels_b_path is not None:
        labels_b = validate_labels(load_labels(labels_b_path), observation_ids)
        groups = dict(
            zip(
                observations["observation_id"].astype(str),
                observations["track_uid"].astype(int),
                strict=True,
            )
        )
        annotation_agreement = cohen_kappa(labels, labels_b)
        annotation_agreement["confidence_interval"] = kappa_confidence_interval(
            labels,
            labels_b,
            groups=groups,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    report = evaluate_observations(
        observations,
        labels,
        u_max=u_max,
        min_labels=min_labels,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    report.update(
        {
            "checked_at_utc": _now_utc(),
            "run": str(run_dir),
            "labels_file": None if labels_path is None else str(labels_path),
            "labels_b_file": None if labels_b_path is None else str(labels_b_path),
            "annotation_agreement": annotation_agreement,
            "annotation_spec": ANNOTATION_SPEC,
        }
    )
    return report


def default_report_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "evaluation" / "m3_metrics.json"


def _format_interval(interval: list[float] | None) -> str:
    if interval is None:
        return "n/a"
    return f"[{interval[0]:.4f}, {interval[1]:.4f}]"


def _print_report(report: dict[str, Any]) -> None:
    agreement = report["agreement"]
    print(f"observations M3 : {report['n_observations']}")
    print(
        "DST : "
        f"{agreement['dst_engaged']} E / {agreement['dst_not_engaged']} not_E / "
        f"{agreement['dst_undecided']} indecises"
    )
    print(
        "score pondere : "
        f"{agreement['weighted_engaged']} E / {agreement['weighted_not_engaged']} not_E / "
        f"{agreement['weighted_undecided']} indecises"
    )
    print(
        f"accord : {agreement['agree']} | partiel : {agreement['partial']} | "
        f"desaccord : {agreement['disagree']} (taux {agreement['agreement_rate']:.4f})"
    )
    print(
        f"ignorance : moyenne {agreement['mean_uncertainty']:.4f}, "
        f"max {agreement['max_uncertainty']:.4f}, "
        f"au-dela de u_max={agreement['u_max']:.2f} : "
        f"{agreement['n_high_uncertainty']}"
    )
    calibration = report["calibration"]
    if calibration["status"] == "PENDING":
        print(f"calibration : PENDING - {calibration['reason']}")
    else:
        metrics = calibration["metrics"]
        print(
            f"calibration : {calibration['label_count']} etiquettes | "
            f"AUC DST {metrics['auc_dst']:.4f} | Brier DST {metrics['brier_dst']:.4f} | "
            f"AUC pondere {metrics['auc_weighted']:.4f} | "
            f"Brier pondere {metrics['brier_weighted']:.4f}"
        )
        intervals = calibration.get("confidence_intervals") or {}
        print(
            "  IC95 bootstrap par piste : "
            f"AUC DST {_format_interval(intervals.get('auc_dst'))} | "
            f"Brier DST {_format_interval(intervals.get('brier_dst'))} | "
            f"AUC pondere {_format_interval(intervals.get('auc_weighted'))} | "
            f"Brier pondere {_format_interval(intervals.get('brier_weighted'))}"
        )
    agreement = report.get("annotation_agreement")
    if agreement is not None:
        if agreement["kappa"] is None:
            print(f"accord annotateurs : non defini - {agreement['reason']}")
        else:
            interval = agreement["confidence_interval"]["interval"]
            print(
                f"accord annotateurs : kappa={agreement['kappa']:.4f} "
                f"IC95={_format_interval(interval)} | "
                f"n={agreement['n_common']} | "
                f"desaccords={agreement['n_disagreements']} | "
                f"accord brut={agreement['observed_agreement']:.4f}"
            )
    failures = [check for check in report["checks"] if not check["ok"]]
    print(f"invariants : {len(report['checks']) - len(failures)}/{len(report['checks'])} OK")
    for check in failures:
        print(f"  ECHEC {check['name']} : {check['detail']}")
    print(f"statut : {report['status']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluation M3 : accord score pondere / DST et calibration (MS6)."
    )
    parser.add_argument("--run", type=Path, required=True, help="dossier d'un run complet")
    parser.add_argument(
        "--labels",
        type=Path,
        help="CSV observation_id,label (>= 50 etiquettes, les deux classes)",
    )
    parser.add_argument(
        "--labels-b",
        type=Path,
        help="CSV observation_id,label du second annotateur (accord kappa uniquement)",
    )
    parser.add_argument("--out", type=Path, help="rapport JSON a ecrire")
    parser.add_argument(
        "--min-labels",
        type=int,
        default=MIN_LABELS,
        help=f"nombre minimal d'etiquettes (defaut: {MIN_LABELS})",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="tirages bootstrap pour les IC95 (defaut: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="graine du bootstrap (defaut: 0)",
    )
    args = parser.parse_args(argv)

    try:
        report = build_report(
            args.run,
            args.labels,
            labels_b_path=args.labels_b,
            min_labels=args.min_labels,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, OSError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 4

    report_path = args.out or default_report_path(args.run)
    write_json(report, report_path)
    _print_report(report)
    print(f"rapport ecrit : {report_path}")
    return {"PASS": 0, "FAIL": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
