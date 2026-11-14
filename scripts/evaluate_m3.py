"""Evaluation M3 : accord score pondere / DST et calibration conditionnelle (MS6).

Le rapport verifie d'abord les invariants de ``observations.parquet`` :
masses normalisees, ``Bel/Pl/U/K`` finis et dans ``[0,1]``, ``Pl = Bel + U``,
aucune decision ``E`` au-dela de ``u_max``, identifiants uniques et visite
rattachee. Il mesure ensuite l'accord entre les deux lectures et le taux
d'indetermination.

Sans fichier ``observation_id,label``, AUC et Brier restent ``None`` et la
calibration est ``PENDING`` : aucun score n'est invente. Avec au moins 50
etiquettes des deux classes, AUC et Brier sont rapportes pour le score pondere
et pour ``Bel(E)``. MS6 ne definit aucune porte de qualite : le rapport mesure,
il ne certifie pas.

Usage :
    python scripts/evaluate_m3.py --run runs/<id>
    python scripts/evaluate_m3.py --run runs/<id> --labels annotations/m3_labels.csv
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
from shopsight.m3_metrics import MIN_LABELS, evaluate_observations, validate_labels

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
    return frame.to_dict(orient="records")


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
    min_labels: int = MIN_LABELS,
) -> dict[str, Any]:
    """Construit le rapport MS6 complet sans ecrire de fichier."""
    observations = load_observations(run_dir)
    u_max = load_u_max(run_dir)
    labels = None
    if labels_path is not None:
        observation_ids = set(observations["observation_id"].astype(str))
        labels = validate_labels(load_labels(labels_path), observation_ids)

    report = evaluate_observations(
        observations,
        labels,
        u_max=u_max,
        min_labels=min_labels,
    )
    report.update(
        {
            "checked_at_utc": _now_utc(),
            "run": str(run_dir),
            "labels_file": None if labels_path is None else str(labels_path),
            "annotation_spec": ANNOTATION_SPEC,
        }
    )
    return report


def default_report_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "evaluation" / "m3_metrics.json"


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
    parser.add_argument("--out", type=Path, help="rapport JSON a ecrire")
    parser.add_argument(
        "--min-labels",
        type=int,
        default=MIN_LABELS,
        help=f"nombre minimal d'etiquettes (defaut: {MIN_LABELS})",
    )
    args = parser.parse_args(argv)

    try:
        report = build_report(args.run, args.labels, min_labels=args.min_labels)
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
