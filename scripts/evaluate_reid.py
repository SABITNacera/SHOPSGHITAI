"""Evaluation Re-ID same-camera sur paires annotees (MS5).

Sans paires, le rapport est ``PENDING`` et aucun score n'est invente. Avec au
moins 100 paires (positifs et negatifs), le rapport fournit Rank-1, mAP,
precision et rappel, puis applique la porte precision >= 0,90 @ rappel >= 0,60.

Usage :
    python scripts/evaluate_reid.py --run runs/<id>
    python scripts/evaluate_reid.py --run runs/<id> --pairs annotations/reid_pairs.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shopsight.artifacts import write_json
from shopsight.reid_metrics import MIN_PAIRS, evaluate_pairs, validate_pairs

ANNOTATION_SPEC: dict[str, Any] = {
    "format": "CSV",
    "columns": ["track_a", "track_b", "label"],
    "separator": "virgule",
    "label": "1 = meme personne / meme visite, 0 = personnes differentes",
    "pair_order": "paire non ordonnee : (a, b) et (b, a) sont equivalentes",
    "minimum_pairs": MIN_PAIRS,
    "classes": "au moins un positif et un negatif",
    "protocol": [
        "choisir des tracklets d'une meme camera et d'une meme prise de vue ;",
        "annoter visuellement des paires positives (meme personne) et negatives (personnes differentes) ;",
        "ne jamais deduire le label du tracking ni du score de similarite ;",
        "conserver les tracklets ambigus hors du jeu plutot que de deviner ;",
        "viser un jeu equilibre : un jeu 100 % positif ne permet pas de mesurer la precision.",
    ],
    "gate": {"precision_min": 0.90, "recall_min": 0.60},
    "cross_camera": "PENDING : hors perimetre v1, aucun dataset inter-cameras",
}


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_descriptors(run_dir: str | Path) -> dict[int, np.ndarray]:
    """Charge ``reid.parquet`` et retourne les descripteurs non nuls."""
    path = Path(run_dir) / "reid.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"descripteur Re-ID introuvable : {path}")
    frame = pd.read_parquet(path)
    if frame.empty:
        return {}
    required = {"track_id", "descriptor", "n_crops"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"colonnes manquantes dans reid.parquet : {sorted(missing)}")
    descriptors: dict[int, np.ndarray] = {}
    for row in frame.itertuples(index=False):
        if int(row.n_crops) <= 0:
            continue
        vector = np.asarray(row.descriptor, dtype=np.float64).ravel()
        if vector.size == 0:
            continue
        descriptors[int(row.track_id)] = vector
    return descriptors


def load_pairs(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"fichier de paires introuvable : {target}")
    frame = pd.read_csv(target)
    required = {"track_a", "track_b", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"colonnes manquantes dans le CSV de paires : {sorted(missing)}")
    return frame.to_dict(orient="records")


def build_report(
    run_dir: str | Path,
    pairs_path: str | Path | None = None,
    *,
    threshold: float = 0.75,
    min_pairs: int = MIN_PAIRS,
) -> dict[str, Any]:
    """Construit le rapport complet sans ecrire de fichier."""
    descriptors = load_descriptors(run_dir)
    report: dict[str, Any] = {
        "milestone": "MS5",
        "checked_at_utc": _now_utc(),
        "run": str(run_dir),
        "evaluation_scope": "same_camera_pairs",
        "n_tracks_with_descriptor": len(descriptors),
        "threshold": threshold,
        "annotation_spec": ANNOTATION_SPEC,
        "metrics": None,
        "status": "PENDING",
    }

    if not descriptors:
        report["reason"] = (
            "aucun descripteur Re-ID dans le run : crops tous rejetes par les "
            "portes de qualite ou Re-ID desactivee ; aucun score n'est invente"
        )
        report["cross_camera"] = {
            "status": "PENDING",
            "reason": "hors perimetre v1 : aucun dataset inter-cameras",
        }
        return report

    if pairs_path is None:
        report["reason"] = (
            "aucune paire annotee fournie : Rank-1, mAP, precision et rappel "
            "ne peuvent pas etre mesures ; aucun score n'est invente"
        )
        report["expected_path"] = "annotations/reid_pairs.csv ou chemin --pairs"
        report["cross_camera"] = {
            "status": "PENDING",
            "reason": "hors perimetre v1 : aucun dataset inter-cameras",
        }
        return report

    pair_rows = load_pairs(pairs_path)
    pairs = validate_pairs(pair_rows, descriptors)
    evaluation = evaluate_pairs(
        pairs,
        descriptors,
        threshold=threshold,
        min_pairs=min_pairs,
    )
    report.update(evaluation)
    report["pairs_file"] = str(pairs_path)
    report["cross_camera"] = {
        "status": "PENDING",
        "reason": "hors perimetre v1 : aucun dataset inter-cameras",
    }
    return report


def default_report_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "evaluation" / "reid_metrics.json"


def _print_report(report: dict[str, Any]) -> None:
    print(f"pistes avec descripteur : {report['n_tracks_with_descriptor']}")
    if report["status"] == "PENDING":
        print(f"paires annotees : {report.get('pair_count', 0)}")
        print(f"statut : PENDING - {report['reason']}")
        print("controle : aucune metrique Re-ID n'est revendiquee")
        return
    metrics = report["metrics"]
    print(
        "paires : "
        f"{report['pair_count']} ({report['positive_pairs']} positifs, "
        f"{report['negative_pairs']} negatifs)"
    )
    print(f"Rank-1 : {metrics['rank1']:.4f}")
    print(f"mAP    : {metrics['map']:.4f}")
    precision = "n/a" if metrics["precision"] is None else f"{metrics['precision']:.4f}"
    recall = "n/a" if metrics["recall"] is None else f"{metrics['recall']:.4f}"
    print(f"precision @ {report['threshold']:.2f} : {precision}")
    print(f"rappel    @ {report['threshold']:.2f} : {recall}")
    print(f"statut : {report['status']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluation Re-ID same-camera sur paires annotees (MS5)."
    )
    parser.add_argument("--run", type=Path, required=True, help="dossier d'un run complet")
    parser.add_argument(
        "--pairs",
        type=Path,
        help="CSV track_a,track_b,label (>= 100 paires, positifs et negatifs)",
    )
    parser.add_argument("--out", type=Path, help="rapport JSON a ecrire")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="seuil de similarite cosinus pour la classification (defaut: 0,75)",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=MIN_PAIRS,
        help=f"nombre minimal de paires annotees (defaut: {MIN_PAIRS})",
    )
    args = parser.parse_args(argv)

    try:
        report = build_report(
            args.run,
            args.pairs,
            threshold=args.threshold,
            min_pairs=args.min_pairs,
        )
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 4

    report_path = args.out or default_report_path(args.run)
    write_json(report, report_path)
    _print_report(report)
    print(f"rapport ecrit : {report_path}")
    return {"PASS": 0, "PENDING": 2, "FAIL": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
