"""Evaluation du tracking MS3 et reproductibilite des compteurs.

Deux modes :

- ``--gt`` + ``--pred`` : mesure CLEAR-MOT/IDF1 sur une verite terrain MOT.
  Sans GT, le script ecrit un rapport ``PENDING`` et retourne un code non nul :
  aucun chiffre n'est produit sans annotation.
- ``--repro A B`` : compare deux runs sur la meme video et verifie que les
  compteurs restent a +/-1 %, comme exige par la porte MS3.

Usage :
    python scripts/evaluate_tracking.py --gt annotations/gt.txt --pred runs/<id>
    python scripts/evaluate_tracking.py --gt annotations/ --pred runs/<id>/tracks.parquet
    python scripts/evaluate_tracking.py --repro runs/<id_a> runs/<id_b>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from shopsight.artifacts import write_json
from shopsight.mot_eval import (
    DEFAULT_SEQUENCE,
    MOT17_SPEC,
    trackeval_report,
)
from shopsight.perception.tracker import sha256_file
from shopsight.tracking_metrics import (
    DEFAULT_IOU_THRESHOLD,
    TrackingMetrics,
    evaluate_mot,
    load_mot_file,
    load_tracks_parquet,
)

GATE_THRESHOLDS: dict[str, float] = {
    "IDF1": 0.65,
    "MOTA": 0.60,
    "IDSW_rate": 0.15,
}
REPRO_TOLERANCE = 0.01

ANNOTATION_SPEC: dict[str, Any] = {
    "format": "MOTChallenge gt.txt",
    "columns": [
        "frame",
        "id",
        "bb_left",
        "bb_top",
        "bb_width",
        "bb_height",
        "conf",
        "class",
        "visibility",
    ],
    "separator": "virgule ou espace",
    "frame_base": "1 (l'outil applique --gt-frame-offset 1 vers l'index 0 de tracks.parquet)",
    "rules": [
        "une identite stable et unique par personne suivie ;",
        "une ligne par personne et par frame, sans saut, sur toute la duree evaluee ;",
        "les regions a ignorer portent id = -1 ou conf = 0 ;",
        "class = 0 pour une personne ; aucune autre classe n'est annotee ;",
        "les frames sans personne ne produisent aucune ligne, mais restent couvertes ;",
        "aucune identite ne doit etre reutilisee apres la sortie de la personne.",
    ],
    "minimum": "5 minutes continues (environ 3 000 frames a 13,09 fps), au moins 2 personnes simultanees",
    "expected_path": "annotations/gt.txt ou <dossier>/gt/gt.txt",
}

REPRO_COUNTERS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("processing.n_frames_processed", ("processing", "n_frames_processed"), "relative"),
    ("summary.n_tracks", ("summary", "n_tracks"), "relative"),
    ("summary.n_observations", ("summary", "n_observations"), "relative"),
    ("summary.n_segments.functional", ("summary", "n_segments", "functional"), "relative"),
    ("summary.n_segments.commercial", ("summary", "n_segments", "commercial"), "relative"),
    ("summary.n_engaged_visits", ("summary", "n_engaged_visits"), "relative"),
    ("summary.n_decided_visits", ("summary", "n_decided_visits"), "relative"),
    ("summary.engagement_rate", ("summary", "engagement_rate"), "absolute"),
)


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_ground_truth(path: str | Path | None) -> Path | None:
    """Trouve le fichier GT : chemin direct, ``gt.txt`` ou ``gt/gt.txt``."""
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for expected in (candidate / "gt.txt", candidate / "gt" / "gt.txt"):
            if expected.is_file():
                return expected
        matches = sorted(candidate.rglob("gt.txt"))
        if matches:
            return matches[0]
    return None


def resolve_predictions(path: str | Path | None) -> Path | None:
    """Trouve ``tracks.parquet`` dans un dossier de run ou un fichier direct."""
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        tracks = candidate / "tracks.parquet"
        if tracks.is_file():
            return tracks
    return None


def default_report_path(prediction_argument: str | Path | None) -> Path:
    if prediction_argument is not None:
        candidate = Path(prediction_argument)
        if candidate.is_dir():
            return candidate / "evaluation" / "tracking_metrics.json"
        if candidate.suffix:
            return candidate.with_name("tracking_metrics.json")
    return Path("runs") / "tracking_eval" / "tracking_metrics.json"


def gate_report(metrics: TrackingMetrics | Mapping[str, Any]) -> dict[str, Any]:
    """Applique les seuils MS3 aux metriques internes ou a TrackEval."""

    def value(name: str, attribute: str) -> Any:
        if isinstance(metrics, Mapping):
            return metrics.get(name)
        return getattr(metrics, attribute)

    checks = {
        "IDF1": {
            "value": value("IDF1", "idf1"),
            "threshold": GATE_THRESHOLDS["IDF1"],
            "operator": ">=",
            "ok": value("IDF1", "idf1") is not None
            and value("IDF1", "idf1") >= GATE_THRESHOLDS["IDF1"],
        },
        "MOTA": {
            "value": value("MOTA", "mota"),
            "threshold": GATE_THRESHOLDS["MOTA"],
            "operator": ">=",
            "ok": value("MOTA", "mota") is not None
            and value("MOTA", "mota") >= GATE_THRESHOLDS["MOTA"],
        },
        "IDSW_rate": {
            "value": value("IDSW_rate", "idsw_rate"),
            "threshold": GATE_THRESHOLDS["IDSW_rate"],
            "operator": "<=",
            "ok": value("IDSW_rate", "idsw_rate") is not None
            and value("IDSW_rate", "idsw_rate") <= GATE_THRESHOLDS["IDSW_rate"],
        },
    }
    return {
        "thresholds": dict(GATE_THRESHOLDS),
        "checks": checks,
        "reached": all(check["ok"] for check in checks.values()),
    }


def pending_report(
    gt_argument: str | Path | None,
    prediction_argument: str | Path | None,
    reason: str,
    *,
    backend: str = "internal",
) -> dict[str, Any]:
    """Rapport sans aucun chiffre de performance : GT absente."""
    public = backend == "trackeval"
    return {
        "status": "PENDING",
        "milestone": "MS3",
        "backend": backend,
        "checked_at_utc": _now_utc(),
        "reason": reason,
        "ground_truth": {
            "argument": str(gt_argument) if gt_argument is not None else None,
            "found": False,
        },
        "predictions": {
            "argument": str(prediction_argument) if prediction_argument is not None else None,
            "found": resolve_predictions(prediction_argument) is not None,
        },
        "evaluation_scope": "mot17_public_benchmark" if public else "same_clip",
        "metrics": None,
        "gate_thresholds": dict(GATE_THRESHOLDS),
        "gate_reached": False,
        "annotation_spec": MOT17_SPEC if public else ANNOTATION_SPEC,
        "note": "Aucune metrique n'est produite sans verite terrain MOT annotée.",
    }


def evaluate_tracking_report(
    gt_path: Path,
    pred_path: Path,
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    min_confidence: float = 0.0,
    gt_frame_offset: int = 1,
) -> dict[str, Any]:
    """Mesure et construit le rapport complet, sans ecrire de fichier."""
    ground_truth = load_mot_file(
        gt_path,
        is_ground_truth=True,
        frame_offset=gt_frame_offset,
    )
    if not ground_truth:
        raise ValueError(
            f"verite terrain vide apres filtrage : {gt_path} "
            "(verifier --gt-frame-offset et les lignes d'ignorance)"
        )
    predictions = load_tracks_parquet(pred_path, min_confidence=min_confidence)
    metrics = evaluate_mot(ground_truth, predictions, iou_threshold=iou_threshold)
    payload = metrics.to_dict()
    return {
        "status": "MEASURED",
        "milestone": "MS3",
        "checked_at_utc": _now_utc(),
        "evaluation_scope": "same_clip",
        "ground_truth": {
            "path": str(gt_path),
            "sha256": sha256_file(gt_path),
            "n_boxes": len(ground_truth),
            "n_ids": len({box.track_id for box in ground_truth}),
            "frame_offset": gt_frame_offset,
        },
        "predictions": {
            "path": str(pred_path),
            "sha256": sha256_file(pred_path),
            "n_boxes": len(predictions),
            "n_ids": len({box.track_id for box in predictions}),
        },
        "parameters": {
            "iou_threshold": iou_threshold,
            "min_confidence": min_confidence,
        },
        "metrics": payload["metrics"],
        "counts": payload["counts"],
        "hota": payload["hota"],
        "gate": gate_report(metrics),
        "annotation_spec": ANNOTATION_SPEC,
        "note": (
            "Mesure sur le clip annote, evaluation_scope = same_clip. "
            "Aucune generalisation a un autre magasin ni a un autre flux."
        ),
    }


def _nested_value(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _relative_delta(reference: Any, observed: Any) -> float | None:
    if not isinstance(reference, (int, float)) or not isinstance(observed, (int, float)):
        return None
    if reference == 0:
        return 0.0 if observed == 0 else float("inf")
    return abs(observed - reference) / abs(reference)


def compare_reproducibility(
    run_a: str | Path,
    run_b: str | Path,
    *,
    tolerance: float = REPRO_TOLERANCE,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare les compteurs de deux runs ; PASS si tous restent dans +/-1 %."""
    first_dir = Path(run_a)
    second_dir = Path(run_b)
    for directory in (first_dir, second_dir):
        if not (directory / "manifest.json").is_file():
            raise FileNotFoundError(f"manifeste introuvable : {directory / 'manifest.json'}")
    first = json.loads((first_dir / "manifest.json").read_text(encoding="utf-8"))
    second = json.loads((second_dir / "manifest.json").read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for name, keys, mode in REPRO_COUNTERS:
        value_a = _nested_value(first, keys)
        value_b = _nested_value(second, keys)
        if mode == "relative":
            delta = _relative_delta(value_a, value_b)
            limit: float = tolerance
        else:
            delta = (
                abs(float(value_a) - float(value_b))
                if isinstance(value_a, (int, float)) and isinstance(value_b, (int, float))
                else None
            )
            limit = tolerance
        ok = delta is not None and delta <= limit
        rows.append(
            {
                "counter": name,
                "run_a": value_a,
                "run_b": value_b,
                "delta": None if delta is None else round(float(delta), 8),
                "tolerance": limit,
                "mode": mode,
                "ok": ok,
            }
        )

    result = {
        "status": "PASS" if all(row["ok"] for row in rows) else "FAIL",
        "milestone": "MS3",
        "checked_at_utc": _now_utc(),
        "run_a": str(first_dir),
        "run_b": str(second_dir),
        "tolerance": tolerance,
        "counters": rows,
        "note": (
            "Comparaison des compteurs du manifeste, pas des artefacts complets : "
            "E3 verifie deja l'identite byte a byte des fichiers."
        ),
    }
    target = Path(report_path) if report_path is not None else (
        first_dir / "evaluation" / "tracking_reproducibility.json"
    )
    write_json(result, target)
    result["report"] = str(target)
    return result


def _print_measured(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    gate = report["gate"]
    print(
        f"IDF1={metrics['IDF1']:.4f} MOTA={metrics['MOTA']:.4f} "
        f"MOTP={metrics['MOTP']:.4f} IDSW_rate={metrics['IDSW_rate']:.4f} "
        f"Frag={metrics['Frag']}"
    )
    print(f"porte MS3 : {'atteinte' if gate['reached'] else 'non atteinte'}")
    for name, check in gate["checks"].items():
        value = "n/a" if check["value"] is None else f"{check['value']:.4f}"
        print(f"  {name}: {value} {check['operator']} {check['threshold']} -> {check['ok']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluation du tracking MS3 (CLEAR-MOT, IDF1) et reproductibilite."
    )
    parser.add_argument(
        "--backend",
        choices=("internal", "trackeval"),
        default="internal",
        help="moteur de metriques : interne (defaut) ou TrackEval/MOT17",
    )
    parser.add_argument("--gt", type=Path, help="fichier MOTChallenge ou dossier contenant gt.txt")
    parser.add_argument("--pred", type=Path, help="dossier de run ou tracks.parquet")
    parser.add_argument(
        "--seq-name",
        default=DEFAULT_SEQUENCE,
        help="nom de sequence TrackEval (defaut: MOT17-04-FRCNN)",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        help="longueur de sequence ; par defaut deduite de la derniere frame GT",
    )
    parser.add_argument("--out", type=Path, help="rapport JSON a ecrire")
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help="seuil IoU d'appariement (defaut: 0,5)",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.0,
        help="confiance minimale des predictions conservees",
    )
    parser.add_argument(
        "--gt-frame-offset",
        type=int,
        default=1,
        help="valeur retiree a la frame GT (defaut: 1, GT MOT 1-based)",
    )
    parser.add_argument(
        "--repro",
        nargs=2,
        type=Path,
        metavar=("A", "B"),
        help="compare les compteurs de deux runs de la meme video",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=REPRO_TOLERANCE,
        help="tolerance relative de reproductibilite (defaut: 0,01)",
    )
    args = parser.parse_args(argv)

    if args.repro:
        result = compare_reproducibility(
            args.repro[0],
            args.repro[1],
            tolerance=args.tolerance,
            report_path=args.out,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "PASS" else 3

    if args.pred is None:
        parser.error("--pred est requis hors mode --repro")

    report_path = args.out or default_report_path(args.pred)
    gt_path = resolve_ground_truth(args.gt)
    pred_path = resolve_predictions(args.pred)

    if gt_path is None:
        reason = (
            "aucune verite terrain MOT fournie : annoter le clip selon "
            "annotation_spec avant toute mesure"
        )
        report = pending_report(args.gt, args.pred, reason, backend=args.backend)
        write_json(report, report_path)
        print(f"PENDING : {reason}")
        print(f"rapport ecrit : {report_path}")
        return 2

    if pred_path is None:
        reason = f"tracks.parquet introuvable dans {args.pred}"
        report = pending_report(args.gt, args.pred, reason, backend=args.backend)
        report["status"] = "ERROR"
        write_json(report, report_path)
        print(f"ERREUR : {reason}", file=sys.stderr)
        return 3

    if args.backend == "trackeval":
        try:
            report = trackeval_report(
                gt_path,
                pred_path,
                seq_name=args.seq_name,
                seq_length=args.seq_length,
                iou_threshold=args.iou,
                min_confidence=args.min_conf,
            )
            report["checked_at_utc"] = _now_utc()
            n_gt_ids = report["ground_truth"]["n_ids"]
            idsw_rate = (
                report["metrics"]["IDSW"] / n_gt_ids if n_gt_ids > 0 else None
            )
            report["metrics"]["IDSW_rate"] = idsw_rate
            report["gate"] = gate_report(report["metrics"])
        except (ValueError, FileNotFoundError, RuntimeError, ImportError) as error:
            report = pending_report(args.gt, args.pred, str(error), backend="trackeval")
            report["status"] = "ERROR"
            write_json(report, report_path)
            print(f"ERREUR : {error}", file=sys.stderr)
            return 4
        write_json(report, report_path)
        _print_measured(report)
        print(f"rapport ecrit : {report_path}")
        return 0

    try:
        report = evaluate_tracking_report(
            gt_path,
            pred_path,
            iou_threshold=args.iou,
            min_confidence=args.min_conf,
            gt_frame_offset=args.gt_frame_offset,
        )
    except (ValueError, FileNotFoundError) as error:
        report = pending_report(args.gt, args.pred, str(error))
        report["status"] = "ERROR"
        write_json(report, report_path)
        print(f"ERREUR : {error}", file=sys.stderr)
        return 4

    write_json(report, report_path)
    _print_measured(report)
    print(f"rapport ecrit : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
