"""Pont entre un run ShopSight et l'evaluation MOTChallenge de TrackEval.

Le jeu public retenu est MOT17 (split ``train``), sequence ``MOT17-04-FRCNN``
par defaut. Ce module ne telecharge rien : la verite terrain doit etre fournie
par l'appelant, avec les autorisations du jeu de donnees.

Les predictions ``tracks.parquet`` sont converties en format MOTChallenge
1-based dans un dossier temporaire ; TrackEval calcule ensuite CLEAR, Identity
et HOTA. Le rapport porte ``evaluation_scope = "mot17_public_benchmark"`` : il
ne prouve ni la generalisation au magasin, ni la justesse du Re-ID.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from shopsight.perception.tracker import sha256_file

TRACKEVAL_VERSION = "1.3.0"
DATASET_NAME = "MOT17"
DATASET_SPLIT = "train"
DEFAULT_SEQUENCE = "MOT17-04-FRCNN"
TRACKER_NAME = "shopsight"
EVALUATION_SCOPE = "mot17_public_benchmark"

MOT_COLUMNS: tuple[str, ...] = (
    "frame",
    "id",
    "bb_left",
    "bb_top",
    "bb_width",
    "bb_height",
    "conf",
    "class",
    "visibility",
)

MOT17_SPEC: dict[str, Any] = {
    "dataset": DATASET_NAME,
    "split": DATASET_SPLIT,
    "sequence": DEFAULT_SEQUENCE,
    "ground_truth": "datasets/MOT17/train/<sequence>/gt/gt.txt",
    "seqinfo": "datasets/MOT17/train/<sequence>/seqinfo.ini (Sequence.seqLength)",
    "format": "MOTChallenge 2D box",
    "columns": list(MOT_COLUMNS),
    "separator": "virgule ou espace",
    "frame_base": "1",
    "class": "1 = pedestrian",
    "confidence": "1 pour une annotation sure ; 0 ou id = -1 pour une region a ignorer",
    "rules": [
        "une identite stable et unique par personne suivie ;",
        "une ligne par personne et par frame, de 1 a seqLength ;",
        "class = 1 (pedestrian) ; aucune autre classe n'est evaluee ;",
        "visibility dans [0, 1] ; les zones a ignorer portent id = -1 ou conf = 0 ;",
        "les frames sans personne ne produisent aucune ligne mais restent couvertes ;",
        "aucune identite ne doit etre reutilisee apres la sortie de la personne.",
    ],
    "note": (
        "Le split test de MOT17 ne diffuse pas sa verite terrain : evaluer le "
        "split train. Ce benchmark externe ne prouve pas la generalisation au "
        "magasin ni la justesse de l'identite Re-ID."
    ),
}


def _as_float(value: Any) -> float:
    """Convertit un scalaire numpy ou Python en ``float`` JSON-serialisable."""
    if isinstance(value, np.ndarray):
        return float(np.mean(value))
    return float(np.asarray(value).item())


def _as_int(value: Any) -> int:
    return int(np.asarray(value).item())


def read_gt_seq_length(gt_path: Path) -> int:
    """Derniere frame annotee, utilisee comme longueur de sequence TrackEval."""
    last_frame = 0
    for line_number, raw_line in enumerate(gt_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.replace(",", " ").split()
        try:
            frame = int(float(fields[0]))
        except (IndexError, ValueError) as error:
            raise ValueError(
                f"{gt_path}:{line_number} : frame MOT invalide ({error})"
            ) from error
        if frame < 1:
            raise ValueError(f"{gt_path}:{line_number} : frame MOT < 1")
        last_frame = max(last_frame, frame)
    if last_frame == 0:
        raise ValueError(f"verite terrain vide : {gt_path}")
    return last_frame


def read_gt_ids(gt_path: Path) -> set[int]:
    """Identites personnelles de la verite terrain, hors regions a ignorer."""
    ids: set[int] = set()
    for raw_line in gt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.replace(",", " ").split()
        if len(fields) < 7:
            continue
        try:
            track_id = int(float(fields[1]))
            confidence = float(fields[6])
        except ValueError:
            continue
        if track_id >= 0 and confidence > 0.0:
            ids.add(track_id)
    return ids


def load_prediction_rows(path: Path, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
    """Lit les colonnes de suivi necessaires depuis ``tracks.parquet``."""
    import pandas as pd

    frame = pd.read_parquet(path, columns=["frame_idx", "track_id", "x1", "y1", "x2", "y2", "conf"])
    if min_confidence > 0.0:
        frame = frame[frame["conf"] >= min_confidence]
    return frame.to_dict("records")


def to_mot_challenge(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Convertit des pistes 0-based en lignes MOTChallenge 1-based.

    La classe est forcee a ``1`` (pedestrian) et la visibilite a ``-1`` :
    ShopSight ne produit pas cette annotation et ne doit pas inventer de
    valeur. La confiance est celle du detecteur, arrondie a 6 decimales.
    """
    lines: list[str] = []
    for row in rows:
        x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        lines.append(
            ",".join(
                (
                    str(int(float(row["frame_idx"])) + 1),
                    str(int(float(row["track_id"]))),
                    f"{x1:.3f}",
                    f"{y1:.3f}",
                    f"{x2 - x1:.3f}",
                    f"{y2 - y1:.3f}",
                    f"{float(row.get('conf', 1.0)):.6f}",
                    "1",
                    "-1",
                )
            )
        )
    return lines


def _write_layout(
    root: Path,
    *,
    gt_path: Path,
    prediction_lines: list[str],
    seq_name: str,
) -> None:
    gt_dir = root / "gt" / seq_name / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(gt_path, gt_dir / "gt.txt")
    tracker_dir = root / "trackers" / TRACKER_NAME / "data"
    tracker_dir.mkdir(parents=True, exist_ok=True)
    (tracker_dir / f"{seq_name}.txt").write_text(
        "\n".join(prediction_lines) + ("\n" if prediction_lines else ""),
        encoding="utf-8",
    )
    (root / "output").mkdir(parents=True, exist_ok=True)


def trackeval_report(
    gt_path: str | Path,
    pred_path: str | Path,
    *,
    seq_name: str = DEFAULT_SEQUENCE,
    seq_length: int | None = None,
    iou_threshold: float = 0.5,
    min_confidence: float = 0.0,
    temp_root: str | Path | None = None,
) -> dict[str, Any]:
    """Mesure un run contre une GT MOT17 avec TrackEval.

    ``seq_length`` peut etre fourni (par exemple depuis ``seqinfo.ini``) ;
    sinon la derniere frame de la GT est utilisee. Aucun resultat n'est ecrit
    dans le depot : le layout MOTChallenge est construit dans un dossier
    temporaire supprime a la fin de la mesure.
    """
    gt = Path(gt_path)
    pred = Path(pred_path)
    if not gt.is_file():
        raise FileNotFoundError(f"verite terrain MOT introuvable : {gt}")
    if not pred.is_file():
        raise FileNotFoundError(f"tracks.parquet introuvable : {pred}")
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold hors de (0, 1] : {iou_threshold}")

    length = int(seq_length) if seq_length is not None else read_gt_seq_length(gt)
    if length <= 0:
        raise ValueError(f"seq_length doit etre positif : {length}")

    rows = load_prediction_rows(pred, min_confidence=min_confidence)
    prediction_lines = to_mot_challenge(rows)

    with tempfile.TemporaryDirectory(
        prefix="shopsight_trackeval_", dir=str(temp_root) if temp_root else None
    ) as temporary:
        root = Path(temporary)
        _write_layout(
            root,
            gt_path=gt,
            prediction_lines=prediction_lines,
            seq_name=seq_name,
        )

        from trackeval import Evaluator
        from trackeval.datasets.mot_challenge_2d_box import MotChallenge2DBox
        from trackeval.metrics.clear import CLEAR
        from trackeval.metrics.hota import HOTA
        from trackeval.metrics.identity import Identity

        evaluator = Evaluator(
            {
                "USE_PARALLEL": False,
                "BREAK_ON_ERROR": True,
                "LOG_ON_ERROR": None,
                "PRINT_RESULTS": False,
                "PRINT_ONLY_COMBINED": False,
                "PRINT_CONFIG": False,
                "TIME_PROGRESS": False,
                "DISPLAY_LESS_PROGRESS": False,
                "OUTPUT_SUMMARY": False,
                "OUTPUT_EMPTY_CLASSES": False,
                "OUTPUT_DETAILED": False,
                "PLOT_CURVES": False,
            }
        )
        dataset = MotChallenge2DBox(
            {
                "GT_FOLDER": str(root / "gt"),
                "TRACKERS_FOLDER": str(root / "trackers"),
                "OUTPUT_FOLDER": str(root / "output"),
                "TRACKERS_TO_EVAL": [TRACKER_NAME],
                "TRACKER_DISPLAY_NAMES": [TRACKER_NAME],
                "TRACKER_SUB_FOLDER": "data",
                "BENCHMARK": DATASET_NAME,
                "SPLIT_TO_EVAL": DATASET_SPLIT,
                "SKIP_SPLIT_FOL": True,
                "SEQ_INFO": {seq_name: length},
                "CLASSES_TO_EVAL": ["pedestrian"],
                "DO_PREPROC": True,
                "PRINT_CONFIG": False,
            }
        )
        metrics = [
            CLEAR({"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}),
            Identity({"PRINT_CONFIG": False}),
            HOTA({"PRINT_CONFIG": False}),
        ]
        results, messages = evaluator.evaluate([dataset], metrics)

    status = messages.get(dataset.get_name(), {}).get(TRACKER_NAME)
    if status != "Success":
        raise RuntimeError(f"evaluation TrackEval infructueuse : {status}")

    combined = results[dataset.get_name()][TRACKER_NAME]["COMBINED_SEQ"]["pedestrian"]
    clear = combined["CLEAR"]
    identity = combined["Identity"]
    hota = combined["HOTA"]
    metrics_payload = {
        "HOTA": _as_float(hota["HOTA"]),
        "DetA": _as_float(hota["DetA"]),
        "AssA": _as_float(hota["AssA"]),
        "MOTA": _as_float(clear["MOTA"]),
        "MOTP": _as_float(clear["MOTP"]),
        "IDF1": _as_float(identity["IDF1"]),
        "IDP": _as_float(identity["IDP"]),
        "IDR": _as_float(identity["IDR"]),
        "IDSW": _as_int(clear["IDSW"]),
        "Frag": _as_int(clear["Frag"]),
        "CLR_TP": _as_int(clear["CLR_TP"]),
        "CLR_FP": _as_int(clear["CLR_FP"]),
        "CLR_FN": _as_int(clear["CLR_FN"]),
    }

    return {
        "status": "MEASURED",
        "backend": "trackeval",
        "trackeval": {"version": TRACKEVAL_VERSION, "metrics": ["CLEAR", "Identity", "HOTA"]},
        "dataset": {
            "name": DATASET_NAME,
            "split": DATASET_SPLIT,
            "sequence": seq_name,
        },
        "evaluation_scope": EVALUATION_SCOPE,
        "checked_at_utc": None,
        "ground_truth": {
            "path": str(gt),
            "sha256": sha256_file(gt),
            "n_ids": len(read_gt_ids(gt)),
        },
        "predictions": {
            "path": str(pred),
            "sha256": sha256_file(pred),
            "n_boxes": len(prediction_lines),
        },
        "parameters": {
            "iou_threshold": float(iou_threshold),
            "min_confidence": float(min_confidence),
            "seq_length": length,
        },
        "metrics": metrics_payload,
        "annotation_spec": MOT17_SPEC,
        "note": (
            "Benchmark MOT17 public, hors magasin et hors clip de demonstration. "
            "Les scores mesurent le tracking sur cette sequence annotee ; ils ne "
            "prouvent ni la generalisation ni la justesse Re-ID."
        ),
    }
