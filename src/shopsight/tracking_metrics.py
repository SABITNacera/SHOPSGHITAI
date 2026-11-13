"""Metriques de tracking MOTChallenge : CLEAR-MOT et IDF1.

Le module est pur (aucun modele, aucune video) et ne produit des nombres que
sur une verite terrain MOT explicite. Les champs indefinissables valent
``None`` : l'absence d'annotation ne doit jamais se transformer en score.

Definitions retenues :

- appariement frame par frame par IoU (affectation hongroise, seuil 0,5) ;
- ``MOTA = 1 - (FN + FP + IDSW) / n_gt`` ;
- ``MOTP`` = IoU moyen des appariements (pas une distance) ;
- ``IDF1`` = appariement global identites GT <-> identites predites, construit
  sur les appariements frame par frame (Ristani et al., 2016) ;
- ``IDSW`` = changement d'identite predite pour une meme identite GT entre deux
  frames ou elle est appariée ; ``IDSW %`` = IDSW / nombre d'identites GT ;
- ``Frag`` = nombre d'interruptions d'une trajectoire GT (segments suivis - 1).

HOTA n'est pas implemente : la porte MS3 ne le requiert pas et un demi-HOTA
serait plus dangereux qu'un ``PENDING`` explicite. Le champ ``hota`` vaut donc
``None`` avec sa justification.

References :
- Bernardin & Stiefelhagen (2008), CLEAR MOT metrics.
- Ristani et al. (2016), Performance Measures and a Data Set for Multi-Target,
  Multi-Camera Tracking.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_IOU_THRESHOLD = 0.5


@dataclass(frozen=True)
class MotBox:
    """Une boite annotee ou predite dans une frame (coordonnees ``xyxy``)."""

    frame_idx: int
    track_id: int
    bbox: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.frame_idx < 0:
            raise ValueError(f"frame negative : {self.frame_idx}")
        x1, y1, x2, y2 = self.bbox
        if x2 < x1 or y2 < y1:
            raise ValueError(f"boite invalide (xyxy) : {self.bbox}")

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.bbox


@dataclass(frozen=True)
class TrackingMetrics:
    """Resultat complet d'une evaluation MOT."""

    iou_threshold: float
    n_frames: int
    n_gt_detections: int
    n_pred_detections: int
    n_matches: int
    n_misses: int
    n_false_positives: int
    n_id_switches: int
    n_gt_ids: int
    n_pred_ids: int
    n_fragmentations: int
    idtp: int
    idfp: int
    idfn: int
    mota: float | None
    motp: float | None
    idf1: float | None
    idp: float | None
    idr: float | None
    idsw_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "counts": {
                "n_frames": self.n_frames,
                "n_gt_detections": self.n_gt_detections,
                "n_pred_detections": self.n_pred_detections,
                "n_matches": self.n_matches,
                "n_misses": self.n_misses,
                "n_false_positives": self.n_false_positives,
                "n_id_switches": self.n_id_switches,
                "n_gt_ids": self.n_gt_ids,
                "n_pred_ids": self.n_pred_ids,
                "n_fragmentations": self.n_fragmentations,
                "idtp": self.idtp,
                "idfp": self.idfp,
                "idfn": self.idfn,
            },
            "metrics": {
                "MOTA": self.mota,
                "MOTP": self.motp,
                "IDF1": self.idf1,
                "IDP": self.idp,
                "IDR": self.idr,
                "IDSW_rate": self.idsw_rate,
                "Frag": self.n_fragmentations,
                "HOTA": None,
            },
            "hota": {
                "status": "PENDING",
                "reason": "non implemente : la porte MS3 repose sur IDF1, MOTA et IDSW",
            },
        }


def iou_xyxy(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Intersection-over-Union de deux boites ``(x1, y1, x2, y2)``."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection_width = min(ax2, bx2) - max(ax1, bx1)
    intersection_height = min(ay2, by2) - max(ay1, by1)
    if intersection_width <= 0.0 or intersection_height <= 0.0:
        return 0.0
    intersection = intersection_width * intersection_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def match_frame(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> list[tuple[int, int, float]]:
    """Apparie deux listes de boites d'une meme frame.

    Retourne ``(index_gt, index_pred, iou)`` tries par index GT. L'affectation
    hongroise maximise la somme des IoU ; les paires sous le seuil sont
    ecartees apres coup, ce qui equivaut a un appariement sous contrainte.
    """
    if not gt_boxes or not pred_boxes:
        return []
    matrix = np.asarray(
        [[iou_xyxy(gt, pred) for pred in pred_boxes] for gt in gt_boxes],
        dtype=float,
    )
    rows, columns = linear_sum_assignment(-matrix)
    return [
        (int(row), int(column), float(matrix[row, column]))
        for row, column in zip(rows, columns, strict=True)
        if matrix[row, column] >= iou_threshold
    ]


def _group_by_frame(boxes: Iterable[MotBox], label: str) -> dict[int, list[MotBox]]:
    grouped: dict[int, list[MotBox]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    for box in boxes:
        key = (box.frame_idx, box.track_id)
        if key in seen:
            raise ValueError(
                f"{label} : plusieurs boites pour (frame={box.frame_idx}, "
                f"track_id={box.track_id})"
            )
        seen.add(key)
        grouped[box.frame_idx].append(box)
    for frame_boxes in grouped.values():
        frame_boxes.sort(key=lambda item: item.track_id)
    return dict(grouped)


def evaluate_mot(
    ground_truth: Iterable[MotBox],
    predictions: Iterable[MotBox],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> TrackingMetrics:
    """Calcule CLEAR-MOT et IDF1 sur deux ensembles de boites suivies."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold doit etre dans ]0, 1], recu {iou_threshold}")

    gt_list = list(ground_truth)
    pred_list = list(predictions)
    gt_by_frame = _group_by_frame(gt_list, "verite terrain")
    pred_by_frame = _group_by_frame(pred_list, "predictions")

    frames = sorted(set(gt_by_frame) | set(pred_by_frame))
    last_pred_for_gt: dict[int, int] = {}
    gt_tracked: dict[int, list[bool]] = defaultdict(list)
    match_counts: Counter[tuple[int, int]] = Counter()

    n_matches = 0
    n_misses = 0
    n_false_positives = 0
    n_id_switches = 0
    iou_sum = 0.0

    for frame_idx in frames:
        frame_gt = gt_by_frame.get(frame_idx, [])
        frame_pred = pred_by_frame.get(frame_idx, [])
        matches = match_frame(
            [box.xyxy for box in frame_gt],
            [box.xyxy for box in frame_pred],
            iou_threshold,
        )
        matched_gt = {gt_index for gt_index, _, _ in matches}
        matched_pred = {pred_index for _, pred_index, _ in matches}

        n_misses += len(frame_gt) - len(matched_gt)
        n_false_positives += len(frame_pred) - len(matched_pred)

        for gt_index, pred_index, iou in matches:
            gt_id = frame_gt[gt_index].track_id
            pred_id = frame_pred[pred_index].track_id
            match_counts[(gt_id, pred_id)] += 1
            n_matches += 1
            iou_sum += iou
            previous = last_pred_for_gt.get(gt_id)
            if previous is not None and previous != pred_id:
                n_id_switches += 1
            last_pred_for_gt[gt_id] = pred_id

        for gt_index, box in enumerate(frame_gt):
            gt_tracked[box.track_id].append(gt_index in matched_gt)

    n_fragmentations = 0
    for flags in gt_tracked.values():
        segments = 0
        previous = False
        for tracked in flags:
            if tracked and not previous:
                segments += 1
            previous = tracked
        n_fragmentations += max(0, segments - 1)

    n_gt = len(gt_list)
    n_pred = len(pred_list)
    gt_ids = sorted({box.track_id for box in gt_list})
    pred_ids = sorted({box.track_id for box in pred_list})

    idtp = 0
    if gt_ids and pred_ids:
        counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        gt_position = {track_id: index for index, track_id in enumerate(gt_ids)}
        pred_position = {track_id: index for index, track_id in enumerate(pred_ids)}
        for (gt_id, pred_id), value in match_counts.items():
            counts[gt_position[gt_id], pred_position[pred_id]] = value
        size = len(gt_ids) + len(pred_ids)
        cost = np.zeros((size, size), dtype=float)
        cost[: len(gt_ids), : len(pred_ids)] = -counts
        rows, columns = linear_sum_assignment(cost)
        idtp = sum(
            int(counts[row, column])
            for row, column in zip(rows, columns, strict=True)
            if row < len(gt_ids) and column < len(pred_ids)
        )
    idfp = n_pred - idtp
    idfn = n_gt - idtp

    mota = 1.0 - (n_misses + n_false_positives + n_id_switches) / n_gt if n_gt else None
    motp = iou_sum / n_matches if n_matches else None
    idf1_denominator = n_gt + n_pred
    idf1 = 2.0 * idtp / idf1_denominator if idf1_denominator else None
    idp = idtp / n_pred if n_pred else None
    idr = idtp / n_gt if n_gt else None
    idsw_rate = n_id_switches / len(gt_ids) if gt_ids else None

    return TrackingMetrics(
        iou_threshold=iou_threshold,
        n_frames=len(frames),
        n_gt_detections=n_gt,
        n_pred_detections=n_pred,
        n_matches=n_matches,
        n_misses=n_misses,
        n_false_positives=n_false_positives,
        n_id_switches=n_id_switches,
        n_gt_ids=len(gt_ids),
        n_pred_ids=len(pred_ids),
        n_fragmentations=n_fragmentations,
        idtp=idtp,
        idfp=idfp,
        idfn=idfn,
        mota=mota,
        motp=motp,
        idf1=idf1,
        idp=idp,
        idr=idr,
        idsw_rate=idsw_rate,
    )


def load_mot_file(
    path: str | Path,
    *,
    is_ground_truth: bool = False,
    min_confidence: float = 0.0,
    frame_offset: int = 0,
) -> list[MotBox]:
    """Charge un fichier MOTChallenge (``frame,id,left,top,width,height,conf,...``).

    ``frame_offset`` est retire a la colonne ``frame`` : un GT MOT est souvent
    indexe a partir de 1 alors que ``tracks.parquet`` part de 0. Pour un GT, les
    lignes ``conf <= 0`` et ``id < 0`` sont des regions a ignorer et sont
    ecartees ; pour des predictions, ``conf < min_confidence`` est ecarte.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"fichier MOT introuvable : {target}")

    boxes: list[MotBox] = []
    for line_number, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.replace(",", " ").split()
        if len(fields) < 6:
            raise ValueError(
                f"{target}:{line_number} : 6 colonnes minimum attendues, recu {len(fields)}"
            )
        try:
            frame_idx = int(float(fields[0])) - frame_offset
            track_id = int(float(fields[1]))
            left, top, width, height = (float(value) for value in fields[2:6])
            confidence = float(fields[6]) if len(fields) >= 7 else 1.0
        except ValueError as error:
            raise ValueError(f"{target}:{line_number} : valeur non numerique ({error})") from error
        if track_id < 0:
            continue
        if is_ground_truth and confidence <= 0.0:
            continue
        if not is_ground_truth and confidence < min_confidence:
            continue
        if width <= 0.0 or height <= 0.0:
            raise ValueError(f"{target}:{line_number} : largeur/hauteur non positives")
        boxes.append(
            MotBox(
                frame_idx=frame_idx,
                track_id=track_id,
                bbox=(left, top, left + width, top + height),
            )
        )
    boxes.sort(key=lambda box: (box.frame_idx, box.track_id))
    return boxes


def load_tracks_parquet(
    path: str | Path,
    *,
    min_confidence: float = 0.0,
) -> list[MotBox]:
    """Charge les predictions d'un run depuis ``tracks.parquet``.

    Colonnes requises : ``frame_idx``, ``track_id``, ``x1``, ``y1``, ``x2``,
    ``y2``. La colonne ``conf`` est optionnelle, mais filtree si presente.
    """
    import pandas as pd

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"tracks introuvables : {target}")
    frame = pd.read_parquet(target)
    required = {"frame_idx", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{target} : colonnes manquantes {sorted(missing)}")
    if "conf" in frame.columns:
        frame = frame[frame["conf"] >= min_confidence]

    boxes = [
        MotBox(
            frame_idx=int(row.frame_idx),
            track_id=int(row.track_id),
            bbox=(float(row.x1), float(row.y1), float(row.x2), float(row.y2)),
        )
        for row in frame.itertuples(index=False)
    ]
    boxes.sort(key=lambda box: (box.frame_idx, box.track_id))
    return boxes
