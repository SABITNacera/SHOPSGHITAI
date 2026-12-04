"""Validation du pied réel cliqué par un humain.

Ce module ne remplace pas la validation visuelle des segments : il produit un
point de pied indépendant du ``bottom_center`` de la boîte englobante, puis
recalcule la distance aux segments publiables de la même zone. Aucune
coordonnée n'est inventée : sans clic humain, le point reste absent et aucune
distance n'est calculée.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from shopsight.geometry import (
    ShelfSegmentGeometry,
    ShelfSegmentSet,
    compute_zone_shelf_distance_from_point,
    project_to_normalized_segment,
)

FOOT_REVIEW_COLUMNS = (
    "sample_id",
    "frame_idx",
    "track_id",
    "evidence_path",
    "human_segment_id",
    "machine_segment_id",
    "image_width",
    "image_height",
    "human_foot_x",
    "human_foot_y",
    "foot_visible",
    "reviewer",
    "review_date",
    "review_note",
)

FOOT_RESULT_COLUMNS = (
    "sample_id",
    "frame_idx",
    "track_id",
    "human_segment_id",
    "machine_segment_id",
    "human_foot_x",
    "human_foot_y",
    "machine_point_x",
    "machine_point_y",
    "point_shift_px",
    "nearest_at_human_foot",
    "distance_px",
    "distance_norm_diag",
    "distance_to_human_segment_px",
    "distance_to_machine_segment_px",
    "comparison_at_foot",
    "machine_segment_source",
    "review_note",
)


@dataclass
class FootPointDraft:
    """État du clic de pied pour un échantillon, sans effet de bord fichier."""

    x: float | None = None
    y: float | None = None
    foot_visible: bool = True

    @property
    def has_point(self) -> bool:
        return self.x is not None and self.y is not None

    def place(self, x: float, y: float, *, width: int, height: int) -> None:
        """Enregistre un clic dans le plan image, borné aux pixels valides."""
        if width <= 0 or height <= 0:
            raise ValueError(f"dimensions d'image invalides : {width}x{height}")
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            raise ValueError("coordonnées de pied non finies")
        self.x = min(max(float(x), 0.0), float(width - 1))
        self.y = min(max(float(y), 0.0), float(height - 1))
        self.foot_visible = True

    def mark_not_visible(self) -> None:
        """Marque le pied comme non visible, sans inventer de coordonnées."""
        self.x = None
        self.y = None
        self.foot_visible = False

    def clear(self) -> None:
        """Efface le clic courant et remet l'état à « à annoter »."""
        self.x = None
        self.y = None
        self.foot_visible = True


def draw_foot_point(
    frame: np.ndarray,
    draft: FootPointDraft,
    *,
    original_point: tuple[float, float] | None = None,
    target_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Dessine la cible, le pied cliqué et le déplacement depuis le point machine.

    Aucun texte d'instruction n'est écrit dans l'image : il masquerait les
    clients. Les consignes restent dans le panneau latéral.
    """
    rendered = frame.copy()
    if target_box is not None:
        x1, y1, x2, y2 = (int(round(value)) for value in target_box)
        cv2.rectangle(
            rendered,
            (x1, y1),
            (x2, y2),
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
        axis_x = (x1 + x2) // 2
        cv2.line(
            rendered,
            (axis_x, max(0, y2)),
            (axis_x, rendered.shape[0] - 1),
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    if original_point is not None:
        ox, oy = (int(round(value)) for value in original_point)
        cv2.circle(rendered, (ox, oy), 5, (0, 0, 255), -1, cv2.LINE_AA)

    if not draft.has_point:
        return rendered

    px = int(round(float(draft.x)))
    py = int(round(float(draft.y)))
    if original_point is not None:
        cv2.line(
            rendered,
            (int(round(original_point[0])), int(round(original_point[1]))),
            (px, py),
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.drawMarker(
        rendered,
        (px, py),
        (0, 255, 0),
        cv2.MARKER_CROSS,
        18,
        2,
        cv2.LINE_AA,
    )
    cv2.circle(rendered, (px, py), 4, (0, 255, 0), -1, cv2.LINE_AA)
    return rendered


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Lit un CSV UTF-8 avec en-tête, sans modifier le fichier."""
    target = Path(path)
    with target.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Écrit un CSV stable, en créant le dossier parent si nécessaire."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_original_points(
    rows: Sequence[Mapping[str, str]],
    parquet_path: str | Path,
) -> dict[str, dict[str, float]]:
    """Retrouve le point machine d'origine de chaque échantillon.

    Le Parquet est optionnel : s'il est absent, aucun point n'est inventé et
    l'interface fonctionne sans repère machine.
    """
    target = Path(parquet_path)
    if not target.is_file():
        return {}
    frame = pd.read_parquet(
        target,
        columns=["frame_idx", "track_id", "point_x", "point_y"],
    )
    frame = frame.dropna(subset=["point_x", "point_y"]).drop_duplicates(
        subset=["frame_idx", "track_id"], keep="first"
    )
    lookup = {
        (int(row.frame_idx), int(row.track_id)): {
            "x": float(row.point_x),
            "y": float(row.point_y),
        }
        for row in frame.itertuples(index=False)
    }
    originals: dict[str, dict[str, float]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        try:
            key = (
                int(str(row.get("frame_idx", ""))),
                int(str(row.get("track_id", ""))),
            )
        except ValueError:
            continue
        if sample_id and key in lookup:
            originals[sample_id] = dict(lookup[key])
    return originals


def load_target_boxes(
    rows: Sequence[Mapping[str, str]],
    parquet_path: str | Path,
) -> dict[str, tuple[float, float, float, float]]:
    """Retrouve la boîte englobante de la personne cible de chaque échantillon.

    Le Parquet est optionnel : sans lui, l'interface n'affiche ni cadre ni guide.
    """
    target = Path(parquet_path)
    if not target.is_file():
        return {}
    frame = pd.read_parquet(
        target,
        columns=["frame_idx", "track_id", "x1", "y1", "x2", "y2"],
    )
    frame = frame.dropna(subset=["x1", "y1", "x2", "y2"]).drop_duplicates(
        subset=["frame_idx", "track_id"], keep="first"
    )
    lookup = {
        (int(row.frame_idx), int(row.track_id)): (
            float(row.x1),
            float(row.y1),
            float(row.x2),
            float(row.y2),
        )
        for row in frame.itertuples(index=False)
    }
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        try:
            key = (
                int(str(row.get("frame_idx", ""))),
                int(str(row.get("track_id", ""))),
            )
        except ValueError:
            continue
        if sample_id and key in lookup:
            boxes[sample_id] = lookup[key]
    return boxes


def foot_click_is_consistent(
    x: float,
    y: float,
    target_box: Sequence[float],
    *,
    min_tolerance_px: float = 60.0,
    width_factor: float = 1.5,
) -> bool:
    """Vérifie que le clic reste sur l'axe de la personne cible.

    Le cadre peut ne couvrir que le haut du corps : le pied doit donc être sous
    le bas de la boîte, avec une tolérance horizontale proportionnelle à sa
    largeur. Ce garde-fou empêche de valider le pied d'une autre personne.
    """
    x1, _y1, x2, y2 = (float(value) for value in target_box)
    center_x = (x1 + x2) / 2.0
    tolerance = max(min_tolerance_px, width_factor * max(0.0, x2 - x1))
    if abs(float(x) - center_x) > tolerance:
        return False
    return float(y) >= y2 - 5.0


def _format_coordinate(value: float | None) -> str:
    return "" if value is None else f"{float(value):.2f}"


def build_foot_point_rows(
    source_rows: Sequence[Mapping[str, str]],
    drafts: Mapping[str, FootPointDraft],
    image_sizes: Mapping[str, tuple[int, int]],
    *,
    reviewer: str = "",
    review_date: str = "",
) -> list[dict[str, str]]:
    """Transforme les clics en lignes de ``foot_point_review.csv``.

    Un échantillon non encore visité garde ``foot_visible`` vide : aucune
    coordonnée n'est fabriquée et il sera signalé comme ``not_annotated`` au
    recalcul.
    """
    rows: list[dict[str, str]] = []
    for source in source_rows:
        sample_id = str(source.get("sample_id", "")).strip()
        draft = drafts.get(sample_id, FootPointDraft())
        width, height = image_sizes.get(sample_id, (0, 0))
        if draft.foot_visible and draft.has_point:
            foot_visible = "yes"
        elif not draft.foot_visible:
            foot_visible = "no"
        else:
            foot_visible = ""
        rows.append(
            {
                "sample_id": sample_id,
                "frame_idx": str(source.get("frame_idx", "")),
                "track_id": str(source.get("track_id", "")),
                "evidence_path": str(source.get("evidence_path", "")),
                "human_segment_id": str(source.get("human_segment_id", "")),
                "machine_segment_id": str(source.get("machine_segment_id", "")),
                "image_width": str(width) if width else "",
                "image_height": str(height) if height else "",
                "human_foot_x": _format_coordinate(draft.x if draft.has_point else None),
                "human_foot_y": _format_coordinate(draft.y if draft.has_point else None),
                "foot_visible": foot_visible,
                "reviewer": str(source.get("reviewer", "") or reviewer),
                "review_date": str(source.get("review_date", "") or review_date),
                "review_note": str(source.get("review_note", "")),
            }
        )
    return rows


def _find_segment(
    segment_set: ShelfSegmentSet,
    segment_id: str,
) -> ShelfSegmentGeometry | None:
    return next(
        (segment for segment in segment_set.segments if segment.segment_id == segment_id),
        None,
    )


def resolve_machine_segment(
    active_segments: ShelfSegmentSet,
    machine_segment_id: str,
    *,
    archived_segments: ShelfSegmentSet | None = None,
) -> tuple[ShelfSegmentGeometry | None, str]:
    """Résout le segment machine et trace la configuration utilisée.

    Le segment machine sert uniquement à retrouver la zone. Un segment retiré de
    la configuration active peut être retrouvé dans l'archive datée fournie
    explicitement : la zone est alors celle de l'archive, mais les candidats
    restent les segments **actifs** de cette zone. Sans archive ou sans
    correspondance, aucune zone n'est inventée.
    """
    active = _find_segment(active_segments, machine_segment_id)
    if active is not None:
        return active, "active"
    if archived_segments is None:
        return None, "unresolved"
    archived = _find_segment(archived_segments, machine_segment_id)
    if archived is None:
        return None, "unresolved"
    return archived, "archived"


def _distance_to_segment(
    x: float,
    y: float,
    segment: ShelfSegmentGeometry,
    *,
    width: int,
    height: int,
) -> float | None:
    if not segment.publishable:
        return None
    distance, _ = project_to_normalized_segment(
        x, y, segment, width=width, height=height
    )
    return round(distance, 6)


def _format_distance(value: float | None) -> str:
    return "" if value is None else f"{float(value):.6f}"


def _foot_comparison(
    nearest: str | None, human_segment_id: str, machine_segment_id: str
) -> str:
    if nearest is None:
        return "no_publishable_segment"
    human_match = nearest == human_segment_id
    machine_match = nearest == machine_segment_id
    if human_match and machine_match:
        return "both_match"
    if human_match:
        return "human_only"
    if machine_match:
        return "machine_only"
    return "neither"


def recompute_foot_results(
    review_rows: Sequence[Mapping[str, str]],
    segment_set: ShelfSegmentSet,
    original_points: Mapping[str, Mapping[str, float | None]],
    *,
    archived_segments: ShelfSegmentSet | None = None,
) -> list[dict[str, str]]:
    """Recalcule la distance aux segments avec le pied cliqué.

    Le segment machine sert uniquement à retrouver la zone ; les candidats sont
    tous les segments publiables de cette zone **dans la configuration active**.
    Si le segment machine a été retiré de la configuration active, une archive
    datée peut fournir sa zone, tracée dans ``machine_segment_source``. Un pied
    non visible ou non annoté ne produit aucun chiffre ; un segment machine non
    résolu est signalé sans être remplacé.
    """
    results: list[dict[str, str]] = []
    for row in review_rows:
        sample_id = str(row.get("sample_id", "")).strip()
        human_segment_id = str(row.get("human_segment_id", "")).strip()
        machine_segment_id = str(row.get("machine_segment_id", "")).strip()
        visible = str(row.get("foot_visible", "")).strip().lower()
        base = {
            "sample_id": sample_id,
            "frame_idx": str(row.get("frame_idx", "")),
            "track_id": str(row.get("track_id", "")),
            "human_segment_id": human_segment_id,
            "machine_segment_id": machine_segment_id,
            "human_foot_x": str(row.get("human_foot_x", "")),
            "human_foot_y": str(row.get("human_foot_y", "")),
            "machine_point_x": "",
            "machine_point_y": "",
            "point_shift_px": "",
            "nearest_at_human_foot": "",
            "distance_px": "",
            "distance_norm_diag": "",
            "distance_to_human_segment_px": "",
            "distance_to_machine_segment_px": "",
            "comparison_at_foot": "not_annotated" if visible == "" else "foot_not_visible",
            "machine_segment_source": "not_evaluated",
            "review_note": str(row.get("review_note", "")),
        }
        if visible != "yes":
            results.append(base)
            continue

        machine_segment, source = resolve_machine_segment(
            segment_set,
            machine_segment_id,
            archived_segments=archived_segments,
        )
        base["machine_segment_source"] = source
        if machine_segment is None:
            base["comparison_at_foot"] = "machine_segment_unresolved"
            results.append(base)
            continue
        try:
            x = float(str(row.get("human_foot_x", "")))
            y = float(str(row.get("human_foot_y", "")))
            width = int(str(row.get("image_width", "")))
            height = int(str(row.get("image_height", "")))
        except ValueError as error:
            raise ValueError(
                f"coordonnées ou dimensions invalides pour {sample_id}"
            ) from error
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"coordonnées de pied non finies pour {sample_id}")
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise ValueError(f"pied hors image pour {sample_id} : {x}, {y}")

        candidates = segment_set.for_zone(
            machine_segment.zone_layer, machine_segment.zone_id
        )
        result = compute_zone_shelf_distance_from_point(
            x,
            y,
            candidates,
            width=width,
            height=height,
            zone_layer=machine_segment.zone_layer,
            zone_id=machine_segment.zone_id,
        )
        human_segment = _find_segment(segment_set, human_segment_id)
        original = original_points.get(sample_id)
        base.update(
            {
                "machine_point_x": (
                    _format_coordinate(original.get("x")) if original else ""
                ),
                "machine_point_y": (
                    _format_coordinate(original.get("y")) if original else ""
                ),
                "nearest_at_human_foot": result.shelf_nearest_id or "",
                "distance_px": _format_distance(result.distance_px),
                "distance_norm_diag": _format_distance(result.shelf_distance_norm),
                "distance_to_human_segment_px": _format_distance(
                    None
                    if human_segment is None
                    else _distance_to_segment(
                        x, y, human_segment, width=width, height=height
                    )
                ),
                "distance_to_machine_segment_px": _format_distance(
                    _distance_to_segment(
                        x, y, machine_segment, width=width, height=height
                    )
                ),
                "comparison_at_foot": _foot_comparison(
                    result.shelf_nearest_id, human_segment_id, machine_segment_id
                ),
            }
        )
        if original and original.get("x") is not None and original.get("y") is not None:
            shift = math.hypot(
                x - float(original["x"]), y - float(original["y"])
            )
            base["point_shift_px"] = f"{shift:.6f}"
        results.append(base)
    return results


def summarize_foot_results(rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Compteurs simples pour le rapport de recalcul."""
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("comparison_at_foot", "")).strip() or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts
