"""Persistance de la configuration multi-segments dessinée à la souris.

Les coordonnées sont normalisées ``0..1`` au moment de l'enregistrement. Deux
étapes distinctes sont conservées : la validation géométrique automatique est
déduite des points cliqués, tandis que la confirmation visuelle est une action
explicite de l'auteur, enregistrée avec une note et une preuve image.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shopsight.geometry import GeometryValidationError, validate_shelf_segment_set

EVIDENCE_SUFFIX = "_evidence.png"


def evidence_path_for_segment_set(config_path: str | Path) -> Path:
    """Image de preuve commune à la configuration de segments.

    Le chemin est rendu absolu : ``load_shelf_segment_set()`` résout les chemins
    relatifs *par rapport au JSON*, ce qui doublerait un préfixe relatif déjà
    présent dans la référence enregistrée à l'annotation.
    """
    target = Path(config_path).resolve()
    return target.with_name(f"{target.stem}{EVIDENCE_SUFFIX}")


def normalize_point(point: Sequence[float], *, width: int, height: int) -> tuple[float, float]:
    """Convertit un clic pixels en coordonnées normalisées dans ``[0, 1]``."""
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d'image invalides : {width}x{height}")
    x = min(max(float(point[0]), 0.0), float(width)) / width
    y = min(max(float(point[1]), 0.0), float(height)) / height
    return round(x, 6), round(y, 6)


def draw_segments(
    frame: np.ndarray,
    segments: Sequence[dict[str, Any]],
    draft: Sequence[Sequence[float]] | None = None,
    *,
    active_id: str | None = None,
) -> np.ndarray:
    """Dessine tous les segments et le brouillon sur une copie de la frame."""
    rendered = frame.copy()
    height, width = rendered.shape[:2]
    for entry in segments:
        coordinates = [entry.get(name) for name in ("x1", "y1", "x2", "y2")]
        if any(value is None for value in coordinates):
            continue
        x1, y1, x2, y2 = (float(value) for value in coordinates)
        point1 = (int(round(x1 * width)), int(round(y1 * height)))
        point2 = (int(round(x2 * width)), int(round(y2 * height)))
        if entry.get("visual_confirmed") and entry.get("geometry_valid"):
            color = (0, 220, 0)
        elif entry.get("geometry_valid"):
            color = (0, 220, 255)
        else:
            color = (0, 0, 220)
        thickness = 4 if entry.get("segment_id") == active_id else 2
        cv2.line(rendered, point1, point2, color, thickness, cv2.LINE_AA)
        cv2.circle(rendered, point1, 6, color, -1, cv2.LINE_AA)
        cv2.circle(rendered, point2, 6, color, -1, cv2.LINE_AA)
    if draft and len(draft) == 2:
        point1 = (int(round(float(draft[0][0]))), int(round(float(draft[0][1]))))
        point2 = (int(round(float(draft[1][0]))), int(round(float(draft[1][1]))))
        cv2.line(rendered, point1, point2, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(rendered, point1, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(rendered, point2, 7, (0, 0, 255), -1, cv2.LINE_AA)
    return rendered


def build_segment_entry(
    segment_id: str,
    *,
    zone_layer: str,
    zone_id: int,
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
    evidence_path: str | Path,
    d_ref: float | None = None,
) -> dict[str, Any]:
    """Construit un segment géométriquement valide, non encore confirmé."""
    if len(points) != 2:
        raise GeometryValidationError("un segment exige exactement deux extrémités")
    x1, y1 = normalize_point(points[0], width=width, height=height)
    x2, y2 = normalize_point(points[1], width=width, height=height)
    if (x1, y1) == (x2, y2):
        raise GeometryValidationError("les deux extrémités du segment doivent être distinctes")
    return {
        "segment_id": segment_id,
        "zone_layer": zone_layer,
        "zone_id": zone_id,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "geometry_valid": True,
        "visual_confirmed": False,
        "visual_evidence_ref": str(evidence_path),
        "visual_confirmation_note": None,
        "d_ref": d_ref,
    }


def save_segment_set(
    config_path: str | Path,
    frame: np.ndarray,
    segments: Sequence[dict[str, Any]],
    *,
    source_image: str | Path | None = None,
    evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Écrit l'image de preuve puis la configuration validée."""
    target = Path(config_path)
    evidence = Path(evidence_path) if evidence_path is not None else evidence_path_for_segment_set(target)
    height, width = frame.shape[:2]
    evidence.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(evidence), draw_segments(frame, segments)):
        raise OSError(f"impossible d'ecrire la preuve visuelle : {evidence}")

    payload: dict[str, Any] = {
        "version": 1,
        "video_width": width,
        "video_height": height,
        "source_image": (
            str(Path(source_image).resolve()) if source_image is not None else None
        ),
        "segments": list(segments),
    }
    validate_shelf_segment_set(payload, width=width, height=height)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _load_payload(config_path: str | Path) -> tuple[Path, dict[str, Any]]:
    target = Path(config_path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GeometryValidationError(f"configuration de segments invalide : {target}")
    return target, payload


def confirm_segment(
    config_path: str | Path,
    segment_id: str,
    note: str,
) -> dict[str, Any]:
    """Enregistre la confirmation visuelle explicite d'un segment."""
    target, payload = _load_payload(config_path)
    matches = [entry for entry in payload["segments"] if entry.get("segment_id") == segment_id]
    if len(matches) != 1:
        raise GeometryValidationError(f"segment introuvable : {segment_id}")
    if not note.strip():
        raise GeometryValidationError("la confirmation visuelle exige une note explicite")
    matches[0]["visual_confirmed"] = True
    matches[0]["visual_confirmation_note"] = note.strip()
    entry = matches[0]
    evidence = entry.get("visual_evidence_ref")
    if not evidence or not Path(evidence).is_file():
        raise GeometryValidationError("confirmation impossible : preuve visuelle introuvable")
    validate_shelf_segment_set(payload, width=payload["video_width"], height=payload["video_height"])
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def remove_segment(config_path: str | Path, segment_id: str) -> dict[str, Any]:
    """Supprime un segment de la configuration, sans toucher aux autres."""
    target, payload = _load_payload(config_path)
    remaining = [entry for entry in payload["segments"] if entry.get("segment_id") != segment_id]
    if len(remaining) == len(payload["segments"]):
        raise GeometryValidationError(f"segment introuvable : {segment_id}")
    payload["segments"] = remaining
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_segment_payload(config_path: str | Path) -> list[dict[str, Any]]:
    """Lit les entrées de segments d'une configuration déjà validée."""
    _, payload = _load_payload(config_path)
    return [dict(entry) for entry in payload.get("segments", [])]
