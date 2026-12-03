"""Lecteur guidé pour l'audit géométrique des segments de rayonnage.

Ouvre une fenêtre OpenCV sur les recadrages produits par
``audit_shelf_segment_geometry.py`` et enregistre une décision humaine par
segment. Aucune décision n'est inventée : une ligne vide reste ``pending``.

Commandes :

- ``C`` : segment confirmé (extrémités dans la tolérance)
- ``A`` : segment à ajuster
- ``X`` : arête non visible sur cette frame
- ``N`` / ``P`` : frame suivante / précédente
- ``R`` : effacer la décision du segment
- ``ESC`` / ``Q`` : sauvegarder et quitter
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from shopsight.foot_point import read_csv_rows, write_csv_rows
from shopsight.geometry import load_shelf_segment_set

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_DIR = (
    ROOT / "runs" / "20261201T101244Z_becc10" / "human_validation" / "geometry_audit"
)
DEFAULT_REVIEW_CSV = DEFAULT_AUDIT_DIR / "geometry_audit_review.csv"
DEFAULT_OUTPUT = DEFAULT_AUDIT_DIR / "geometry_audit_decisions.csv"
DEFAULT_SEGMENTS = ROOT / "config" / "shelf_segments_reel.json"

WINDOW_NAME = "ShopSight - audit geometrie"
PANEL_WIDTH = 360
MAX_IMAGE_WIDTH = 900
MAX_IMAGE_HEIGHT = 650

PANEL_BG = (245, 245, 245)
PANEL_TEXT = (25, 25, 25)
PANEL_MUTED = (95, 95, 95)
LINE_COLOR = (255, 0, 200)
DECISION_COLUMNS = (
    "segment_id",
    "zone_layer",
    "zone_id",
    "frame_idx",
    "decision",
    "endpoint_error_px",
    "reviewer",
    "review_date",
    "note",
)
DECISION_LABELS = {
    "": "en attente",
    "confirmed": "confirme",
    "adjust": "a ajuster",
    "not_visible": "non visible",
}
DECISION_COLORS = {
    "": (0, 0, 200),
    "confirmed": (0, 140, 0),
    "adjust": (0, 120, 220),
    "not_visible": (120, 120, 120),
}


def group_by_segment(
    rows: list[dict[str, str]],
) -> list[tuple[str, list[dict[str, str]]]]:
    """Regroupe les lignes par segment, en conservant l'ordre d'apparition."""
    order: list[str] = []
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        segment_id = str(row.get("segment_id", "")).strip()
        if not segment_id:
            continue
        if segment_id not in grouped:
            grouped[segment_id] = []
            order.append(segment_id)
        grouped[segment_id].append(row)
    return [(segment_id, grouped[segment_id]) for segment_id in order]


def fit_scale(
    width: int,
    height: int,
    *,
    max_width: int = MAX_IMAGE_WIDTH,
    max_height: int = MAX_IMAGE_HEIGHT,
) -> float:
    """Échelle qui fait tenir l'image dans la zone d'affichage, sans la déformer."""
    if width <= 0 or height <= 0:
        raise ValueError(f"dimensions invalides : {width}x{height}")
    if max_width <= 0 or max_height <= 0:
        raise ValueError(f"zone d'affichage invalide : {max_width}x{max_height}")
    return min(max_width / width, max_height / height)


def dashed_segments(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    dash: float = 11.0,
    gap: float = 7.0,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Découpe un trait en pointillés pour laisser voir l'arête dessous."""
    if dash <= 0.0 or gap <= 0.0:
        raise ValueError("pointillés invalides")
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0.0:
        return []
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pieces: list[tuple[tuple[int, int], tuple[int, int]]] = []
    position = 0.0
    while position < length:
        piece_end = min(position + dash, length)
        pieces.append(
            (
                (int(round(x1 + ux * position)), int(round(y1 + uy * position))),
                (int(round(x1 + ux * piece_end)), int(round(y1 + uy * piece_end))),
            )
        )
        position += dash + gap
    return pieces


def to_display(
    x: float,
    y: float,
    *,
    crop_x1: int,
    crop_y1: int,
    crop_x2: int,
    crop_y2: int,
    display_width: int,
    display_height: int,
) -> tuple[int, int]:
    """Convertit une coordonnée originale en coordonnée de la fenêtre."""
    span_x = max(crop_x2 - crop_x1, 1)
    span_y = max(crop_y2 - crop_y1, 1)
    px = int(round((x - crop_x1) * display_width / span_x))
    py = int(round((y - crop_y1) * display_height / span_y))
    px = max(0, min(display_width - 1, px))
    py = max(0, min(display_height - 1, py))
    return px, py


def _put(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    color: tuple[int, int, int] = PANEL_TEXT,
    scale: float = 0.44,
    thickness: int = 1,
) -> None:
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
        cv2.LINE_AA,
    )


def _draw_panel(
    canvas: np.ndarray,
    *,
    segment_id: str,
    zone_layer: str,
    zone_id: str,
    frame_idx: str,
    frame_position: int,
    frame_total: int,
    segment_position: int,
    segment_total: int,
    tolerance: str,
    decision: str,
    reviewer: str,
    message: str,
) -> None:
    x0 = canvas.shape[1] - PANEL_WIDTH
    cv2.rectangle(canvas, (x0, 0), (canvas.shape[1], canvas.shape[0]), PANEL_BG, -1)
    cv2.line(canvas, (x0, 0), (x0, canvas.shape[0]), (170, 170, 170), 1)
    left = x0 + 18
    _put(canvas, "SHOP SIGHT - AUDIT GEOMETRIE", left, 30, scale=0.5, thickness=1)
    _put(
        canvas,
        f"Segment {segment_position + 1}/{segment_total} : {segment_id}",
        left, 60, scale=0.48,
    )
    _put(
        canvas,
        f"zone {zone_layer} / {zone_id}",
        left, 82, color=PANEL_MUTED, scale=0.4,
    )
    _put(
        canvas,
        f"frame {frame_idx}  ({frame_position + 1}/{frame_total})",
        left, 104, color=PANEL_MUTED, scale=0.4,
    )
    _put(canvas, f"tolerance : {tolerance} px", left, 126, scale=0.42)
    _put(canvas, "cercles = extremites du segment", left, 150, color=PANEL_MUTED, scale=0.38)
    _put(canvas, "trait pointille = segment", left, 170, color=PANEL_MUTED, scale=0.38)
    _put(
        canvas,
        f"decision : {DECISION_LABELS.get(decision, decision)}",
        left, 204, color=DECISION_COLORS.get(decision, PANEL_TEXT), scale=0.5,
    )
    if reviewer:
        _put(canvas, f"relecteur : {reviewer}", left, 226, color=PANEL_MUTED, scale=0.38)
    _put(canvas, "C = confirme   A = a ajuster", left, 266, scale=0.42)
    _put(canvas, "X = non visible", left, 288, scale=0.42)
    _put(canvas, "N / P = frame suivante / precedente", left, 322, color=PANEL_MUTED, scale=0.38)
    _put(canvas, "R = effacer la decision", left, 342, color=PANEL_MUTED, scale=0.38)
    _put(canvas, "ESC / Q = sauvegarder et quitter", left, 362, color=PANEL_MUTED, scale=0.38)
    if message:
        for offset, line in enumerate(message.split("\n")[:4]):
            _put(canvas, line, left, 404 + offset * 20, color=(0, 0, 200), scale=0.38)


def _draw_overlay(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    for piece_start, piece_end in dashed_segments(start, end):
        cv2.line(canvas, piece_start, piece_end, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(canvas, piece_start, piece_end, LINE_COLOR, 2, cv2.LINE_AA)
    for point in (start, end):
        cv2.circle(canvas, point, 9, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, point, 9, LINE_COLOR, 1, cv2.LINE_AA)


def _load_decisions(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    return {
        str(row.get("segment_id", "")).strip(): row
        for row in read_csv_rows(path)
        if str(row.get("segment_id", "")).strip()
    }


def _save_decisions(
    path: Path,
    order: list[str],
    decisions: dict[str, dict[str, str]],
) -> None:
    rows: list[dict[str, str]] = []
    for segment_id in order:
        existing = decisions.get(segment_id, {})
        rows.append(
            {
                "segment_id": segment_id,
                "zone_layer": str(existing.get("zone_layer", "")),
                "zone_id": str(existing.get("zone_id", "")),
                "frame_idx": str(existing.get("frame_idx", "")),
                "decision": str(existing.get("decision", "")),
                "endpoint_error_px": str(existing.get("endpoint_error_px", "")),
                "reviewer": str(existing.get("reviewer", "")),
                "review_date": str(existing.get("review_date", "")),
                "note": str(existing.get("note", "")),
            }
        )
    write_csv_rows(path, DECISION_COLUMNS, rows)


def _video_size(
    rows: list[dict[str, str]],
    *,
    fallback: tuple[int, int] = (634, 360),
) -> tuple[int, int]:
    """Retrouve la résolution vidéo depuis une image plein cadre de la fiche."""
    for row in rows:
        path = Path(str(row.get("full_image_path", "")))
        if not path.is_file():
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        return width, height
    return fallback


def _segment_endpoints(
    segments_path: Path,
    *,
    width: int,
    height: int,
) -> dict[str, tuple[float, float, float, float]]:
    segment_set = load_shelf_segment_set(segments_path, width=width, height=height)
    endpoints: dict[str, tuple[float, float, float, float]] = {}
    for segment in segment_set.segments:
        if not segment.publishable:
            continue
        coordinates = segment.coordinates_px(width, height)
        endpoints[segment.segment_id] = (
            coordinates["x1"],
            coordinates["y1"],
            coordinates["x2"],
            coordinates["y2"],
        )
    return endpoints


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Afficher les crops d'audit geometrique et enregistrer les decisions."
    )
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--reviewer", default="SABIT Nacera")
    parser.add_argument("--review-date", default="03/12/2026")
    args = parser.parse_args()

    if not args.review_csv.is_file():
        parser.error(f"fiche d'audit introuvable : {args.review_csv}")
    rows = read_csv_rows(args.review_csv)
    grouped = group_by_segment(rows)
    if not grouped:
        parser.error(f"aucun segment dans {args.review_csv}")

    first = grouped[0][1][0]
    try:
        crop_width = int(str(first.get("crop_x2", ""))) - int(str(first.get("crop_x1", "")))
        crop_height = int(str(first.get("crop_y2", ""))) - int(str(first.get("crop_y1", "")))
    except ValueError:
        crop_width = crop_height = 0
    if crop_width <= 0 or crop_height <= 0:
        parser.error("bornes de recadrage invalides dans la fiche d'audit")

    # La fiche ne stocke pas la résolution vidéo : on la lit sur une image plein
    # cadre, avec la résolution connue du run en secours.
    video_width, video_height = _video_size(rows)
    endpoints = _segment_endpoints(args.segments, width=video_width, height=video_height)

    decisions = _load_decisions(args.output)
    order = [segment_id for segment_id, _ in grouped]
    index = next(
        (position for position, segment_id in enumerate(order) if not decisions.get(segment_id)),
        0,
    )
    frame_index = 0
    message = ""

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW_NAME, 48, 48)
    while 0 <= index < len(grouped):
        segment_id, segment_rows = grouped[index]
        frame_index = max(0, min(frame_index, len(segment_rows) - 1))
        row = segment_rows[frame_index]
        crop_path = Path(str(row.get("crop_image_path", "")))
        crop = cv2.imread(str(crop_path))
        if crop is None:
            print(f"[ERREUR] image illisible : {crop_path}")
            return 1
        crop_height, crop_width = crop.shape[:2]
        scale = fit_scale(crop_width, crop_height)
        display_width = max(1, int(round(crop_width * scale)))
        display_height = max(1, int(round(crop_height * scale)))
        image = cv2.resize(
            crop, (display_width, display_height), interpolation=cv2.INTER_AREA
        )

        canvas_height = max(display_height, 470)
        canvas = np.full(
            (canvas_height, display_width + PANEL_WIDTH, 3), PANEL_BG, dtype=np.uint8
        )
        canvas[:display_height, :display_width] = image

        try:
            crop_x1 = int(str(row.get("crop_x1", "")))
            crop_y1 = int(str(row.get("crop_y1", "")))
            crop_x2 = int(str(row.get("crop_x2", "")))
            crop_y2 = int(str(row.get("crop_y2", "")))
        except ValueError:
            parser.error("bornes de recadrage invalides")
        endpoint = endpoints.get(segment_id)
        if endpoint is not None:
            start = to_display(
                endpoint[0], endpoint[1],
                crop_x1=crop_x1, crop_y1=crop_y1,
                crop_x2=crop_x2, crop_y2=crop_y2,
                display_width=display_width, display_height=display_height,
            )
            end = to_display(
                endpoint[2], endpoint[3],
                crop_x1=crop_x1, crop_y1=crop_y1,
                crop_x2=crop_x2, crop_y2=crop_y2,
                display_width=display_width, display_height=display_height,
            )
            _draw_overlay(canvas[:display_height, :display_width], start, end)

        current = decisions.get(segment_id, {})
        _draw_panel(
            canvas,
            segment_id=segment_id,
            zone_layer=str(row.get("zone_layer", "")),
            zone_id=str(row.get("zone_id", "")),
            frame_idx=str(row.get("frame_idx", "")),
            frame_position=frame_index,
            frame_total=len(segment_rows),
            segment_position=index,
            segment_total=len(grouped),
            tolerance=str(row.get("tolerance_px", "")),
            decision=str(current.get("decision", "")),
            reviewer=str(current.get("reviewer", "") or args.reviewer),
            message=message,
        )
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("n"), ord("N"), 83):
            frame_index = min(len(segment_rows) - 1, frame_index + 1)
            message = ""
            continue
        if key in (ord("p"), ord("P"), 81):
            frame_index = max(0, frame_index - 1)
            message = ""
            continue
        if key in (ord("r"), ord("R")):
            decisions.pop(segment_id, None)
            _save_decisions(args.output, order, decisions)
            message = "Decision effacee."
            continue
        if key in (ord("c"), ord("C"), ord("a"), ord("A"), ord("x"), ord("X")):
            decision = {
                ord("c"): "confirmed",
                ord("C"): "confirmed",
                ord("a"): "adjust",
                ord("A"): "adjust",
                ord("x"): "not_visible",
                ord("X"): "not_visible",
            }[key]
            decisions[segment_id] = {
                "segment_id": segment_id,
                "zone_layer": str(row.get("zone_layer", "")),
                "zone_id": str(row.get("zone_id", "")),
                "frame_idx": str(row.get("frame_idx", "")),
                "decision": decision,
                "endpoint_error_px": str(current.get("endpoint_error_px", "")),
                "reviewer": args.reviewer,
                "review_date": args.review_date,
                "note": str(current.get("note", "")),
            }
            _save_decisions(args.output, order, decisions)
            message = f"Enregistre : {DECISION_LABELS[decision]} ({segment_id})."
            index += 1
            frame_index = 0
            continue
        if key in (27, ord("q"), ord("Q")):
            _save_decisions(args.output, order, decisions)
            cv2.destroyAllWindows()
            _print_summary(order, decisions, args.output)
            return 0

    _save_decisions(args.output, order, decisions)
    cv2.destroyAllWindows()
    _print_summary(order, decisions, args.output)
    return 0


def _print_summary(
    order: list[str],
    decisions: dict[str, dict[str, str]],
    output_path: Path,
) -> None:
    counts: dict[str, int] = {}
    for segment_id in order:
        decision = str(decisions.get(segment_id, {}).get("decision", "")).strip()
        counts[decision] = counts.get(decision, 0) + 1
    print(f"[OK] Decisions : {output_path}")
    for decision in ("confirmed", "adjust", "not_visible", ""):
        if decision in counts:
            label = DECISION_LABELS.get(decision, decision)
            print(f"  {label}: {counts[decision]}")
    pending = [segment_id for segment_id in order if not decisions.get(segment_id)]
    if pending:
        print(f"[INFO] A revoir : {', '.join(pending)}")


if __name__ == "__main__":
    raise SystemExit(main())
