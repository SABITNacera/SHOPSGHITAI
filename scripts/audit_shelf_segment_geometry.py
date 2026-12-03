"""Génère un pack d'audit visuel de la géométrie des segments de rayonnage.

L'audit est indépendant du point de mesure de la personne : il vérifie seulement
que les extrémités du segment suivent l'arête réelle du rayonnage. Le script
produit une vue plein cadre, un recadrage agrandi par segment et une fiche CSV
à remplir par un humain. Aucune conclusion n'est écrite automatiquement.

Exemple :

    python scripts/audit_shelf_segment_geometry.py \
        --segment-ids Reyon_c \
        --frames 26,213,656,1020,1266

Sorties par défaut dans
``runs/20261201T101244Z_becc10/human_validation/geometry_audit``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from shopsight.geometry import ShelfSegmentGeometry, load_shelf_segment_set

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEGMENTS = ROOT / "config" / "shelf_segments_reel.json"
DEFAULT_VIDEO = ROOT / "legacy" / "cctv_heatmap" / "HD_CCTV.mp4"
DEFAULT_OUTPUT = (
    ROOT / "runs" / "20261201T101244Z_becc10" / "human_validation" / "geometry_audit"
)
DEFAULT_FRAMES = "26,213,656,1020,1266"

# Couleurs BGR, stables par ordre de segment.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 165, 255),
    (0, 220, 0),
    (255, 160, 0),
    (255, 0, 200),
    (0, 255, 255),
    (200, 120, 255),
    (120, 255, 0),
)

AUDIT_COLUMNS = (
    "segment_id",
    "zone_layer",
    "zone_id",
    "frame_idx",
    "full_image_path",
    "crop_image_path",
    "crop_x1",
    "crop_y1",
    "crop_x2",
    "crop_y2",
    "scale",
    "tolerance_px",
    "endpoint_error_px",
    "within_tolerance",
    "decision",
    "reviewer",
    "review_date",
    "note",
)


def parse_frame_indices(value: str, *, frame_count: int | None = None) -> list[int]:
    """Convertit ``"26, 213"`` en liste d'entiers positifs uniques et ordonnés."""
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        raise ValueError("aucune frame fournie")
    frames: list[int] = []
    for part in parts:
        try:
            frame = int(part)
        except ValueError as error:
            raise ValueError(f"frame invalide : {part!r}") from error
        if frame < 0:
            raise ValueError(f"frame négative interdite : {frame}")
        if frame_count is not None and frame >= frame_count:
            raise ValueError(
                f"frame {frame} hors de la vidéo (0..{frame_count - 1})"
            )
        if frame not in frames:
            frames.append(frame)
    return frames


def tolerance_px(width: int, height: int, ratio: float) -> float:
    """Tolérance en pixels proportionnelle à la diagonale de l'image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"dimensions invalides : {width}x{height}")
    if not (0.0 < float(ratio) <= 0.5):
        raise ValueError(f"ratio de tolérance invalide : {ratio}")
    return math.hypot(width, height) * float(ratio)


def crop_window(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    *,
    margin_ratio: float = 0.75,
    min_margin: float = 40.0,
) -> tuple[int, int, int, int]:
    """Fenêtre de recadrage autour du segment, bornée à l'image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"dimensions invalides : {width}x{height}")
    if margin_ratio < 0.0 or min_margin < 0.0:
        raise ValueError("marge négative interdite")
    left, right = sorted((float(x1), float(x2)))
    top, bottom = sorted((float(y1), float(y2)))
    margin = max(float(min_margin), float(margin_ratio) * max(right - left, bottom - top, 1.0))
    cx1 = max(0, int(math.floor(left - margin)))
    cy1 = max(0, int(math.floor(top - margin)))
    cx2 = min(width, int(math.ceil(right + margin)))
    cy2 = min(height, int(math.ceil(bottom + margin)))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        raise ValueError("fenêtre de recadrage vide")
    return cx1, cy1, cx2, cy2


def _segment_pixels(
    segment: ShelfSegmentGeometry, width: int, height: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    coordinates = segment.coordinates_px(width, height)
    start = (int(round(coordinates["x1"])), int(round(coordinates["y1"])))
    end = (int(round(coordinates["x2"])), int(round(coordinates["y2"])))
    return start, end


def _draw_segment(
    image: np.ndarray,
    segment: ShelfSegmentGeometry,
    width: int,
    height: int,
    color: tuple[int, int, int],
    *,
    filled_endpoints: bool,
) -> None:
    start, end = _segment_pixels(segment, width, height)
    thickness = 1 if not filled_endpoints else 2
    cv2.line(image, start, end, color, thickness, cv2.LINE_AA)
    radius = 4 if not filled_endpoints else 5
    if filled_endpoints:
        cv2.circle(image, start, radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, end, radius, color, -1, cv2.LINE_AA)
    else:
        cv2.circle(image, start, radius, color, 1, cv2.LINE_AA)
        cv2.circle(image, end, radius, color, 1, cv2.LINE_AA)
    midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
    origin = (midpoint[0] + 6, midpoint[1] - 6)
    cv2.putText(
        image, segment.segment_id, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 0, 0), 3, cv2.LINE_AA,
    )
    cv2.putText(
        image, segment.segment_id, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        color, 1, cv2.LINE_AA,
    )


def _resize(image: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 0:
        raise ValueError(f"échelle invalide : {scale}")
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"encodage PNG impossible : {path}")
    path.write_bytes(buffer.tobytes())


def _protocol_lines(
    *,
    width: int,
    height: int,
    tolerance: float,
    tolerance_ratio: float,
    frames: list[int],
    segment_ids: list[str],
) -> list[str]:
    return [
        "# Audit géométrique des segments de rayonnage",
        "",
        "Objectif : vérifier que les extrémités de chaque segment suivent l'arête",
        "réelle du rayonnage, **indépendamment du point de mesure de la personne**.",
        "",
        f"- Résolution : {width}x{height}",
        f"- Tolérance : {tolerance:.2f} px ({tolerance_ratio:.0%} de la diagonale)",
        f"- Frames auditées : {', '.join(str(frame) for frame in frames)}",
        f"- Segments : {', '.join(segment_ids)}",
        "",
        "## Mode d'emploi",
        "",
        "1. Ouvrir l'image de recadrage `crop_*` : elle est agrandie, et le segment",
        "   est dessiné avec un trait fin et un cercle à chaque extrémité.",
        "2. Vérifier que les deux cercles tombent sur l'arête du meuble et que le",
        "   trait suit cette arête.",
        "3. Remplir `endpoint_error_px` : écart maximal estimé entre un cercle et",
        "   l'arête, en pixels **de l'image d'origine** (diviser par `scale` si la",
        "   mesure est faite sur le recadrage).",
        "4. Renseigner `decision` :",
        "   - `confirmed` : les deux extrémités sont dans la tolérance ;",
        "   - `adjust` : au moins une extrémité est hors tolérance ; noter dans",
        "     `note` la correction proposée en coordonnées normalisées ;",
        "   - `not_visible` : arête masquée sur cette frame, aucun jugement.",
        "5. Pour `adjust`, modifier `config/shelf_segments_reel.json`, produire une",
        "   nouvelle preuve visuelle, puis relancer cet audit.",
        "",
        "## Règles",
        "",
        "- Ne pas juger la personne ni le point `bottom-center` : cet audit ne",
        "  concerne que la ligne du rayonnage.",
        "- Ne pas inventer de coordonnées : un segment masqué reste `not_visible`.",
        "- Aucun résultat terrain n'est publié à partir de cet audit seul.",
        "",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Générer les overlays et la fiche d'audit géométrique des segments."
    )
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", default=DEFAULT_FRAMES)
    parser.add_argument(
        "--segment-ids",
        default="",
        help="Liste de segments à auditer (vide = tous les segments publiables).",
    )
    parser.add_argument("--tolerance-ratio", type=float, default=0.02)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--crop-margin-ratio", type=float, default=0.75)
    parser.add_argument("--min-margin", type=float, default=40.0)
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"vidéo introuvable : {args.video}")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error(f"vidéo illisible : {args.video}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    try:
        frames = parse_frame_indices(args.frames, frame_count=frame_count)
    except ValueError as error:
        parser.error(str(error))
    if not frames:
        parser.error("aucune frame à auditer")

    segment_set = load_shelf_segment_set(args.segments, width=width, height=height)
    publishable = [segment for segment in segment_set.segments if segment.publishable]
    if not publishable:
        parser.error("aucun segment publiable dans la configuration")

    requested = [item.strip() for item in args.segment_ids.split(",") if item.strip()]
    if requested:
        by_id = {segment.segment_id: segment for segment in publishable}
        missing = [item for item in requested if item not in by_id]
        if missing:
            parser.error(f"segments inconnus ou non publiables : {', '.join(missing)}")
        selected = [by_id[item] for item in requested]
    else:
        selected = publishable

    tolerance = tolerance_px(width, height, args.tolerance_ratio)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error(f"vidéo illisible : {args.video}")

    rows: list[dict[str, str]] = []
    try:
        for frame_idx in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok or frame is None:
                parser.error(f"lecture impossible de la frame {frame_idx}")

            overview = frame.copy()
            for index, segment in enumerate(publishable):
                _draw_segment(
                    overview, segment, width, height,
                    PALETTE[index % len(PALETTE)], filled_endpoints=True,
                )
            overview_path = output_dir / f"full_frame_{frame_idx:04d}.png"
            _write_png(overview_path, overview)

            for index, segment in enumerate(selected):
                start, end = _segment_pixels(segment, width, height)
                cx1, cy1, cx2, cy2 = crop_window(
                    start[0], start[1], end[0], end[1], width, height,
                    margin_ratio=args.crop_margin_ratio,
                    min_margin=args.min_margin,
                )
                target = frame.copy()
                _draw_segment(
                    target, segment, width, height,
                    PALETTE[index % len(PALETTE)], filled_endpoints=False,
                )
                crop = target[cy1:cy2, cx1:cx2]
                crop = _resize(crop, args.scale)
                crop_path = output_dir / f"crop_{segment.segment_id}_frame_{frame_idx:04d}.png"
                _write_png(crop_path, crop)
                rows.append(
                    {
                        "segment_id": segment.segment_id,
                        "zone_layer": segment.zone_layer,
                        "zone_id": str(segment.zone_id),
                        "frame_idx": str(frame_idx),
                        "full_image_path": str(overview_path),
                        "crop_image_path": str(crop_path),
                        "crop_x1": str(cx1),
                        "crop_y1": str(cy1),
                        "crop_x2": str(cx2),
                        "crop_y2": str(cy2),
                        "scale": str(args.scale),
                        "tolerance_px": f"{tolerance:.2f}",
                        "endpoint_error_px": "",
                        "within_tolerance": "",
                        "decision": "",
                        "reviewer": "",
                        "review_date": "",
                        "note": "",
                    }
                )
    finally:
        capture.release()

    review_path = output_dir / "geometry_audit_review.csv"
    with review_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video": str(args.video),
        "segments_config": str(args.segments),
        "width": width,
        "height": height,
        "frames": frames,
        "segment_ids": [segment.segment_id for segment in selected],
        "tolerance_ratio": args.tolerance_ratio,
        "tolerance_px": round(tolerance, 2),
        "scale": args.scale,
        "crop_margin_ratio": args.crop_margin_ratio,
        "min_margin": args.min_margin,
        "review_csv": str(review_path),
        "status": "PENDING",
    }
    manifest_path = output_dir / "geometry_audit_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    protocol_path = output_dir / "geometry_audit_protocol.md"
    protocol_path.write_text(
        "\n".join(
            _protocol_lines(
                width=width,
                height=height,
                tolerance=tolerance,
                tolerance_ratio=args.tolerance_ratio,
                frames=frames,
                segment_ids=[segment.segment_id for segment in selected],
            )
        ),
        encoding="utf-8",
    )

    print(f"[OK] Fiche de revue : {review_path}")
    print(f"[OK] Manifeste      : {manifest_path}")
    print(f"[OK] Protocole      : {protocol_path}")
    print(f"[OK] Images         : {output_dir}")
    print(
        f"  {len(frames)} frame(s), {len(selected)} segment(s), "
        f"tolérance {tolerance:.2f} px ({args.tolerance_ratio:.0%} diagonale)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
