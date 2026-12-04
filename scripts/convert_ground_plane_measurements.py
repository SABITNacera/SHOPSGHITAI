"""Convertit la fiche de mesures sol CSV en calibration JSON stricte.

La fiche est remplie à la main après des mesures réelles au mètre ruban. Aucune
valeur manquante n'est complétée : une cellule vide, un rôle inconnu, une frame
incohérente ou un point hors image fait échouer la conversion. Le CSV reste la
trace des opérateurs et des dates ; le JSON ne contient que la géométrie.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from shopsight.geometry import (
    compute_homography,
    control_point_errors_m,
    load_ground_plane,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "config" / "ground_plane_measurements.csv"
DEFAULT_OUTPUT = ROOT / "config" / "ground_plane.json"

COLUMNS = (
    "role",
    "point_id",
    "frame_idx",
    "image_x_px",
    "image_y_px",
    "world_x_m",
    "world_y_m",
    "measured_by",
    "measure_date",
    "notes",
)
ROLES = ("calibration", "control")


class MeasurementError(ValueError):
    """Fiche de mesures incohérente, incomplète ou non convertible."""


def read_measurement_rows(path: str | Path) -> list[dict[str, str]]:
    """Lit la fiche CSV et refuse un en-tête incomplet ou un champ en trop."""
    target = Path(path)
    if not target.is_file():
        raise MeasurementError(f"fiche de mesures introuvable : {target}")

    with target.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise MeasurementError(f"en-tête CSV absent : {target}")
        header = tuple((name or "").strip() for name in reader.fieldnames)
        missing = [name for name in COLUMNS if name not in header]
        extra = [name for name in header if name not in COLUMNS]
        if missing or extra:
            raise MeasurementError(
                "en-tête CSV inattendu ; manquantes : "
                f"{missing or 'aucune'} ; en trop : {extra or 'aucune'}"
            )

        rows: list[dict[str, str]] = []
        for line_number, raw in enumerate(reader, start=2):
            if None in raw:
                raise MeasurementError(
                    f"ligne {line_number} : colonnes en trop par rapport à l'en-tête"
                )
            cleaned = {
                name: str(raw.get(name) or "").strip() for name in COLUMNS
            }
            if not any(cleaned.values()):
                continue
            cleaned["_line"] = str(line_number)
            rows.append(cleaned)

    if not rows:
        raise MeasurementError(f"aucune mesure dans {target}")
    return rows


def _number(value: str, label: str) -> float:
    if not value:
        raise MeasurementError(f"{label} : valeur manquante")
    try:
        number = float(value)
    except ValueError as error:
        raise MeasurementError(
            f"{label} : nombre attendu (point décimal), reçu {value!r}"
        ) from error
    if not math.isfinite(number):
        raise MeasurementError(f"{label} : valeur non finie")
    return number


def _frame(value: str, label: str) -> int:
    if not value:
        raise MeasurementError(f"{label} : frame manquante")
    try:
        frame = int(value)
    except ValueError as error:
        raise MeasurementError(f"{label} : frame entière attendue") from error
    if frame < 0:
        raise MeasurementError(f"{label} : frame négative")
    return frame


def _require_text(value: str, label: str) -> str:
    if not value:
        raise MeasurementError(f"{label} : valeur manquante")
    return value


def build_calibration_payload(
    rows: Sequence[Mapping[str, str]],
    *,
    image_width: int,
    image_height: int,
    source_image: str | None = None,
) -> dict[str, Any]:
    """Construit un JSON compatible avec ``load_ground_plane()``.

    Au moins 4 points de calage et 1 point de contrôle sont exigés. Tous les
    points doivent provenir de la même frame. L'homographie est calculée pour
    refuser une configuration dégénérée avant d'écrire le fichier.
    """
    if image_width <= 0 or image_height <= 0:
        raise MeasurementError(
            f"dimensions d'image invalides : {image_width}x{image_height}"
        )
    if not rows:
        raise MeasurementError("aucune mesure à convertir")

    points: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    frames: set[int] = set()
    for index, row in enumerate(rows, start=1):
        label = f"ligne {row.get('_line', index)}"
        role = _require_text(str(row.get("role", "")).strip().lower(), f"{label} rôle")
        if role not in ROLES:
            raise MeasurementError(
                f"{label} rôle : attendu {' ou '.join(ROLES)}, reçu {role!r}"
            )
        point_id = _require_text(
            str(row.get("point_id", "")).strip(), f"{label} point_id"
        )
        if point_id in seen_ids:
            raise MeasurementError(f"{label} point_id dupliqué : {point_id}")
        seen_ids.add(point_id)
        _require_text(
            str(row.get("measured_by", "")).strip(), f"{label} measured_by"
        )
        _require_text(
            str(row.get("measure_date", "")).strip(), f"{label} measure_date"
        )
        frames.add(_frame(str(row.get("frame_idx", "")).strip(), label))

        image_x = _number(
            str(row.get("image_x_px", "")).strip(), f"{label} image_x_px"
        )
        image_y = _number(
            str(row.get("image_y_px", "")).strip(), f"{label} image_y_px"
        )
        world_x = _number(
            str(row.get("world_x_m", "")).strip(), f"{label} world_x_m"
        )
        world_y = _number(
            str(row.get("world_y_m", "")).strip(), f"{label} world_y_m"
        )
        if not (0.0 <= image_x <= image_width - 1):
            raise MeasurementError(
                f"{label} image_x_px hors de [0, {image_width - 1}] : {image_x}"
            )
        if not (0.0 <= image_y <= image_height - 1):
            raise MeasurementError(
                f"{label} image_y_px hors de [0, {image_height - 1}] : {image_y}"
            )

        point = {
            "name": point_id,
            "image": [image_x, image_y],
            "world": [world_x, world_y],
        }
        if role == "calibration":
            points.append(point)
        else:
            controls.append(point)

    if len(frames) != 1:
        raise MeasurementError(
            "toutes les mesures doivent venir d'une seule frame : "
            f"{sorted(frames)}"
        )
    if len(points) < 4:
        raise MeasurementError(
            f"au moins 4 points de calage sont requis, reçu {len(points)}"
        )
    if not controls:
        raise MeasurementError("au moins 1 point de contrôle est requis")

    try:
        homography = compute_homography(
            [tuple(point["image"]) for point in points],
            [tuple(point["world"]) for point in points],
        )
    except ValueError as error:
        raise MeasurementError(f"points de calage invalides : {error}") from error

    payload: dict[str, Any] = {
        "version": 1,
        "image_width": image_width,
        "image_height": image_height,
        "world_unit": "m",
    }
    if source_image:
        payload["source_image"] = source_image
    payload["points"] = points
    payload["control_points"] = controls
    # Calcule l'erreur pour la CLI, sans la stocker dans le JSON.
    control_point_errors_m(
        homography,
        [
            (tuple(control["image"]), tuple(control["world"]))
            for control in controls
        ],
    )
    return payload


def write_calibration(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Écrit le JSON en UTF-8, avec une fin de ligne, sans valeur implicite."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convertir la fiche de mesures sol CSV en calibration JSON."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image-width", type=int, required=True)
    parser.add_argument("--image-height", type=int, required=True)
    parser.add_argument(
        "--source-image",
        default=None,
        help="nom de la frame de référence, conservé pour la traçabilité",
    )
    args = parser.parse_args(argv)

    rows = read_measurement_rows(args.input)
    payload = build_calibration_payload(
        rows,
        image_width=args.image_width,
        image_height=args.image_height,
        source_image=args.source_image,
    )
    output = write_calibration(args.output, payload)

    calibration = load_ground_plane(output)
    errors = control_point_errors_m(
        calibration.homography, list(calibration.control_points)
    )
    print(f"[OK] Calibration : {output}")
    print(
        f"  points de calage : {len(calibration.image_points)} ; "
        f"contrôles : {len(calibration.control_points)}"
    )
    print(f"  erreur contrôle : {max(errors):.6f} m (max)")
    print("[INFO] Conserver la fiche CSV signée comme trace des mesures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
