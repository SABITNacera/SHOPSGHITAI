"""Recalcule les distances aux segments avec le pied cliqué par un humain.

Lit ``foot_point_review.csv``, retrouve le point machine dans
``shelf_distance.parquet`` pour mesurer le déplacement, puis calcule la distance
minimale aux segments publiables de la zone. Le résultat reste une distance en
pixels et une distance normalisée par la diagonale : jamais des mètres.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shopsight.foot_point import (
    FOOT_RESULT_COLUMNS,
    load_original_points,
    read_csv_rows,
    recompute_foot_results,
    summarize_foot_results,
    write_csv_rows,
)
from shopsight.geometry import load_shelf_segment_set

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT / "runs" / "20261201T101244Z_becc10"
DEFAULT_REVIEW_CSV = DEFAULT_RUN_DIR / "human_validation" / "foot_point_review.csv"
DEFAULT_SEGMENTS = ROOT / "config" / "shelf_segments_reel.json"
DEFAULT_ARCHIVED_SEGMENTS = (
    DEFAULT_RUN_DIR
    / "human_validation"
    / "geometry_audit"
    / "shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json"
)
DEFAULT_PARQUET = DEFAULT_RUN_DIR / "shelf_distance.parquet"
DEFAULT_OUTPUT = DEFAULT_RUN_DIR / "human_validation" / "foot_point_results.csv"
DEFAULT_REPORT = DEFAULT_RUN_DIR / "human_validation" / "foot_point_report.md"


def _image_size(rows: list[dict[str, str]]) -> tuple[int, int]:
    for row in rows:
        width = str(row.get("image_width", "")).strip()
        height = str(row.get("image_height", "")).strip()
        if width and height:
            return int(width), int(height)
    raise ValueError("aucune dimension d'image dans la fiche de pieds")


def _fmt(value: str, digits: int = 2) -> str:
    if not value:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except ValueError:
        return value


def _write_report(
    path: Path,
    rows: list[dict[str, str]],
    *,
    review_csv: Path,
    segments_path: Path,
    parquet_path: Path,
    archived_segments_path: Path | None,
) -> None:
    counts = summarize_foot_results(rows)
    lines = [
        "# Recalcul au pied cliqué — validation des segments",
        "",
        f"- Fiche des pieds : `{review_csv}`",
        f"- Segments actifs : `{segments_path}`",
        f"- Segments archivés (zone d'un segment retiré) : "
        f"`{archived_segments_path or 'aucun'}`",
        f"- Point machine : `{parquet_path}`",
        "",
        "Distance en pixels et distance normalisée par la diagonale ; jamais des mètres.",
        "",
        "## Résultats par échantillon",
        "",
        "| Échantillon | Humain | Machine | Source machine | Plus proche au pied | d(humain) px | d(machine) px | Déplacement px | Comparaison |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {sample} | {human} | {machine} | {source} | {nearest} | {dh} | {dm} | {shift} | {comparison} |".format(
                sample=row.get("sample_id", ""),
                human=row.get("human_segment_id", "") or "-",
                machine=row.get("machine_segment_id", "") or "-",
                source=row.get("machine_segment_source", "") or "-",
                nearest=row.get("nearest_at_human_foot", "") or "-",
                dh=_fmt(row.get("distance_to_human_segment_px", "")),
                dm=_fmt(row.get("distance_to_machine_segment_px", "")),
                shift=_fmt(row.get("point_shift_px", "")),
                comparison=row.get("comparison_at_foot", ""),
            )
        )
    lines += [
        "",
        "## Compteurs",
        "",
    ]
    for key in sorted(counts):
        lines.append(f"- `{key}` : {counts[key]}")
    lines += [
        "",
        "## Lecture",
        "",
        "- `human_only` : au pied cliqué, le segment le plus proche est celui de l'humain ;",
        "  le point `bottom-center` machine déplaçait le résultat.",
        "- `machine_only` : au pied cliqué, le segment le plus proche reste celui de la machine ;",
        "  l'identification humaine est à réexaminer.",
        "- `both_match` : humain, machine et pied concordent.",
        "- `neither` : un troisième segment est le plus proche au pied.",
        "- `foot_not_visible` / `not_annotated` : aucun chiffre calculé.",
        "- `machine_segment_unresolved` : segment machine absent des configurations",
        "  active et archivée ; aucune zone n'est inventée.",
        "- `machine_segment_source` : `active`, `archived`, `unresolved` ou",
        "  `not_evaluated` ; les candidats au pied restent toujours les segments",
        "  publiables actifs de la zone.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recalculer les distances avec les pieds cliques."
    )
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument(
        "--archived-segments",
        type=Path,
        default=DEFAULT_ARCHIVED_SEGMENTS,
        help="configuration archivée utilisée uniquement pour retrouver la zone d'un segment retiré",
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    if not args.review_csv.is_file():
        parser.error(f"fiche des pieds introuvable : {args.review_csv}")
    rows = read_csv_rows(args.review_csv)
    if not rows:
        parser.error(f"aucune ligne dans {args.review_csv}")

    width, height = _image_size(rows)
    segment_set = load_shelf_segment_set(args.segments, width=width, height=height)
    if args.archived_segments.is_file():
        archived_segments_path = args.archived_segments
    elif args.archived_segments == DEFAULT_ARCHIVED_SEGMENTS:
        archived_segments_path = None
    else:
        parser.error(
            f"configuration archivée introuvable : {args.archived_segments}"
        )
    archived_segments = (
        load_shelf_segment_set(archived_segments_path, width=width, height=height)
        if archived_segments_path
        else None
    )
    originals = load_original_points(rows, args.parquet)
    results = recompute_foot_results(
        rows,
        segment_set,
        originals,
        archived_segments=archived_segments,
    )
    write_csv_rows(args.output, FOOT_RESULT_COLUMNS, results)
    _write_report(
        args.report,
        results,
        review_csv=args.review_csv,
        segments_path=args.segments,
        parquet_path=args.parquet,
        archived_segments_path=archived_segments_path,
    )

    counts = summarize_foot_results(results)
    print(f"[OK] Resultats : {args.output}")
    print(f"[OK] Rapport   : {args.report}")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")
    print("[INFO] Distance en pixels / diagonale ; aucune conversion en metres.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
