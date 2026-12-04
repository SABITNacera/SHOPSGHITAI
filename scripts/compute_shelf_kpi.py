"""Calcule le KPI terrain d'accord au pied, sans invention de valeur.

Lit ``foot_point_results*.csv`` produit par
``recompute_shelf_foot_distances.py`` et produit :

- un CSV par observation avec les colonnes d'inclusion et d'accord ;
- un rapport Markdown avec ``n``, ``k``, ``p`` et l'intervalle de Wilson 95 %.

Aucune observation sans pied cliqué n'est remplacée : elle est exclue et
reportée. Aucune distance en mètres n'est produite.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from shopsight.foot_point import read_csv_rows, write_csv_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = (
    ROOT
    / "runs"
    / "20261201T101244Z_becc10"
    / "human_validation"
    / "foot_point_results_all15.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "20261201T101244Z_becc10"
    / "human_validation"
    / "shelf_kpi.csv"
)
DEFAULT_REPORT = (
    ROOT
    / "runs"
    / "20261201T101244Z_becc10"
    / "human_validation"
    / "shelf_kpi_report.md"
)

CATEGORIES = ("both_match", "human_only", "machine_only", "neither")
EXCLUDED_COMPARISONS = (
    "foot_not_visible",
    "not_annotated",
    "machine_segment_unresolved",
    "no_publishable_segment",
)
KPI_COLUMNS = (
    "sample_id",
    "human_segment_id",
    "machine_segment_id",
    "machine_segment_source",
    "nearest_at_human_foot",
    "comparison_at_foot",
    "included",
    "agreement_at_foot",
    "agreement_machine",
    "exclusion_reason",
)


def wilson_interval(
    k: int, n: int, *, z: float = 1.96
) -> tuple[float | None, float | None]:
    """Intervalle de confiance de Wilson pour une proportion ``k / n``."""
    if n < 0:
        raise ValueError(f"n invalide : {n}")
    if k < 0 or k > n:
        raise ValueError(f"k={k} hors de [0, n={n}]")
    if not math.isfinite(float(z)) or z <= 0.0:
        raise ValueError(f"z invalide : {z}")
    if n == 0:
        return None, None
    p = k / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def _value(row: dict[str, str], key: str) -> str:
    return str(row.get(key, "")).strip()


def exclusion_reason(row: dict[str, str]) -> str:
    """Raison d'exclusion, ou chaîne vide si l'observation est incluse."""
    nearest = _value(row, "nearest_at_human_foot")
    comparison = _value(row, "comparison_at_foot")
    if comparison in EXCLUDED_COMPARISONS:
        return comparison
    if not nearest:
        return "pied_non_visible"
    return ""


def summarize_kpi(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Agrège les observations incluses et conserve la trace des exclusions."""
    included: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    categories = dict.fromkeys(CATEGORIES, 0)

    for row in rows:
        reason = exclusion_reason(row)
        if reason:
            excluded.append(
                {
                    "sample_id": _value(row, "sample_id"),
                    "reason": reason,
                }
            )
            continue
        included.append(row)
        category = _value(row, "comparison_at_foot")
        if category in categories:
            categories[category] += 1

    n = len(included)
    k_foot = sum(
        1
        for row in included
        if _value(row, "nearest_at_human_foot") == _value(row, "human_segment_id")
    )
    k_machine = sum(
        1
        for row in included
        if _value(row, "human_segment_id") == _value(row, "machine_segment_id")
    )
    low, high = wilson_interval(k_foot, n)
    return {
        "n": n,
        "k_foot": k_foot,
        "p_foot": (k_foot / n) if n else None,
        "wilson_low": low,
        "wilson_high": high,
        "k_machine": k_machine,
        "p_machine": (k_machine / n) if n else None,
        "categories": categories,
        "excluded": excluded,
        "included_rows": included,
    }


def kpi_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Lignes prêtes pour le CSV, une par observation source."""
    output: list[dict[str, str]] = []
    for row in rows:
        reason = exclusion_reason(row)
        nearest = _value(row, "nearest_at_human_foot")
        human = _value(row, "human_segment_id")
        machine = _value(row, "machine_segment_id")
        output.append(
            {
                "sample_id": _value(row, "sample_id"),
                "human_segment_id": human,
                "machine_segment_id": machine,
                "machine_segment_source": _value(row, "machine_segment_source"),
                "nearest_at_human_foot": nearest,
                "comparison_at_foot": _value(row, "comparison_at_foot"),
                "included": "no" if reason else "yes",
                "agreement_at_foot": (
                    "yes" if not reason and nearest == human else "no"
                ),
                "agreement_machine": (
                    "yes" if not reason and human == machine else "no"
                ),
                "exclusion_reason": reason,
            }
        )
    return output


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f} %"


def _interval(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "n/a"
    return f"[{low * 100.0:.1f} % ; {high * 100.0:.1f} %]"


def build_report(summary: dict[str, Any]) -> str:
    """Rapport Markdown court, sans conclusion au-delà de l'échantillon."""
    lines = [
        "# KPI terrain — accord au pied",
        "",
        "Échantillon non aléatoire : les 5 désaccords sont sur-représentés.",
        "Le résultat décrit cet échantillon, il n'estime pas une prévalence.",
        "",
        "## Résultat principal",
        "",
        f"- n (inclus) : {summary['n']}",
        f"- k (accord au pied) : {summary['k_foot']}",
        f"- p : {_percent(summary['p_foot'])}",
        f"- IC95 % Wilson : {_interval(summary['wilson_low'], summary['wilson_high'])}",
        "",
        "## Comparaison appareillée",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
        f"| Accord machine | {summary['k_machine']} / {summary['n']} "
        f"({_percent(summary['p_machine'])}) |",
        f"| Accord pied | {summary['k_foot']} / {summary['n']} "
        f"({_percent(summary['p_foot'])}) |",
        "",
        "| Catégorie | Compte |",
        "|---|---|",
    ]
    for category in CATEGORIES:
        lines.append(f"| `{category}` | {summary['categories'][category]} |")

    lines.extend(["", "## Exclusions", ""])
    if summary["excluded"]:
        for item in summary["excluded"]:
            lines.append(f"- `{item['sample_id']}` : {item['reason']}")
    else:
        lines.append("- aucune")

    lines.extend(
        [
            "",
            "## Détail des observations incluses",
            "",
            "| Sample | Humain | Machine | Source machine | Au pied | Catégorie |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in summary["included_rows"]:
        lines.append(
            "| {sample} | {human} | {machine} | {source} | {nearest} | {category} |".format(
                sample=_value(row, "sample_id"),
                human=_value(row, "human_segment_id"),
                machine=_value(row, "machine_segment_id"),
                source=_value(row, "machine_segment_source") or "-",
                nearest=_value(row, "nearest_at_human_foot"),
                category=_value(row, "comparison_at_foot"),
            )
        )
    lines.extend(
        [
            "",
            "Aucune distance en mètres, aucune injection dans `v_D`, aucune",
            "généralisation au magasin.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calculer le KPI terrain d'accord au pied (n, k, p, IC Wilson)."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    if not args.results.is_file():
        parser.error(f"résultats introuvables : {args.results}")
    rows = read_csv_rows(args.results)
    if not rows:
        parser.error(f"aucune observation dans {args.results}")

    summary = summarize_kpi(rows)
    write_csv_rows(args.output, KPI_COLUMNS, kpi_rows(rows))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(build_report(summary), encoding="utf-8")

    print(f"[OK] CSV    : {args.output}")
    print(f"[OK] Rapport: {args.report}")
    print(
        f"  n={summary['n']} k={summary['k_foot']} "
        f"p={_percent(summary['p_foot'])} "
        f"IC95={_interval(summary['wilson_low'], summary['wilson_high'])}"
    )
    if summary["excluded"]:
        names = ", ".join(item["sample_id"] for item in summary["excluded"])
        print(f"  exclues : {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
