"""Tests headless du KPI terrain d'accord au pied.

Les observations sont synthétiques : aucun clic réel n'est simulé. Le KPI réel
est calculé sur les CSV produits par la revue humaine.
"""

from __future__ import annotations

import pytest
from scripts.compute_shelf_kpi import (
    KPI_COLUMNS,
    build_report,
    exclusion_reason,
    kpi_rows,
    summarize_kpi,
    wilson_interval,
)


def _row(
    sample_id: str,
    *,
    human: str,
    machine: str,
    nearest: str,
    comparison: str,
    source: str = "active",
) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "human_segment_id": human,
        "machine_segment_id": machine,
        "machine_segment_source": source,
        "nearest_at_human_foot": nearest,
        "comparison_at_foot": comparison,
    }


def _rows() -> list[dict[str, str]]:
    return [
        _row("A", human="Reyon_B", machine="Reyon_B", nearest="Reyon_B",
             comparison="both_match"),
        _row("B", human="Reyon_D", machine="Reyon_c", nearest="Reyon_D",
             comparison="human_only"),
        _row("C", human="Reyon_D", machine="Reyon_c", nearest="Reyon_c",
             comparison="machine_only"),
        _row("D", human="Reyon_D", machine="Reyon_c", nearest="Reyon_E",
             comparison="neither"),
        _row("E", human="Reyon_D", machine="Reyon_c", nearest="",
             comparison="foot_not_visible"),
    ]


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(10, 15)
    assert low == pytest.approx(0.417, abs=0.001)
    assert high == pytest.approx(0.848, abs=0.001)


def test_wilson_interval_rejects_invalid_bounds() -> None:
    assert wilson_interval(0, 0) == (None, None)
    with pytest.raises(ValueError):
        wilson_interval(4, 3)
    with pytest.raises(ValueError):
        wilson_interval(-1, 3)
    with pytest.raises(ValueError):
        wilson_interval(1, 3, z=0.0)


def test_wilson_interval_stays_in_unit_range() -> None:
    for k, n in ((0, 5), (5, 5), (1, 2)):
        low, high = wilson_interval(k, n)
        assert low is not None and high is not None
        assert 0.0 <= low <= high <= 1.0


def test_exclusion_reason_requires_a_visible_foot() -> None:
    assert exclusion_reason(_rows()[0]) == ""
    assert exclusion_reason(_rows()[4]) == "foot_not_visible"
    assert exclusion_reason(
        _row("F", human="Reyon_D", machine="Reyon_c", nearest="",
             comparison="not_annotated")
    ) == "not_annotated"
    assert exclusion_reason(
        _row("G", human="Reyon_D", machine="Reyon_c", nearest="",
             comparison="")
    ) == "pied_non_visible"
    assert exclusion_reason(
        _row("H", human="Reyon_D", machine="Reyon_c", nearest="",
             comparison="machine_segment_unresolved", source="unresolved")
    ) == "machine_segment_unresolved"
    assert exclusion_reason(
        _row("I", human="Reyon_D", machine="Reyon_c", nearest="",
             comparison="no_publishable_segment")
    ) == "no_publishable_segment"


def test_summarize_counts_agreements_and_exclusions() -> None:
    summary = summarize_kpi(_rows())
    assert summary["n"] == 4
    assert summary["k_foot"] == 2
    assert summary["p_foot"] == pytest.approx(0.5)
    assert summary["k_machine"] == 1
    assert summary["p_machine"] == pytest.approx(0.25)
    assert summary["categories"] == {
        "both_match": 1,
        "human_only": 1,
        "machine_only": 1,
        "neither": 1,
    }
    assert summary["excluded"] == [
        {"sample_id": "E", "reason": "foot_not_visible"}
    ]
    low, high = summary["wilson_low"], summary["wilson_high"]
    assert low is not None and high is not None
    assert low < 0.5 < high


def test_kpi_rows_mark_inclusion_and_agreement() -> None:
    rows = kpi_rows(_rows())
    assert tuple(rows[0]) == KPI_COLUMNS
    by_id = {row["sample_id"]: row for row in rows}
    assert by_id["A"]["included"] == "yes"
    assert by_id["A"]["agreement_at_foot"] == "yes"
    assert by_id["B"]["agreement_at_foot"] == "yes"
    assert by_id["B"]["agreement_machine"] == "no"
    assert by_id["C"]["agreement_at_foot"] == "no"
    assert by_id["C"]["agreement_machine"] == "no"
    assert by_id["A"]["machine_segment_source"] == "active"
    assert by_id["E"]["included"] == "no"
    assert by_id["E"]["agreement_at_foot"] == "no"
    assert by_id["E"]["exclusion_reason"] == "foot_not_visible"


def test_report_is_explicit_about_scope_and_exclusions() -> None:
    report = build_report(summarize_kpi(_rows()))
    assert "n (inclus) : 4" in report
    assert "k (accord au pied) : 2" in report
    assert "IC95 % Wilson" in report
    assert "`E` : foot_not_visible" in report
    assert "non aléatoire" in report
    assert "mètres" in report
