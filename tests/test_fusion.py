"""Tests du module M3 : masses, combinaison de Dempster et decision tri-etat."""

from __future__ import annotations

import pytest

from shopsight.fusion import (
    Mass,
    agreement,
    basic_probability_assignment,
    combine_all,
    decide,
    dempster_combine,
    fuse,
    short_decision,
    weighted_decision,
)

RELIABILITY = {"T": 0.85, "D": 0.75, "V": 0.70}
WEIGHTS = {"T": 0.50, "D": 0.30, "V": 0.20}


def test_mass_is_normalized_and_ignorance_is_one_minus_r() -> None:
    mass = basic_probability_assignment(0.8, 0.9)
    assert mass.e == pytest.approx(0.72)
    assert mass.n == pytest.approx(0.18)
    assert mass.u == pytest.approx(0.10)
    assert mass.total() == pytest.approx(1.0)


def test_mass_clips_out_of_range_values() -> None:
    high = basic_probability_assignment(1.7, 1.2)
    low = basic_probability_assignment(-0.4, -1.0)
    assert high.as_dict() == {"E": 1.0, "N": 0.0, "U": 0.0}
    assert low.as_dict() == {"E": 0.0, "N": 0.0, "U": 1.0}


def test_dempster_agreement_reinforces_belief() -> None:
    first = basic_probability_assignment(0.9, 0.9)
    second = basic_probability_assignment(0.9, 0.9)
    combined, conflict = dempster_combine(first, second)
    assert combined.e > max(first.e, second.e)
    assert combined.total() == pytest.approx(1.0)
    # Deux sources certaines a 90 % ne sont pas en conflit total : K = 2*0,81*0,09.
    assert conflict == pytest.approx(2 * 0.81 * 0.09)
    assert conflict < 0.5


def test_dempster_total_conflict_falls_back_to_ignorance() -> None:
    certain_e = Mass(1.0, 0.0, 0.0)
    certain_n = Mass(0.0, 1.0, 0.0)
    combined, conflict = dempster_combine(certain_e, certain_n)
    assert conflict == pytest.approx(1.0)
    assert combined.as_dict() == {"E": 0.0, "N": 0.0, "U": 1.0}


def test_combine_all_requires_at_least_one_mass() -> None:
    with pytest.raises(ValueError):
        combine_all([])


def test_combine_all_is_order_independent() -> None:
    masses = [
        basic_probability_assignment(0.7, 0.8),
        basic_probability_assignment(0.4, 0.6),
        basic_probability_assignment(0.9, 0.5),
    ]
    forward, _ = combine_all(masses)
    backward, _ = combine_all(list(reversed(masses)))
    assert forward.e == pytest.approx(backward.e, abs=1e-12)
    assert forward.n == pytest.approx(backward.n, abs=1e-12)


def test_decide_engaged_requires_threshold_and_margin() -> None:
    assert decide(0.70, 0.20) == "engaged"
    # croyance forte mais marge insuffisante -> incertain
    assert decide(0.55, 0.50) == "undecided"
    assert decide(0.20, 0.70) == "not_engaged"
    assert decide(0.40, 0.40) == "undecided"


def test_decide_u_max_blocks_firm_decisions() -> None:
    # Sans incertitude fournie, le seuil u_max ne s'applique pas.
    assert decide(0.90, 0.05) == "engaged"
    # Ignorance au-dessus de u_max : aucune etiquette ferme, meme avec Bel eleve.
    assert decide(0.90, 0.05, uncertainty=0.90, u_max=0.50) == "undecided"
    assert decide(0.92, 0.01, uncertainty=0.51, u_max=0.50) == "undecided"
    # A la limite exacte, la garde ne se declenche pas.
    assert decide(0.90, 0.05, uncertainty=0.50, u_max=0.50) == "engaged"
    with pytest.raises(ValueError):
        decide(0.90, 0.05, uncertainty=0.10, u_max=1.5)


def test_weighted_decision_is_the_reference_rule() -> None:
    assert weighted_decision(0.90) == "engaged"
    assert weighted_decision(0.55) == "engaged"
    assert weighted_decision(0.54) == "undecided"
    assert weighted_decision(0.46) == "undecided"
    assert weighted_decision(0.45) == "not_engaged"
    assert weighted_decision(0.10) == "not_engaged"


def test_agreement_and_short_decision_codes() -> None:
    assert agreement("engaged", "engaged") == "agree"
    assert agreement("engaged", "undecided") == "partial"
    assert agreement("undecided", "not_engaged") == "partial"
    assert agreement("engaged", "not_engaged") == "disagree"
    assert short_decision("engaged") == "E"
    assert short_decision("not_engaged") == "not_E"
    assert short_decision("undecided") == "undecided"
    with pytest.raises(ValueError):
        short_decision("maybe")


def test_fuse_applies_u_max_gate_and_can_change_decision() -> None:
    evidence = {"T": 0.95, "D": 0.90, "V": 0.80}
    permissive = fuse(evidence=evidence, reliability=RELIABILITY, weights=WEIGHTS)
    strict = fuse(
        evidence=evidence,
        reliability={"T": 0.5, "D": 0.5, "V": 0.5},
        weights=WEIGHTS,
        u_max=0.10,
    )
    assert permissive.decision == "engaged"
    assert strict.uncertainty > 0.10
    assert strict.decision == "undecided"


def test_fuse_high_evidence_yields_engaged() -> None:
    result = fuse(
        evidence={"T": 0.95, "D": 0.90, "V": 0.80},
        reliability=RELIABILITY,
        weights=WEIGHTS,
    )
    assert result.decision == "engaged"
    assert result.belief_e > 0.5
    assert result.plausibility_e == pytest.approx(result.m_e + result.m_u)
    assert result.plausibility_e >= result.belief_e


def test_fuse_low_evidence_yields_not_engaged() -> None:
    result = fuse(
        evidence={"T": 0.05, "D": 0.10, "V": 0.0},
        reliability=RELIABILITY,
        weights=WEIGHTS,
    )
    assert result.decision == "not_engaged"
    assert result.m_n > result.m_e


def test_fuse_mixed_evidence_stays_undecided() -> None:
    result = fuse(
        evidence={"T": 0.50, "D": 0.50, "V": 0.50},
        reliability=RELIABILITY,
        weights=WEIGHTS,
    )
    assert result.decision == "undecided"
    assert result.m_e == pytest.approx(result.m_n, abs=1e-9)
    assert result.uncertainty > 0.0


def test_weighted_score_matches_manual_computation() -> None:
    evidence = {"T": 0.8, "D": 0.4, "V": 0.2}
    result = fuse(evidence=evidence, reliability=RELIABILITY, weights=WEIGHTS)
    expected = 0.5 * 0.8 + 0.3 * 0.4 + 0.2 * 0.2
    assert result.weighted_score == pytest.approx(expected)


def test_fuse_rejects_mismatched_keys() -> None:
    with pytest.raises(ValueError):
        fuse(evidence={"T": 0.5, "D": 0.5}, reliability=RELIABILITY, weights=WEIGHTS)
