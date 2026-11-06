"""Module M3 : score pondere et fusion Dempster-Shafer.

Cadre de discernement : ``Theta = {E, N}`` ou ``N = non-engage``.
Masses sur ``{E}``, ``{N}`` et ``{E, N}`` (ignorance ``U``).

Trois sources seulement, car ce sont les seules observables sans annotation
d'interaction produit :

===========  =====================================================
Source       Valeur
===========  =====================================================
``T``        duree de sejour saturee ``t / (t + tau)``
``D``        proximite au centre de zone ``exp(-k * d_norm)``
``V``        revisites ``1 - exp(-revisits)``
===========  =====================================================

La source ``I`` (interaction) du prototype legacy est **abandonnee** : aucune
donnee ne permet de l'observer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EPSILON = 1e-12
DECISIONS = ("engaged", "not_engaged", "undecided")


@dataclass(frozen=True)
class Mass:
    """Masse de croyance sur ``{E}``, ``{N}``, ``{E,N}``."""

    e: float
    n: float
    u: float

    def as_dict(self) -> dict[str, float]:
        return {"E": self.e, "N": self.n, "U": self.u}

    def total(self) -> float:
        return self.e + self.n + self.u


def basic_probability_assignment(value: float, reliability: float) -> Mass:
    """Masse de base d'une source : ``m(E)=r*v``, ``m(N)=r*(1-v)``, ``m(U)=1-r``."""
    v = float(np.clip(value, 0.0, 1.0))
    r = float(np.clip(reliability, 0.0, 1.0))
    return Mass(e=r * v, n=r * (1.0 - v), u=1.0 - r)


def dempster_combine(first: Mass, second: Mass) -> tuple[Mass, float]:
    """Regle de Dempster pour deux sources ; retourne ``(masse, conflit K)``.

    Si ``K == 1`` (sources totalement contradictoires), la combinaison est
    indeterminee : on retourne l'ignorance totale et ``K = 1``.
    """
    conflict = first.e * second.n + first.n * second.e
    denominator = 1.0 - conflict
    if denominator <= EPSILON:
        return Mass(0.0, 0.0, 1.0), 1.0

    e = (first.e * second.e + first.e * second.u + first.u * second.e) / denominator
    n = (first.n * second.n + first.n * second.u + first.u * second.n) / denominator
    u = (first.u * second.u) / denominator
    total = e + n + u
    if total > 0:
        e, n, u = e / total, n / total, u / total
    return Mass(e, n, u), min(1.0, conflict)


def combine_all(masses: list[Mass]) -> tuple[Mass, float]:
    """Combine une liste non vide de masses, dans l'ordre fourni."""
    if not masses:
        raise ValueError("au moins une masse est requise")
    combined = masses[0]
    conflict = 0.0
    for mass in masses[1:]:
        combined, step_conflict = dempster_combine(combined, mass)
        conflict = 1.0 - (1.0 - conflict) * (1.0 - step_conflict)
    return combined, conflict


@dataclass(frozen=True)
class FusionResult:
    """Sortie complete du module M3 pour un couple (track, zone)."""

    m_e: float
    m_n: float
    m_u: float
    belief_e: float
    plausibility_e: float
    uncertainty: float
    conflict: float
    weighted_score: float
    decision: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def decide(
    belief_e: float,
    belief_n: float,
    engaged_threshold: float = 0.5,
    margin: float = 0.10,
) -> str:
    """Decision tri-etat : ``engaged``, ``not_engaged`` ou ``undecided``.

    Une zone n'est declaree engagee que si la croyance depasse le seuil **et**
    depasse celle de la proposition contraire d'au moins ``margin``. Sinon on
    assume l'incertitude plutot que de forcer une etiquette.
    """
    if belief_e >= engaged_threshold and (belief_e - belief_n) >= margin:
        return "engaged"
    if belief_n >= engaged_threshold and (belief_n - belief_e) >= margin:
        return "not_engaged"
    return "undecided"


def fuse(
    evidence: dict[str, float],
    reliability: dict[str, float],
    weights: dict[str, float],
    engaged_threshold: float = 0.5,
    margin: float = 0.10,
) -> FusionResult:
    """Applique le score pondere **et** la fusion DST sur les memes evidences."""
    keys = sorted(evidence)
    if set(keys) != set(reliability) or set(keys) != set(weights):
        raise ValueError("evidence, reliability et weights doivent porter les memes cles")

    masses = [basic_probability_assignment(evidence[key], reliability[key]) for key in keys]
    combined, conflict = combine_all(masses)

    weight_total = sum(weights[key] for key in keys)
    if weight_total <= 0:
        raise ValueError("la somme des poids doit etre strictement positive")
    weighted = sum(weights[key] * float(np.clip(evidence[key], 0.0, 1.0)) for key in keys) / weight_total

    belief_e = combined.e
    plausibility_e = combined.e + combined.u
    return FusionResult(
        m_e=combined.e,
        m_n=combined.n,
        m_u=combined.u,
        belief_e=belief_e,
        plausibility_e=plausibility_e,
        uncertainty=combined.u,
        conflict=conflict,
        weighted_score=weighted,
        decision=decide(belief_e, combined.n, engaged_threshold, margin),
    )
