"""Fusion M3 : score pondere et Dempster-Shafer.

Le paquet remplace l'ancien module plat ``shopsight.fusion`` tout en conservant
son contrat public. La separation suit la feuille de route MS6 :

- ``m3.py`` : masses, combinaison de Dempster, decisions tri-etat et garde
  d'indetermination ``u_max``.

Le score pondere reste la reference additive ; la fusion DST expose
``Bel/Pl/U/K``. Les deux decisions sont derivees des **memes** evidences.
"""

from shopsight.fusion.m3 import (
    AGREEMENTS,
    DECISION_CODES,
    DECISIONS,
    DEFAULT_U_MAX,
    EPSILON,
    OBSERVATION_DECISIONS,
    FusionResult,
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

__all__ = [
    "AGREEMENTS",
    "DECISION_CODES",
    "DECISIONS",
    "DEFAULT_U_MAX",
    "EPSILON",
    "OBSERVATION_DECISIONS",
    "FusionResult",
    "Mass",
    "agreement",
    "basic_probability_assignment",
    "combine_all",
    "decide",
    "dempster_combine",
    "fuse",
    "short_decision",
    "weighted_decision",
]
