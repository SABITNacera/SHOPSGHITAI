"""Schemas de configuration valides (Pydantic v2).

Aucune valeur par defaut ne depend de la machine : tout chemin relatif est
resolu par l'appelant, ce qui rend les tests independants du disque.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

#: Sources d'evidence disponibles sans annotation d'interaction.
#: ``I`` (interaction produit) est volontairement absent : aucune donnee ne
#: permet de l'observer, et l'inventer rendrait le score indefendable.
EVIDENCE_KEYS: tuple[str, ...] = ("T", "D", "V")


class DetectorConfig(BaseModel):
    """Parametres de detection / tracking."""

    model_config = ConfigDict(extra="forbid")

    #: Modele fine-tune sur le clip (fallback automatique vers COCO si absent).
    model_path: str = "models/best.pt"
    conf: float = Field(default=0.35, ge=0.0, le=1.0)
    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, ge=320, le=1280)
    device: str = "cpu"
    classes: list[int] = Field(default_factory=lambda: [0])
    tracker: str = "config/bytetrack.yaml"
    max_det: int = Field(default=100, ge=1, le=1000)


class FusionConfig(BaseModel):
    """Parametres du module M3 (score pondere + Dempster-Shafer)."""

    model_config = ConfigDict(extra="forbid")

    #: Demi-saturation du sejour : ``v_T = 0,5`` a ``t = tau``. Calibre sur la
    #: distribution observee du clip (mediane 3,9 s, p75 11,4 s) : 10 s separe
    #: le passage du vrai arret, sans forcer artificiellement les decisions.
    tau_dwell_s: float = Field(default=10.0, gt=0.0)
    reach_k: float = Field(default=1.5, gt=0.0)
    reliability: dict[str, float] = Field(
        default_factory=lambda: {"T": 0.85, "D": 0.75, "V": 0.70}
    )
    weights: dict[str, float] = Field(
        default_factory=lambda: {"T": 0.50, "D": 0.30, "V": 0.20}
    )
    engaged_belief: float = Field(default=0.50, ge=0.0, le=1.0)
    decision_margin: float = Field(default=0.10, ge=0.0, le=1.0)
    #: Garde d'indetermination : au-dela de cette ignorance, aucune decision
    #: ferme n'est produite. La valeur par defaut (0,50) est tres au-dessus de
    #: l'ignorance observee sur le clip (max 0,0689), donc elle ne modifie pas
    #: les compteurs : elle interdit seulement les decisions temeraires.
    u_max: float = Field(default=0.50, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_evidence(self) -> FusionConfig:
        if set(self.reliability) != set(EVIDENCE_KEYS):
            raise ValueError(f"reliability doit contenir exactement {EVIDENCE_KEYS}")
        if set(self.weights) != set(EVIDENCE_KEYS):
            raise ValueError(f"weights doit contenir exactement {EVIDENCE_KEYS}")
        for key, value in self.reliability.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"reliability[{key}] hors de [0, 1] : {value}")
        for key, value in self.weights.items():
            if value < 0.0:
                raise ValueError(f"weights[{key}] negatif : {value}")
        if sum(self.weights.values()) <= 0.0:
            raise ValueError("la somme des poids doit etre strictement positive")
        return self

    def normalized_weights(self) -> dict[str, float]:
        total = sum(self.weights.values())
        return {key: value / total for key, value in self.weights.items()}


class ReidConfig(BaseModel):
    """Parametres de Re-ID same-camera et de linkage post-hoc (MS5).

    Le backend par defaut est un histogramme HSV deterministe : il ne depend
    d'aucun poids telecharge et reste reproductible hors ligne. Aucune
    reconnaissance faciale n'est effectuee.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    backend: Literal["hsv_histogram"] = "hsv_histogram"
    #: Qualite minimale des crops (specification §3.5).
    min_width_px: int = Field(default=32, ge=8, le=1024)
    min_conf: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Porte d'apparence et fenetre temporelle des paires candidates.
    similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_gap_s: float = Field(default=0.5, ge=0.0)
    max_gap_s: float = Field(default=600.0, gt=0.0)
    #: Distance maximale entre sortie et reapparition, normalisee par la
    #: diagonale de l'image (0 = desactive en pratique, 1 = cadre entier).
    max_distance_norm: float = Field(default=0.5, ge=0.0, le=2.0)
    #: Decroissance temporelle du score de liaison.
    time_tau_s: float = Field(default=60.0, gt=0.0)
    weight_similarity: float = Field(default=0.70, ge=0.0)
    weight_time: float = Field(default=0.20, ge=0.0)
    weight_distance: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _check_gaps_and_weights(self) -> ReidConfig:
        if self.min_gap_s >= self.max_gap_s:
            raise ValueError("min_gap_s doit etre strictement inferieur a max_gap_s")
        if self.weight_similarity + self.weight_time + self.weight_distance <= 0.0:
            raise ValueError("la somme des poids de liaison doit etre strictement positive")
        return self

    def normalized_weights(self) -> dict[str, float]:
        total = self.weight_similarity + self.weight_time + self.weight_distance
        return {
            "similarity": self.weight_similarity / total,
            "time": self.weight_time / total,
            "distance": self.weight_distance / total,
        }


class PipelineConfig(BaseModel):
    """Configuration complete d'un run."""

    model_config = ConfigDict(extra="forbid")

    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    reid: ReidConfig = Field(default_factory=ReidConfig)
    zone_hysteresis_px: float = Field(default=6.0, ge=0.0)
    #: Hysteresis temporelle : une zone n'est confirmee qu'apres ce nombre
    #: d'observations consecutives. Un point qui oscille au bord du polygone ne
    #: cree donc ni entree ni visite.
    zone_enter_frames: int = Field(default=3, ge=1)
    #: Une sortie de zone n'est confirmee qu'apres ce nombre d'observations
    #: consecutives hors zone. Un trou court conserve la zone precedente.
    zone_exit_frames: int = Field(default=3, ge=1)
    #: Un retour dans la meme zone n'est compte comme revisite qu'apres cette
    #: duree d'absence. En dessous, c'est une oscillation, pas une nouvelle
    #: visite.
    zone_min_revisit_absence_s: float = Field(default=3.0, ge=0.0)
    sample_stride: int = Field(default=1, ge=1)
    max_frames: int | None = Field(default=None, ge=1)
    max_gap_frames: int = Field(default=2, ge=0)
    #: Calibration metrique optionnelle. ``None`` signifie non calibre : le
    #: produit ne produit alors que des distances en pixels, jamais des metres.
    pixels_per_meter: float | None = Field(default=None, gt=0.0)
    #: Bruit de detection ignore dans le chemin parcouru (en pixels).
    distance_min_step_px: float = Field(default=2.0, ge=0.0)
    #: Saut maximal accepte, exprime en hauteurs de boite. Un saut plus grand
    #: est traite comme un recollage d'identifiant, pas comme un deplacement.
    distance_max_step_bbox_heights: float = Field(default=2.0, gt=0.0)
    save_overlay: bool = True
    log_level: LogLevel = "INFO"
