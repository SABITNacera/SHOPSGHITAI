"""Configuration ByteTrack epinglee, validee et hashee pour le manifeste.

Le fichier de configuration est le YAML plat lu par Ultralytics (une cle par
ligne). Un parseur minimal evite d'ajouter PyYAML comme dependance alors que le
produit n'a besoin que de ce schema ; toute structure imbriquee est refusee
explicitement plutot que silencieusement ignoree.

Le contrat MS3 exige que les parametres du tracker soient consignes dans le
manifeste. ``tracker_fingerprint`` fournit le bloc correspondant : chemin,
SHA-256 du fichier, parametres resolus et conversion de ``track_buffer`` en
secondes avec le FPS effectif du run.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Cles lues par ByteTrack dans Ultralytics 8.4.202.
REQUIRED_KEYS: tuple[str, ...] = (
    "tracker_type",
    "track_high_thresh",
    "track_low_thresh",
    "new_track_thresh",
    "track_buffer",
    "match_thresh",
    "fuse_score",
)
THRESHOLD_KEYS: tuple[str, ...] = (
    "track_high_thresh",
    "track_low_thresh",
    "new_track_thresh",
    "match_thresh",
)

_INT_RE = re.compile(r"^[-+]?\d+$")


class TrackerConfigError(ValueError):
    """Configuration tracker absente, mal formee ou hors bornes."""


def _project_root() -> Path:
    """Racine du depot deduite de l'emplacement du paquet (install editable)."""
    return Path(__file__).resolve().parents[3]


def resolve_tracker_path(
    tracker: str | Path,
    project_root: str | Path | None = None,
) -> Path:
    """Resout un chemin de configuration tracker.

    Un chemin absolu est utilise tel quel ; un chemin relatif est ancre sur la
    racine du depot et non sur le repertoire courant, pour que le fichier hashe
    soit exactement celui charge par le detecteur.
    """
    path = Path(tracker)
    if path.is_absolute():
        return path
    root = Path(project_root) if project_root is not None else _project_root()
    return root / path


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INT_RE.match(value):
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def parse_tracker_yaml(text: str) -> dict[str, Any]:
    """Parse le YAML plat d'un tracker Ultralytics.

    Les commentaires commencent par ``#`` et les lignes vides sont ignorees.
    Une valeur vide ou une ligne indentee signale une structure imbriquee :
    elle est refusee, car le produit ne sait pas la valider.
    """
    parameters: dict[str, Any] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0]
        if not line.strip():
            continue
        if line[:1].isspace():
            raise TrackerConfigError(
                f"ligne {line_number} : structure imbriquee non supportee"
            )
        key, separator, raw_value = line.partition(":")
        key = key.strip()
        if not separator or not key:
            raise TrackerConfigError(
                f"ligne {line_number} : attendu 'cle: valeur', recu {raw_line!r}"
            )
        if not raw_value.strip():
            raise TrackerConfigError(
                f"ligne {line_number} : valeur vide pour la cle {key!r}"
            )
        if key in parameters:
            raise TrackerConfigError(f"cle dupliquee : {key!r}")
        parameters[key] = _parse_scalar(raw_value)
    return parameters


def _require_number(parameters: dict[str, Any], key: str) -> float:
    value = parameters[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackerConfigError(f"{key} doit etre numerique, recu {value!r}")
    return float(value)


def validate_tracker_config(parameters: dict[str, Any]) -> dict[str, Any]:
    """Valide les cles ByteTrack et leurs bornes.

    Le dictionnaire retourne est une copie : l'appelant peut le consigner sans
    risquer de modifier la configuration chargee.
    """
    missing = [key for key in REQUIRED_KEYS if key not in parameters]
    if missing:
        raise TrackerConfigError(f"cles manquantes : {', '.join(missing)}")

    tracker_type = parameters["tracker_type"]
    if not isinstance(tracker_type, str) or not tracker_type:
        raise TrackerConfigError("tracker_type doit etre une chaine non vide")

    for key in THRESHOLD_KEYS:
        value = _require_number(parameters, key)
        if not 0.0 <= value <= 1.0:
            raise TrackerConfigError(f"{key} hors de [0, 1] : {value}")

    buffer = parameters["track_buffer"]
    if isinstance(buffer, bool) or not isinstance(buffer, int) or buffer < 1:
        raise TrackerConfigError(f"track_buffer doit etre un entier >= 1, recu {buffer!r}")

    if not isinstance(parameters["fuse_score"], bool):
        raise TrackerConfigError("fuse_score doit valoir true ou false")

    high = _require_number(parameters, "track_high_thresh")
    low = _require_number(parameters, "track_low_thresh")
    if high < low:
        raise TrackerConfigError(
            f"track_high_thresh ({high}) doit etre >= track_low_thresh ({low})"
        )

    return dict(parameters)


def load_tracker_config(path: str | Path) -> dict[str, Any]:
    """Charge et valide un fichier tracker ; leve si le fichier est absent."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"configuration tracker introuvable : {target}")
    parameters = parse_tracker_yaml(target.read_text(encoding="utf-8"))
    return validate_tracker_config(parameters)


def sha256_file(path: str | Path) -> str:
    """SHA-256 d'un fichier, lu par blocs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TrackerFingerprint:
    """Bloc de manifeste decrivant le tracker reellement utilise."""

    path: str
    sha256: str
    tracker_type: str
    parameters: dict[str, Any]
    track_buffer_frames: int
    track_buffer_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "tracker_type": self.tracker_type,
            "parameters": dict(self.parameters),
            "track_buffer_frames": self.track_buffer_frames,
            "track_buffer_s": self.track_buffer_s,
            "track_point": "bbox_center",
            "shelf_point": "bottom_center",
            "evaluation_scope": "same_clip",
        }


def tracker_fingerprint(
    tracker: str | Path,
    fps_effective: float | None = None,
    project_root: str | Path | None = None,
) -> TrackerFingerprint:
    """Construit le bloc manifeste du tracker.

    ``fps_effective`` est le FPS apres ``sample_stride`` : c'est la cadence
    reelle des frames vues par ByteTrack, donc la base correcte pour convertir
    ``track_buffer`` (en frames) en secondes.
    """
    resolved = resolve_tracker_path(tracker, project_root)
    parameters = load_tracker_config(resolved)
    buffer_frames = int(parameters["track_buffer"])
    buffer_s = (
        round(buffer_frames / fps_effective, 4)
        if fps_effective is not None and fps_effective > 0
        else None
    )
    return TrackerFingerprint(
        path=str(tracker),
        sha256=sha256_file(resolved),
        tracker_type=str(parameters["tracker_type"]),
        parameters=parameters,
        track_buffer_frames=buffer_frames,
        track_buffer_s=buffer_s,
    )
