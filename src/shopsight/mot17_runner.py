"""Runner reproductible MOT17 : ``img1`` -> ``tracks.parquet`` + manifeste.

Le runner ne telecharge rien et ne devine aucune verite terrain : il lit une
sequence MOT17 deja placee dans ``datasets/``, applique le detecteur suivi de
ByteTrack, puis ecrit des pistes 0-based directement consommables par
``scripts/evaluate_tracking.py``.

Le split est explicite (``config/mot17_split.json``) : les sequences de
developpement servent au reglage, les sequences de test restent verrouillees
jusqu'a une commande accompagnée de ``--confirm-test``. Un resultat sur MOT17
reste un benchmark public : il ne prouve ni la generalisation au magasin, ni la
justesse du Re-ID, ni un comptage client.
"""

from __future__ import annotations

import configparser
import datetime as dt
import hashlib
import json
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import pandas as pd

from shopsight.artifacts import write_json, write_table
from shopsight.config import DetectorConfig
from shopsight.perception.detector import Detection
from shopsight.perception.tracker import sha256_file

TRACK_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "conf",
)
EVALUATION_SCOPE = "mot17_public_benchmark"
STATUS_TRACKS_WRITTEN = "TRACKS_WRITTEN"
SPLIT_MODES: tuple[str, ...] = ("dev", "test", "all")

#: Sequences ``train`` de MOT17. Le split ``test`` du jeu public ne publie pas
#: sa verite terrain : il n'est donc jamais utilise ici.
MOT17_SEQUENCES: tuple[str, ...] = tuple(
    f"MOT17-{number:02d}-{variant}"
    for number in (2, 4, 5, 9, 10, 11, 13)
    for variant in ("DPM", "FRCNN", "SDP")
)


class TrackDetector(Protocol):
    """Contrat minimal attendu du detecteur par ce runner."""

    config: DetectorConfig

    @property
    def model_path(self) -> str: ...

    @property
    def tracker_path(self) -> str: ...

    def load(self) -> None: ...

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]: ...


@dataclass(frozen=True)
class Mot17Split:
    """Separation developpement / test d'un sous-ensemble MOT17."""

    dataset: str
    source_split: str
    variant: str
    dev: tuple[str, ...]
    test: tuple[str, ...]
    test_locked: bool
    protocol: str

    def sequences(self, which: str = "all") -> tuple[str, ...]:
        if which == "dev":
            return self.dev
        if which == "test":
            return self.test
        if which == "all":
            return self.dev + self.test
        raise ValueError(f"split inconnu : {which!r} (attendu : {', '.join(SPLIT_MODES)})")

    def split_of(self, sequence: str) -> str | None:
        if sequence in self.dev:
            return "dev"
        if sequence in self.test:
            return "test"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "source_split": self.source_split,
            "variant": self.variant,
            "dev": list(self.dev),
            "test": list(self.test),
            "test_locked": self.test_locked,
            "protocol": self.protocol,
        }


@dataclass(frozen=True)
class SequenceInfo:
    """Metadonnees lues dans ``seqinfo.ini``."""

    directory: Path
    name: str
    image_dir: str
    image_ext: str
    fps: float
    seq_length: int
    width: int
    height: int

    @property
    def images_directory(self) -> Path:
        return self.directory / self.image_dir


@dataclass(frozen=True)
class SequenceRunResult:
    """Chemin et compteurs d'une sequence traitee."""

    sequence: str
    n_frames: int
    n_boxes: int
    n_tracks: int
    elapsed_s: float
    tracks_path: Path
    manifest_path: Path


def _sequence_tuple(value: Any, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} doit etre une liste non vide de sequences MOT17")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or item not in MOT17_SEQUENCES:
            raise ValueError(f"sequence MOT17 inconnue dans {key} : {item!r}")
        if item in result:
            raise ValueError(f"sequence dupliquee dans {key} : {item}")
        result.append(item)
    return tuple(result)


def load_split_config(path: str | Path) -> Mot17Split:
    """Charge et valide le split ; refuse tout recouvrement dev/test."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"configuration de split introuvable : {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"configuration de split invalide ({target}) : {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"configuration de split invalide ({target}) : objet JSON attendu")

    required = ("dataset", "source_split", "variant", "dev", "test", "test_locked", "protocol")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"cle(s) obligatoire(s) manquante(s) : {', '.join(missing)}")

    for key in ("dataset", "source_split", "variant", "protocol"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"{key} doit etre une chaine non vide")

    dev = _sequence_tuple(payload["dev"], "dev")
    test = _sequence_tuple(payload["test"], "test")
    overlap = sorted(set(dev) & set(test))
    if overlap:
        raise ValueError(f"dev et test doivent etre disjoints ; communs : {', '.join(overlap)}")

    variant = payload["variant"].strip()
    for key, sequences in (("dev", dev), ("test", test)):
        wrong = [name for name in sequences if not name.endswith(f"-{variant}")]
        if wrong:
            raise ValueError(
                f"variante {variant} attendue dans {key} ; sequences incompatibles : "
                f"{', '.join(wrong)}"
            )

    test_locked = payload["test_locked"]
    if not isinstance(test_locked, bool):
        raise ValueError("test_locked doit etre un booleen")

    return Mot17Split(
        dataset=payload["dataset"].strip(),
        source_split=payload["source_split"].strip(),
        variant=variant,
        dev=dev,
        test=test,
        test_locked=test_locked,
        protocol=payload["protocol"].strip(),
    )


def ensure_test_allowed(
    split: Mot17Split,
    mode: str,
    *,
    confirm_test: bool = False,
) -> None:
    """Interdit une execution test/all sans confirmation explicite."""
    if mode not in SPLIT_MODES:
        raise ValueError(f"split inconnu : {mode!r}")
    if mode in ("test", "all") and split.test_locked and not confirm_test:
        raise PermissionError(
            "sequence de test verrouillee : relancer avec --confirm-test "
            "apres avoir fige les choix de developpement"
        )


def resolve_sequence(
    dataset_root: str | Path,
    name: str,
    *,
    source_split: str = "train",
) -> Path:
    """Retourne le dossier de la sequence, sans verifier qu'il existe encore."""
    if name not in MOT17_SEQUENCES:
        raise ValueError(f"sequence MOT17 inconnue : {name}")
    return Path(dataset_root) / source_split / name


def _parse_positive_int(section: configparser.SectionProxy, key: str) -> int:
    try:
        value = int(section[key])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{key} invalide dans seqinfo.ini : {error}") from error
    if value <= 0:
        raise ValueError(f"{key} doit etre strictement positif : {value}")
    return value


def read_sequence_info(sequence: str | Path) -> SequenceInfo:
    """Lit ``seqinfo.ini`` et valide les champs utilises par le runner."""
    directory = Path(sequence)
    seqinfo = directory / "seqinfo.ini"
    if not seqinfo.is_file():
        raise FileNotFoundError(f"seqinfo.ini introuvable : {seqinfo}")

    parser = configparser.ConfigParser(interpolation=None)
    parser.read(seqinfo, encoding="utf-8")
    if not parser.has_section("Sequence"):
        raise ValueError(f"section [Sequence] absente de {seqinfo}")
    section = parser["Sequence"]

    name = section.get("name", "").strip()
    if not name:
        raise ValueError(f"name absent de {seqinfo}")

    image_dir = section.get("imDir", "").strip()
    image_parts = Path(image_dir).parts
    if (
        not image_dir
        or Path(image_dir).is_absolute()
        or ".." in image_parts
        or len(image_parts) != 1
    ):
        raise ValueError(f"imDir invalide dans {seqinfo} : {image_dir!r}")

    image_ext = section.get("imExt", ".jpg").strip()
    if not image_ext:
        raise ValueError(f"imExt absent de {seqinfo}")
    if not image_ext.startswith("."):
        image_ext = f".{image_ext}"

    try:
        fps = float(section["frameRate"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"frameRate invalide dans {seqinfo} : {error}") from error
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"frameRate doit etre strictement positif : {fps}")

    return SequenceInfo(
        directory=directory.resolve(),
        name=name,
        image_dir=image_dir,
        image_ext=image_ext,
        fps=fps,
        seq_length=_parse_positive_int(section, "seqLength"),
        width=_parse_positive_int(section, "imWidth"),
        height=_parse_positive_int(section, "imHeight"),
    )


def list_sequence_frames(info: SequenceInfo) -> list[Path]:
    """Liste ``img1`` de facon numerique et exige les frames ``1..seqLength``."""
    images = info.images_directory
    if not images.is_dir():
        raise ValueError(f"dossier d'images introuvable : {images}")

    numbered: dict[int, Path] = {}
    for path in images.glob(f"*{info.image_ext}"):
        try:
            number = int(path.stem)
        except ValueError:
            continue
        if number in numbered:
            raise ValueError(f"frame dupliquee : {number} dans {images}")
        numbered[number] = path

    expected = set(range(1, info.seq_length + 1))
    actual = set(numbered)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ValueError(
            f"frame manquante dans {images} : {len(missing)} frame(s), "
            f"premiere absente = {missing[0]}"
        )
    if extra:
        raise ValueError(f"frame en trop dans {images} : {extra[:5]}")
    return [numbered[number] for number in range(1, info.seq_length + 1)]


def hash_frames(frames: Iterable[str | Path]) -> str:
    """Empreinte SHA-256 du nom et du contenu de chaque frame, dans l'ordre."""
    digest = hashlib.sha256()
    for frame in frames:
        path = Path(frame)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_detector_config(
    model: str | Path = "models/yolo11n.pt",
    tracker: str | Path = "config/bytetrack.yaml",
    *,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 1280,
    device: str = "cpu",
    max_det: int = 300,
) -> DetectorConfig:
    """Configuration MOT17 : classe personne uniquement, sans filtre retail."""
    return DetectorConfig(
        model_path=str(model),
        tracker=str(tracker),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        classes=[0],
        max_det=max_det,
    )


def _detection_row(detection: Detection) -> dict[str, float | int]:
    x1, y1, x2, y2 = (float(value) for value in detection.bbox)
    values = (x1, y1, x2, y2, float(detection.conf))
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"boite non finie pour track {detection.track_id} : {detection.bbox}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"boite invalide pour track {detection.track_id} : "
            f"largeur={x2 - x1}, hauteur={y2 - y1}"
        )
    if detection.track_id < 0:
        raise ValueError(f"track_id negatif : {detection.track_id}")
    if not 0.0 <= float(detection.conf) <= 1.0:
        raise ValueError(f"confiance hors de [0, 1] : {detection.conf}")
    return {
        "frame_idx": int(detection.frame_idx),
        "track_id": int(detection.track_id),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "conf": float(detection.conf),
    }


def _tracks_frame(rows: list[dict[str, float | int]]) -> pd.DataFrame:
    tracks = pd.DataFrame(rows, columns=list(TRACK_COLUMNS))
    return tracks.astype(
        {
            "frame_idx": "int64",
            "track_id": "int64",
            "x1": "float64",
            "y1": "float64",
            "x2": "float64",
            "y2": "float64",
            "conf": "float64",
        }
    )


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sequence(
    info: SequenceInfo,
    detector: TrackDetector,
    out: str | Path,
    *,
    split: str,
    split_config: Mot17Split,
    split_config_path: str | Path,
    overwrite: bool = False,
    max_frames: int | None = None,
) -> SequenceRunResult:
    """Execute une sequence et ecrit ``tracks.parquet`` + ``manifest.json``."""
    expected_split = split_config.split_of(info.name)
    if expected_split is None:
        raise ValueError(
            f"sequence absente du split {split_config_path} : {info.name} "
            "(aucune mesure hors split)"
        )
    if split != expected_split:
        raise ValueError(
            f"split incoherent pour {info.name} : {split!r} demande, {expected_split!r} attendu"
        )
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames doit etre positif : {max_frames}")

    out_path = Path(out)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"sortie deja presente : {out_path} (utiliser --force)")
    if out_path.exists() and not out_path.is_dir():
        raise FileExistsError(f"sortie existante mais pas un dossier : {out_path}")

    frames = list_sequence_frames(info)
    processed = frames[:max_frames] if max_frames is not None else frames
    frames_sha256 = hash_frames(frames)

    detector.load()
    model_path = detector.model_path
    tracker_path = detector.tracker_path
    config = detector.config

    rows: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for frame_idx, image_path in enumerate(processed):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"image illisible : {image_path}")
        for detection in detector.track(frame, frame_idx, frame_idx / info.fps):
            rows.append(_detection_row(detection))
    elapsed_s = time.perf_counter() - started

    tracks = _tracks_frame(rows)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = write_table(tracks, out_path / "tracks.parquet")
    n_tracks = int(tracks["track_id"].nunique()) if not tracks.empty else 0

    split_config_path = Path(split_config_path)
    manifest = {
        "run_id": out_path.name,
        "created_at_utc": _now_utc(),
        "status": STATUS_TRACKS_WRITTEN,
        "evaluation_scope": EVALUATION_SCOPE,
        "dataset": {
            "name": split_config.dataset,
            "source_split": split_config.source_split,
            "variant": split_config.variant,
            "split": split,
            "test_locked": split_config.test_locked,
            "protocol": split_config.protocol,
            "split_config": str(split_config_path),
            "split_config_sha256": (
                sha256_file(split_config_path) if split_config_path.is_file() else None
            ),
        },
        "sequence": {
            "name": info.name,
            "directory": str(info.directory),
            "image_dir": info.image_dir,
            "image_ext": info.image_ext,
            "n_frames": info.seq_length,
            "fps": info.fps,
            "resolution": [info.width, info.height],
            "frames_sha256": frames_sha256,
        },
        "detector": {
            "model": str(model_path),
            "model_sha256": sha256_file(model_path),
            "conf": config.conf,
            "iou": config.iou,
            "imgsz": config.imgsz,
            "device": config.device,
            "classes": list(config.classes),
            "max_det": config.max_det,
        },
        "tracker": {
            "config": str(tracker_path),
            "sha256": sha256_file(tracker_path),
        },
        "processing": {
            "n_frames_processed": len(processed),
            "elapsed_s": round(elapsed_s, 3),
            "per_frame_s": round(elapsed_s / len(processed), 4) if processed else None,
            "n_boxes": int(len(tracks)),
            "n_tracks": n_tracks,
            "max_frames": max_frames,
        },
        "predictions": {
            "path": str(tracks_path),
            "sha256": sha256_file(tracks_path),
            "n_boxes": int(len(tracks)),
            "n_tracks": n_tracks,
            "columns": list(TRACK_COLUMNS),
        },
        "note": (
            "Benchmark MOT17 public. Ces pistes ne mesurent ni la performance "
            "magasin, ni la justesse Re-ID, ni un nombre de clients."
        ),
    }
    manifest_path = write_json(manifest, out_path / "manifest.json")

    return SequenceRunResult(
        sequence=info.name,
        n_frames=len(processed),
        n_boxes=int(len(tracks)),
        n_tracks=n_tracks,
        elapsed_s=elapsed_s,
        tracks_path=tracks_path,
        manifest_path=manifest_path,
    )
