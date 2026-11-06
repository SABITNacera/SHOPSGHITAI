"""Lecture video et empreinte de fichier.

OpenCV est utilise pour le decodage : aucune dependance FFmpeg externe.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Metadonnees verifiees d'un fichier video."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: str | Path) -> VideoInfo:
    """Ouvre la video et lit ses proprietes ; leve si le decodage echoue."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"video introuvable : {file_path}")

    capture = cv2.VideoCapture(str(file_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"impossible d'ouvrir la video : {file_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        raise ValueError(f"resolution invalide ({width}x{height}) pour {file_path}")
    if not 1.0 <= fps <= 240.0:
        raise ValueError(f"fps invalide ({fps}) pour {file_path}")
    if frame_count <= 0:
        raise ValueError(f"nombre de frames invalide ({frame_count}) pour {file_path}")

    return VideoInfo(
        path=str(file_path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        size_bytes=file_path.stat().st_size,
        sha256=sha256_file(file_path),
    )


def iter_frames(
    path: str | Path,
    fps: float,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Itere ``(frame_idx, timestamp_s, frame_bgr)`` en respectant ``stride``.

    ``frame_idx`` est l'index reel dans le fichier (pas le rang d'iteration),
    ce qui garde les timestamps exacts meme avec un sous-echantillonnage.
    """
    if stride < 1:
        raise ValueError(f"stride invalide : {stride}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"impossible d'ouvrir la video : {path}")

    emitted = 0
    index = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if index % stride != 0:
                continue
            yield index, index / fps, frame
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break
    finally:
        capture.release()
