"""Lecture navigateur des overlays de tracking.

Les overlays historiques sont encodes en MPEG-4 Part 2 (fourcc ``mp4v`` dans un
conteneur ``.mp4``). Ce format n'est pas decodable par les balises ``<video>``
des navigateurs modernes : ils proposent alors un telechargement au lieu de
lire la video. Cette couche detecte le codec et produit, si necessaire, une
copie H.264/WebM lisible dans le navigateur.

La conversion est locale, sans reseau, et mise en cache dans le dossier
temporaire du systeme, hors des artefacts du run : le dashboard reste en
lecture seule.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2

#: Codecs que les navigateurs recents lisent directement dans ``<video>``.
BROWSER_PLAYABLE_FOURCCS = frozenset(
    {"avc1", "avc3", "h264", "vp80", "vp90", "vp09", "av01"}
)

#: Encodeurs essayes dans l'ordre pour produire une copie lisible.
_ENCODER_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("avc1", ".mp4"),
    ("VP90", ".webm"),
    ("VP80", ".webm"),
)


def fourcc_name(path: str | Path) -> str | None:
    """Nom du codec vidéo tel que lu par OpenCV, ou ``None`` si illisible."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    try:
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    if code <= 0:
        return None
    name = "".join(chr((code >> (8 * index)) & 0xFF) for index in range(4))
    return name.strip() or None


def is_browser_playable(path: str | Path) -> bool:
    """Vrai si le codec et la première frame sont lisibles sans erreur."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return False
    try:
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
        if code <= 0:
            return False
        name = "".join(chr((code >> (8 * index)) & 0xFF) for index in range(4))
        if name.strip().lower() not in BROWSER_PLAYABLE_FOURCCS:
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None and frame.size > 0)
    finally:
        capture.release()


def overlay_cache_dir() -> Path:
    """Dossier de cache temporaire des copies converties (hors ``runs/``)."""
    return Path(tempfile.gettempdir()) / "shopsight_overlay_cache"


def _cache_key(source: Path) -> str:
    stat = source.stat()
    payload = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _transcode(source: Path, target: Path, codec: str) -> bool:
    """Réencode ``source`` vers ``target`` ; laisse ``target`` absent en échec."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        return False
    writer: cv2.VideoWriter | None = None
    partial = target.with_name(f"{target.stem}.part{target.suffix}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            return False
        writer = cv2.VideoWriter(
            str(partial), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if not writer.isOpened():
            return False
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
        writer.release()
        writer = None
        if not partial.is_file() or partial.stat().st_size == 0:
            return False
        os.replace(partial, target)
        return True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if partial.exists():
            partial.unlink(missing_ok=True)


def browser_playable_overlay(
    source: str | Path, cache_dir: str | Path | None = None
) -> Path:
    """Retourne un fichier lisible par le navigateur pour cet overlay.

    - Si le codec est déjà lisible, ``source`` est retourné tel quel.
    - Sinon, une copie H.264 (ou WebM VP9/VP8) est générée une seule fois dans
      un cache temporaire, puis réutilisée tant que la source ne change pas.
    - Si aucune conversion ne réussit, ``source`` est retourné : l'appelant
      garde la main pour afficher un message explicite.
    """
    source = Path(source)
    if is_browser_playable(source):
        return source

    target_dir = Path(cache_dir) if cache_dir is not None else overlay_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(source)

    for codec, extension in _ENCODER_CANDIDATES:
        target = target_dir / f"{source.stem}-{key}-{codec.lower()}{extension}"
        if target.is_file() and target.stat().st_size > 0:
            if is_browser_playable(target):
                return target
            target.unlink(missing_ok=True)
        if _transcode(source, target, codec) and is_browser_playable(target):
            return target
        target.unlink(missing_ok=True)

    return source
