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
import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

#: Version du tracé des segments ; invalide le cache si le rendu change.
_SEGMENT_RENDERER_VERSION = "segments-v5"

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


def _cache_key(
    source: Path, segments: Sequence[dict[str, Any]] | None = None
) -> str:
    stat = source.stat()
    payload = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    if segments:
        canonical = json.dumps(
            list(segments), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        payload += f"|{_SEGMENT_RENDERER_VERSION}|{canonical}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def draw_shelf_segments(
    frame: np.ndarray, segments: Sequence[dict[str, Any]]
) -> np.ndarray:
    """Trace les segments d'étagère déclarés sur ``frame`` (BGR, en place).

    Chaque segment porte ``segment_id`` et ``x1``/``y1``/``x2``/``y2`` en
    coordonnées normalisées ``0..1``. Un liseré sombre précède le trait vert
    pour rester lisible sur les sols clairs comme sur les zones sombres.
    """
    height, width = frame.shape[:2]
    for segment in segments:
        try:
            x1 = float(segment["x1"])
            y1 = float(segment["y1"])
            x2 = float(segment["x2"])
            y2 = float(segment["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        point1 = (int(round(x1 * width)), int(round(y1 * height)))
        point2 = (int(round(x2 * width)), int(round(y2 * height)))
        cv2.line(frame, point1, point2, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(frame, point1, point2, (0, 220, 0), 3, cv2.LINE_AA)
        for point in (point1, point2):
            cv2.circle(frame, point, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 3, (0, 220, 0), -1, cv2.LINE_AA)
        label = str(segment.get("segment_id") or "").strip()
        if not label:
            continue
        middle = ((point1[0] + point2[0]) / 2, (point1[1] + point2[1]) / 2)
        delta_x = point2[0] - point1[0]
        delta_y = point2[1] - point1[1]
        length = math.hypot(delta_x, delta_y) or 1.0
        normal_x, normal_y = -delta_y / length, delta_x / length
        if normal_y > 0:  # prefer the upper side of the frame
            normal_x, normal_y = -normal_x, -normal_y
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        # Décalage le long de la normale, assez grand pour que la boîte du
        # libellé ne recouvre jamais le trait qu'elle annote.
        half_width = text_width / 2 + 2
        half_height = (text_height + baseline + 4) / 2
        distance = abs(normal_x) * half_width + abs(normal_y) * half_height + 6
        origin_x = 0
        origin_y = 0
        placed = False
        for side in (1, -1):
            center_x = middle[0] + normal_x * distance * side
            center_y = middle[1] + normal_y * distance * side
            candidate_x = int(round(center_x - text_width / 2))
            candidate_y = int(round(center_y + (text_height - baseline) / 2))
            top = candidate_y - text_height - 2
            bottom = candidate_y + baseline + 2
            if (
                candidate_x >= 1
                and candidate_x + text_width <= width - 1
                and top >= 1
                and bottom <= height - 1
            ):
                origin_x, origin_y = candidate_x, candidate_y
                placed = True
                break
        if not placed:
            # Repli dans un coin, du côté opposé au milieu du segment.
            origin_x = (
                2 if middle[0] <= width / 2 else max(2, width - text_width - 2)
            )
            if middle[1] > height / 2:
                origin_y = text_height + 2
            else:
                origin_y = max(text_height + 2, height - baseline - 3)
        cv2.rectangle(
            frame,
            (origin_x - 2, origin_y - text_height - 2),
            (origin_x + text_width + 2, origin_y + baseline + 2),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (origin_x, origin_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def _transcode(
    source: Path,
    target: Path,
    codec: str,
    segments: Sequence[dict[str, Any]] | None = None,
) -> bool:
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
            if segments:
                draw_shelf_segments(frame, segments)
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
    source: str | Path,
    cache_dir: str | Path | None = None,
    segments: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """Retourne un fichier lisible par le navigateur pour cet overlay.

    - Si le codec est déjà lisible et qu'aucun segment n'est à tracer,
      ``source`` est retourné tel quel.
    - Sinon, une copie H.264 (ou WebM VP9/VP8) est générée une seule fois dans
      un cache temporaire, puis réutilisée tant que la source et les segments
      ne changent pas. ``segments`` trace les segments d'étagère déclarés par
      le run (coordonnées normalisées) sur chaque frame de la copie.
    - Si aucune conversion ne réussit, ``source`` est retourné : l'appelant
      garde la main pour afficher un message explicite.
    """
    source = Path(source)
    if is_browser_playable(source) and not segments:
        return source

    target_dir = Path(cache_dir) if cache_dir is not None else overlay_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(source, segments)

    for codec, extension in _ENCODER_CANDIDATES:
        target = target_dir / f"{source.stem}-{key}-{codec.lower()}{extension}"
        if target.is_file() and target.stat().st_size > 0:
            if is_browser_playable(target):
                return target
            target.unlink(missing_ok=True)
        if _transcode(source, target, codec, segments) and is_browser_playable(target):
            return target
        target.unlink(missing_ok=True)

    return source
