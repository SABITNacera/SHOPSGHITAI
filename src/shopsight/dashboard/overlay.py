"""Lecture navigateur des overlays de tracking.

Les overlays historiques sont encodes en MPEG-4 Part 2 (fourcc ``mp4v`` dans un
conteneur ``.mp4``). Ce format n'est pas decodable par les balises ``<video>``
des navigateurs modernes : ils proposent alors un telechargement au lieu de
lire la video. Cette couche detecte le codec et produit, si necessaire, une
copie H.264 lisible dans le navigateur (FFmpeg si disponible, sinon les
encodeurs d'OpenCV ou un repli WebM).

La conversion est locale, sans reseau, et mise en cache dans le dossier
temporaire du systeme, hors des artefacts du run : le dashboard reste en
lecture seule.

Les copies MP4 sont remuxees en « faststart » (``moov`` avant ``mdat``) : le
navigateur lit alors la duree et demarre la lecture sans telecharger tout le
fichier, ce qui evite l'affichage ``00:00`` suivi d'une fenetre de
telechargement sur les clients qui n'exploitent pas les requetes ``Range``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from functools import lru_cache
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

#: Encodeurs H.264 recherches dans FFmpeg, par ordre de preference.
_FFMPEG_ENCODERS: tuple[str, ...] = (
    "libx264",
    "h264_mf",
    "libopenh264",
    "h264_nvenc",
    "h264_qsv",
    "h264_amf",
)

#: Version du conteneur produit ; invalide le cache si le remux change.
_FORMAT_VERSION = "ffmpeg-faststart-v1"

#: Boîtes conteneurs parcourues pour trouver les tables ``stco``/``co64``.
_MP4_CONTAINER_BOXES = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl"})


def _box_header(
    buffer: bytes | bytearray, position: int, end: int
) -> tuple[bytes, int, int] | None:
    """Lit un en-tête de boîte MP4 dans ``buffer``.

    Retourne ``(type, taille, taille d'en-tête)`` ou ``None`` quand la boîte
    est tronquée ou incohérente.
    """
    if position + 8 > end:
        return None
    size = int.from_bytes(buffer[position : position + 4], "big")
    kind = bytes(buffer[position + 4 : position + 8])
    header = 8
    if size == 1:
        if position + 16 > end:
            return None
        size = int.from_bytes(buffer[position + 8 : position + 16], "big")
        header = 16
    elif size == 0:
        size = end - position
    if size < header or position + size > end:
        return None
    return kind, size, header


def _scan_boxes(
    handle: Any, start: int, end: int
) -> list[tuple[bytes, int, int, int]]:
    """Scanne les boîtes de premier niveau d'un fichier MP4.

    Retourne ``(type, position, taille, taille d'en-tête)``. Une liste vide
    signale un fichier qui n'est pas un MP4 de boîtes exploitable.
    """
    boxes: list[tuple[bytes, int, int, int]] = []
    position = start
    while position + 8 <= end:
        handle.seek(position)
        header_bytes = handle.read(16)
        if len(header_bytes) < 8:
            return []
        size = int.from_bytes(header_bytes[:4], "big")
        kind = header_bytes[4:8]
        header = 8
        if size == 1:
            if len(header_bytes) < 16:
                return []
            size = int.from_bytes(header_bytes[8:16], "big")
            header = 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            return []
        boxes.append((kind, position, size, header))
        position += size
    return boxes if position == end else []


def _mp4_layout(path: Path) -> list[tuple[bytes, int, int, int]]:
    """Boîtes de premier niveau du fichier, ou liste vide si illisible."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            return _scan_boxes(handle, 0, end)
    except OSError:
        return []


def _mp4_needs_faststart(path: Path) -> bool:
    """Vrai si ``moov`` est placé après ``mdat`` (pas de faststart)."""
    boxes = _mp4_layout(path)
    if not boxes:
        return False
    kinds = [box[0] for box in boxes]
    if kinds.count(b"moov") != 1 or kinds.count(b"mdat") != 1:
        return False
    return kinds.index(b"moov") > kinds.index(b"mdat")


def _patch_offset_table(
    buffer: bytearray,
    payload: int,
    end: int,
    kind: bytes,
    delta: int,
    payload_start: int,
    payload_end: int,
) -> bool:
    """Décale les offsets de chunks d'une table ``stco`` ou ``co64``."""
    width = 4 if kind == b"stco" else 8
    if payload + 8 > end:
        return False
    count = int.from_bytes(buffer[payload + 4 : payload + 8], "big")
    cursor = payload + 8
    if cursor + count * width > end:
        return False
    limit = 1 << (8 * width)
    for _ in range(count):
        value = int.from_bytes(buffer[cursor : cursor + width], "big")
        if not payload_start <= value < payload_end:
            return False
        shifted = value + delta
        if shifted >= limit:
            return False
        buffer[cursor : cursor + width] = shifted.to_bytes(width, "big")
        cursor += width
    return True


def _patch_chunk_offsets(
    buffer: bytearray,
    start: int,
    end: int,
    delta: int,
    payload_start: int,
    payload_end: int,
) -> bool:
    """Parcourt récursivement ``moov`` et corrige les offsets de chunks."""
    position = start
    while position + 8 <= end:
        header = _box_header(buffer, position, end)
        if header is None:
            return False
        kind, size, header_size = header
        payload = position + header_size
        if kind in _MP4_CONTAINER_BOXES:
            if not _patch_chunk_offsets(
                buffer, payload, position + size, delta, payload_start, payload_end
            ):
                return False
        elif kind in (b"stco", b"co64") and not _patch_offset_table(
            buffer,
            payload,
            position + size,
            kind,
            delta,
            payload_start,
            payload_end,
        ):
            return False
        position += size
    return position == end


def _faststart_mp4(source: Path, target: Path) -> bool:
    """Copie ``source`` en plaçant ``moov`` avant ``mdat``.

    Les offsets de chunks (``stco``/``co64``) sont corrigés du déplacement de
    ``mdat``. Le fichier source n'est jamais modifié ; ``target`` n'apparaît
    qu'en cas de succès.
    """
    boxes = _mp4_layout(source)
    if not boxes:
        return False
    kinds = [box[0] for box in boxes]
    if kinds.count(b"moov") != 1 or kinds.count(b"mdat") != 1:
        return False
    moov_index = kinds.index(b"moov")
    mdat_index = kinds.index(b"mdat")
    if moov_index < mdat_index:
        return False
    _, moov_position, moov_size, _ = boxes[moov_index]
    _, mdat_position, mdat_size, mdat_header = boxes[mdat_index]
    partial = target.with_name(f"{target.name}.part")
    try:
        with source.open("rb") as handle:
            handle.seek(moov_position)
            moov = bytearray(handle.read(moov_size))
            if len(moov) != moov_size:
                return False
            prefix_end = min(mdat_position, moov_position)
            delta = (prefix_end + moov_size) - mdat_position
            payload_start = mdat_position + mdat_header
            payload_end = mdat_position + mdat_size
            if delta <= 0 or not _patch_chunk_offsets(
                moov, 0, len(moov), delta, payload_start, payload_end
            ):
                return False
            with partial.open("wb") as output:
                wrote_moov = False
                for kind, position, size, _ in boxes:
                    if kind == b"moov":
                        continue
                    if kind == b"mdat" and not wrote_moov:
                        output.write(moov)
                        wrote_moov = True
                    handle.seek(position)
                    remaining = size
                    while remaining:
                        chunk = handle.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise OSError("lecture MP4 interrompue")
                        output.write(chunk)
                        remaining -= len(chunk)
                if not wrote_moov:
                    return False
        os.replace(partial, target)
        return True
    except OSError:
        return False
    finally:
        partial.unlink(missing_ok=True)


def _faststart_in_place(path: Path) -> bool:
    """Remuxe ``path`` en faststart ; ``False`` laisse le fichier intact."""
    if not _mp4_needs_faststart(path):
        return True
    partial = path.with_name(f"{path.name}.faststart.mp4")
    try:
        if not _faststart_mp4(path, partial):
            return False
        os.replace(partial, path)
        return True
    finally:
        partial.unlink(missing_ok=True)


def _usable_copy(path: Path) -> bool:
    """Vrai si ``path`` est une copie non vide, lisible et faststart si MP4."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
    except OSError:
        return False
    if not is_browser_playable(path):
        return False
    return not (path.suffix.lower() == ".mp4" and _mp4_needs_faststart(path))


def _ffmpeg_candidates() -> Iterator[Path]:
    """Chemins FFmpeg candidats, sans dépendre du ``PATH`` de l'utilisateur."""
    explicit = os.environ.get("SHOPSIGHT_FFMPEG")
    if explicit:
        yield Path(explicit)
    found = shutil.which("ffmpeg")
    if found:
        yield Path(found)

    roots = [Path(sys.prefix), Path(sys.base_prefix)]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        roots.append(Path(conda_prefix))
    if os.name == "nt":
        program_data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        home = Path.home()
        roots.extend(
            [
                program_data / "anaconda3",
                program_data / "miniconda3",
                program_data / "miniforge3",
                home / "anaconda3",
                home / "miniconda3",
                home / "miniforge3",
            ]
        )

    seen: set[Path] = set()
    for root in roots:
        for candidate in (
            root / "Library" / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"),
            root / "bin" / "ffmpeg",
        ):
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _ffmpeg_executable() -> Path | None:
    """Premier exécutable FFmpeg utilisable, ou ``None``."""
    for candidate in _ffmpeg_candidates():
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        except OSError:
            continue
    return None


@lru_cache(maxsize=8)
def _ffmpeg_encoder(executable: str) -> str | None:
    """Encodeur H.264 disponible dans cet exécutable FFmpeg."""
    try:
        completed = subprocess.run(
            [executable, "-hide_banner", "-loglevel", "error", "-encoders"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = f"{completed.stdout}\n{completed.stderr}".lower()
    for encoder in _FFMPEG_ENCODERS:
        if f" {encoder} " in output:
            return encoder
    return None


def _ffmpeg_backend() -> tuple[Path, str] | None:
    """Couple (exécutable, encodeur H.264) si FFmpeg peut produire un MP4."""
    executable = _ffmpeg_executable()
    if executable is None:
        return None
    encoder = _ffmpeg_encoder(str(executable))
    if encoder is None:
        return None
    return executable, encoder


def _ffmpeg_command(
    executable: Path,
    encoder: str,
    width: int,
    height: int,
    fps: float,
    target: Path,
) -> list[str]:
    """Commande FFmpeg qui encode des frames BGR brutes en MP4 faststart."""
    command = [
        str(executable),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        encoder,
    ]
    if encoder == "libx264":
        command.extend(["-preset", "veryfast", "-crf", "20"])
    elif encoder == "h264_mf":
        command.extend(
            [
                "-rate_control",
                "pc_vbr",
                "-b:v",
                "4M",
                "-maxrate",
                "6M",
                "-bufsize",
                "8M",
            ]
        )
    else:
        command.extend(["-b:v", "4M"])
    command.extend(
        [
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )
    return command


def _transcode_with_ffmpeg(
    source: Path,
    target: Path,
    segments: Sequence[dict[str, Any]] | None = None,
) -> bool:
    """Réencode en H.264 faststart via FFmpeg ; ``target`` seulement en succès.

    Les frames sont lues par OpenCV (pour tracer les segments) puis envoyées à
    FFmpeg en ``bgr24`` sur l'entrée standard. Cela évite de dépendre de
    l'encodeur H.264 d'OpenCV, souvent absent des roues ``opencv-python``.
    """
    backend = _ffmpeg_backend()
    if backend is None:
        return False
    executable, encoder = backend

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        return False

    partial = target.with_name(f"{target.stem}.part{target.suffix}")
    process: subprocess.Popen[bytes] | None = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            return False

        process = subprocess.Popen(
            _ffmpeg_command(executable, encoder, width, height, fps, partial),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if process.stdin is None:
            return False
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if segments:
                draw_shelf_segments(frame, segments)
            process.stdin.write(frame.tobytes())
        process.stdin.close()

        if process.wait(timeout=900) != 0:
            return False
        if not partial.is_file() or partial.stat().st_size == 0:
            return False
        if _mp4_needs_faststart(partial):
            _faststart_in_place(partial)
        if not _usable_copy(partial):
            return False
        os.replace(partial, target)
        return True
    except (BrokenPipeError, OSError, subprocess.SubprocessError):
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        return False
    finally:
        capture.release()
        if process is not None:
            if process.stdin is not None and not process.stdin.closed:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            if process.poll() is None:
                process.kill()
                process.wait()
        partial.unlink(missing_ok=True)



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
    payload = (
        f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{_FORMAT_VERSION}"
    )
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

    - Si le codec est déjà lisible et qu'aucun segment n'est à tracer, la
      source est retournée ; si son MP4 n'est pas en faststart, une copie
      remuxée est mise en cache.
    - Sinon, une copie H.264 faststart est générée une seule fois dans un cache
      temporaire, puis réutilisée tant que la source et les segments ne
      changent pas. FFmpeg est utilisé en priorité (via ``SHOPSIGHT_FFMPEG``,
      le ``PATH`` ou une installation Conda locale) ; les encodeurs d'OpenCV
      puis WebM restent des replis. ``segments`` trace les segments d'étagère
      déclarés par le run (coordonnées normalisées) sur chaque frame.
    - Si aucune conversion ne réussit, ``source`` est retourné : l'appelant
      garde la main pour afficher un message explicite.
    """
    source = Path(source)
    target_dir = Path(cache_dir) if cache_dir is not None else overlay_cache_dir()

    if is_browser_playable(source) and not segments:
        if not _mp4_needs_faststart(source):
            return source
        key = _cache_key(source, segments)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{source.stem}-{key}-faststart.mp4"
        if _usable_copy(target):
            return target
        if _faststart_mp4(source, target) and _usable_copy(target):
            return target
        target.unlink(missing_ok=True)
        return source

    target_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(source, segments)

    h264_target = target_dir / f"{source.stem}-{key}-h264.mp4"
    if _usable_copy(h264_target):
        return h264_target
    if _transcode_with_ffmpeg(source, h264_target, segments):
        return h264_target
    h264_target.unlink(missing_ok=True)

    for codec, extension in _ENCODER_CANDIDATES:
        target = target_dir / f"{source.stem}-{key}-{codec.lower()}{extension}"
        if target.is_file() and target.stat().st_size > 0:
            if extension == ".mp4" and _mp4_needs_faststart(target):
                _faststart_in_place(target)
            if _usable_copy(target):
                return target
            target.unlink(missing_ok=True)
        if not (_transcode(source, target, codec, segments) and _usable_copy(target)):
            target.unlink(missing_ok=True)
            continue
        if extension == ".mp4":
            _faststart_in_place(target)
        return target

    return source
