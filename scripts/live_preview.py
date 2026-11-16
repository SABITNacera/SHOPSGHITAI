"""Demonstration live separee du tracking ShopSight AI.

Ce script est **hors produit** : il ne calcule ni engagement, ni segments, ni
metriques, et n'ecrit aucun artefact canonique. Il sert uniquement a montrer
visuellement YOLO11 + ByteTrack sur une webcam, un flux RTSP ou un fichier.

Le bandeau ``DEMO LIVE - NON EVALUEE`` et les compteurs affiches (debit,
latence d'inference) interdisent de presenter cette sortie comme une mesure de
performance ou comme le pipeline offline. Aucune identite de personne n'est
revendiquee : les identifiants affiches sont ceux du tracker.

Usage :
    python scripts/live_preview.py --source 0 --zones config/zones.json
    python scripts/live_preview.py --source rtsp://camera/live --zones config/zones.json
    python scripts/live_preview.py --source videos/V01.mp4 --zones config/zones.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

import cv2
import numpy as np

from shopsight.config import DetectorConfig
from shopsight.perception import Detection, PersonDetector, resolve_model_path
from shopsight.zones import Layer, ZoneSet, draw_zones, load_zone_set

WINDOW_NAME = "ShopSight AI - demo live (non evaluee)"
WATERMARK = "DEMO LIVE - NON EVALUEE"
DEFAULT_ZONES = Path("config") / "zones.json"
DEFAULT_MODEL = "models/best.pt"
HUD_SCALE = 0.55
HUD_LINE_HEIGHT = 22
HUD_ORIGIN = (12, 12)


class Tracker(Protocol):
    """Contrat minimal partage par ``PersonDetector`` et les doublures de test."""

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        """Retourne les personnes suivies dans une frame BGR."""


@dataclass
class LiveStats:
    """Compteurs observes localement, sans interpolation ni valeur inventee."""

    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=120))
    frame_times_ns: deque[int] = field(default_factory=lambda: deque(maxlen=120))
    frames: int = 0
    started_ns: int | None = None
    finished_ns: int | None = None

    def record(self, latency_ms: float, finished_ns: int) -> None:
        """Enregistre une frame traitee et la latence d'inference associee."""
        if latency_ms < 0.0:
            raise ValueError(f"latence negative : {latency_ms}")
        if finished_ns < 0:
            raise ValueError(f"horodatage negatif : {finished_ns}")
        if self.started_ns is None:
            self.started_ns = finished_ns - int(latency_ms * 1_000_000)
        self.finished_ns = finished_ns
        self.frames += 1
        self.latencies_ms.append(latency_ms)
        self.frame_times_ns.append(finished_ns)

    @property
    def elapsed_s(self) -> float:
        if self.started_ns is None or self.finished_ns is None:
            return 0.0
        return max((self.finished_ns - self.started_ns) / 1_000_000_000, 0.0)

    @property
    def average_fps(self) -> float:
        elapsed = self.elapsed_s
        return self.frames / elapsed if elapsed > 0.0 else 0.0

    @property
    def recent_fps(self) -> float:
        if len(self.frame_times_ns) < 2:
            return 0.0
        elapsed = (self.frame_times_ns[-1] - self.frame_times_ns[0]) / 1_000_000_000
        return (len(self.frame_times_ns) - 1) / elapsed if elapsed > 0.0 else 0.0

    @property
    def latency_last_ms(self) -> float:
        return self.latencies_ms[-1] if self.latencies_ms else 0.0

    @property
    def latency_mean_ms(self) -> float:
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def latency_p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        return ordered[index]


def parse_source(value: str) -> int | str:
    """Convertit ``0``, ``1``... en index de webcam ; garde le reste en texte."""
    source = value.strip()
    if not source:
        raise ValueError("source vide : fournir un index de webcam, un fichier ou une URL RTSP")
    return int(source) if source.isdecimal() else source


def source_label(source: int | str) -> str:
    """Libelle affichable, sans identifiants dans une URL RTSP."""
    if isinstance(source, int):
        return f"webcam {source}"
    text = str(source)
    if "://" not in text:
        return Path(text).name or text
    parsed = urlsplit(text)
    if not parsed.hostname:
        return text.split("@")[-1]
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}{parsed.path}"


def validate_frame_size(zone_set: ZoneSet, width: int, height: int) -> None:
    """Refuse une geometrie de zones qui ne correspond pas a la source."""
    expected = (zone_set.video_width, zone_set.video_height)
    if expected != (width, height):
        raise ValueError(
            f"resolution source {width}x{height} != zones {expected[0]}x{expected[1]} ; "
            "fournir un zones.json adapte ou relancer avec --no-zones"
        )


def hud_lines(
    stats: LiveStats,
    *,
    source: int | str,
    model_path: str,
    device: str,
    source_fps: float,
    zones_enabled: bool,
    layer: Layer,
) -> list[str]:
    """Lignes du bandeau, volontairement explicites sur le statut de demo."""
    source_fps_label = f"{source_fps:.1f}" if source_fps > 0.0 else "n/d"
    fps_label = f"{stats.recent_fps:.1f}" if stats.recent_fps > 0.0 else "n/d"
    zone_label = f"{layer} (instantanee)" if zones_enabled else "desactivees"
    return [
        WATERMARK,
        f"source: {source_label(source)}",
        f"modele: {Path(model_path).name} | device: {device}",
        f"debit: {fps_label} fps | source: {source_fps_label} fps",
        f"latence inference: {stats.latency_last_ms:.1f} ms "
        f"(moy {stats.latency_mean_ms:.1f})",
        f"frames: {stats.frames} | zones: {zone_label}",
        "Q / ECHAP : quitter",
    ]


def draw_hud(frame: np.ndarray, lines: list[str]) -> None:
    """Dessine un panneau semi-transparent ; la frame est modifiee sur place."""
    if not lines:
        return
    x0, y0 = HUD_ORIGIN
    widths = [
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, HUD_SCALE, 1)[0][0]
        for line in lines
    ]
    width = max(widths) + 16
    height = len(lines) * HUD_LINE_HEIGHT + 12
    panel = frame.copy()
    cv2.rectangle(panel, (x0 - 8, y0 - 8), (x0 + width, y0 + height), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.72, frame, 0.28, 0.0, dst=frame)
    for index, line in enumerate(lines):
        color = (0, 0, 255) if line == WATERMARK else (255, 255, 255)
        cv2.putText(
            frame,
            line,
            (x0, y0 + index * HUD_LINE_HEIGHT + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            HUD_SCALE,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    zone_set: ZoneSet | None = None,
    layer: Layer = "functional",
) -> None:
    """Dessine les boites et le numero de track ; la zone affichee est instantanee."""
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox)
        color = (255, 255, 255)
        zone_name = None
        if zone_set is not None:
            foot_x, foot_y = detection.foot
            zone_id = zone_set.resolve(foot_x, foot_y, layer)
            if zone_id is not None:
                zone = zone_set.get(layer, zone_id)
                color = zone.color_bgr
                zone_name = zone.name
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{detection.track_id} {detection.conf:.2f}"
        if zone_name:
            label = f"{label} | {zone_name}"
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def run_preview(
    source: int | str,
    tracker: Tracker,
    *,
    zone_set: ZoneSet | None = None,
    display: bool = True,
    max_frames: int | None = None,
    layer: Layer = "functional",
    window_name: str = WINDOW_NAME,
    stats: LiveStats | None = None,
    model_path: str = "n/d",
    device: str = "n/d",
) -> LiveStats:
    """Boucle de demonstration ; ne produit aucun artefact ni metrique produit."""
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames invalide : {max_frames}")

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"impossible d'ouvrir la source : {source}")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    live_stats = stats if stats is not None else LiveStats()
    frame_idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if zone_set is not None:
                validate_frame_size(zone_set, frame.shape[1], frame.shape[0])

            started_ns = time.perf_counter_ns()
            ts = frame_idx / source_fps if source_fps > 0.0 else time.monotonic()
            detections = tracker.track(frame, frame_idx, ts)
            latency_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
            live_stats.record(latency_ms, time.perf_counter_ns())

            canvas = (
                draw_zones(frame, zone_set, layer, alpha=0.18)
                if zone_set is not None
                else frame.copy()
            )
            draw_detections(canvas, detections, zone_set=zone_set, layer=layer)
            draw_hud(
                canvas,
                hud_lines(
                    live_stats,
                    source=source,
                    model_path=model_path,
                    device=device,
                    source_fps=source_fps,
                    zones_enabled=zone_set is not None,
                    layer=layer,
                ),
            )

            if display:
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break

            frame_idx += 1
            if max_frames is not None and live_stats.frames >= max_frames:
                break
    finally:
        capture.release()
        if display:
            cv2.destroyAllWindows()
    return live_stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_preview",
        description="Demonstration live hors produit : tracking + overlay, sans artefacts.",
    )
    parser.add_argument("--source", required=True, help="0/1 pour webcam, fichier ou URL RTSP")
    parser.add_argument(
        "--zones",
        default=str(DEFAULT_ZONES),
        help=f"zones.json (defaut : {DEFAULT_ZONES})",
    )
    parser.add_argument("--no-zones", action="store_true", help="desactiver l'overlay des zones")
    parser.add_argument("--model", default=None, help=f"poids YOLO (defaut : {DEFAULT_MODEL})")
    parser.add_argument("--device", default="cpu", help="cpu ou cuda")
    parser.add_argument("--conf", type=float, default=0.35, help="seuil de confiance")
    parser.add_argument("--iou", type=float, default=0.45, help="seuil NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="taille d'inference")
    parser.add_argument("--max-frames", type=int, default=None, help="arreter apres N frames")
    parser.add_argument("--no-display", action="store_true", help="executer sans fenetre OpenCV")
    parser.add_argument(
        "--layer",
        default="functional",
        choices=("functional", "commercial"),
        help="couche affichee et utilisee pour la zone instantanee",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        source = parse_source(args.source)
        zone_set = None if args.no_zones else load_zone_set(args.zones)
        config = DetectorConfig(
            model_path=args.model or resolve_model_path(DEFAULT_MODEL),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
        )
        detector = PersonDetector(config)
        detector.load()
        stats = run_preview(
            source,
            detector,
            zone_set=zone_set,
            display=not args.no_display,
            max_frames=args.max_frames,
            layer=args.layer,
            model_path=detector.model_path,
            device=config.device,
        )
        print(WATERMARK)
        print(
            f"frames={stats.frames} duree={stats.elapsed_s:.2f}s "
            f"debit={stats.average_fps:.2f}fps "
            f"latence_moy={stats.latency_mean_ms:.1f}ms "
            f"latence_p95={stats.latency_p95_ms:.1f}ms"
        )
        return 0
    except Exception as error:  # frontiere CLI : message clair, code non nul
        print(f"ERREUR : {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
