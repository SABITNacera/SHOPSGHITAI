"""Tests d'integration du vrai modele ``best.pt`` dans le streaming (B2).

Separes des tests unitaires ordinaires : ces tests chargent torch et
ultralytics et exigent ``models/best.pt`` plus un court extrait de
``videos/V01.mp4`` (reproductible : N premieres frames). Ils sont sautes
si une ressource manque.

Aucun seuil de performance n'est asserte : les latences relevees sont
consignees dans le rapport de mission, pas dans des seuils de test.
FP16 reste absent de la configuration (DEC-07 : desactive par defaut).
"""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from shopsight.config import DetectorConfig
from shopsight.perception import PersonDetector
from shopsight.streaming import run_file_session
from shopsight.video import iter_frames, probe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEST_PT = PROJECT_ROOT / "models" / "best.pt"
V01 = PROJECT_ROOT / "videos" / "V01.mp4"

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.skipif(
    not BEST_PT.is_file() or not V01.is_file(),
    reason="best.pt ou V01.mp4 absent : tests reel-modele sautes",
)


def _write_video(path: Path, frames: int = 3) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 36)
    )
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible sur cette machine")
    try:
        for index in range(frames):
            writer.write(np.full((36, 64, 3), index * 30, dtype=np.uint8))
    finally:
        writer.release()
    return path


def _loaded_detector(device: str = "cpu") -> PersonDetector:
    detector = PersonDetector(DetectorConfig(device=device))
    detector.load()
    return detector


def _v01_excerpt(n_frames: int) -> list[tuple[int, float, np.ndarray]]:
    info = probe(V01)
    return list(iter_frames(V01, info.fps, max_frames=n_frames))


def test_best_pt_loads_with_pinned_bytetrack() -> None:
    detector = _loaded_detector()
    assert detector.model_path.endswith("best.pt")
    assert detector.tracker_path.endswith("bytetrack.yaml")


def test_fp16_is_absent_from_configuration_by_default() -> None:
    assert "half" not in DetectorConfig.model_fields
    assert DetectorConfig().device == "cpu"


def test_detection_and_stable_ids_on_v01_excerpt() -> None:
    detector = _loaded_detector()
    counts: Counter[int] = Counter()
    frames_with_detections = 0
    frames = _v01_excerpt(30)
    for frame_idx, ts, frame in frames:
        detections = detector.track(frame, frame_idx, ts)
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            assert x2 > x1 and y2 > y1
            assert 0.0 <= detection.conf <= 1.0
        if detections:
            frames_with_detections += 1
        counts.update(detection.track_id for detection in detections)
    assert frames, "extrait vide : video source inattendue"
    assert frames_with_detections >= 20
    assert counts, "ByteTrack doit attribuer des identifiants"
    assert max(counts.values()) >= 5, "identifiants instables sur l'extrait"


def test_bytetrack_is_active_inside_the_streaming_worker() -> None:
    detector = _loaded_detector()
    stop_event = threading.Event()
    id_frames: list[list[int]] = []

    def sink(packet, detections) -> None:
        id_frames.append([detection.track_id for detection in detections])
        if len(id_frames) >= 20:
            stop_event.set()

    snapshot = run_file_session(
        str(V01), detector, stop_event=stop_event, sink=sink, pace=True
    )
    assert snapshot["status"] in ("done", "stopped")
    assert snapshot["inference_errors"] == 0
    assert snapshot["frames_processed"] >= 20
    assert snapshot["pending"] == 0
    assert (
        snapshot["frames_received"]
        == snapshot["frames_processed"]
        + snapshot["inference_errors"]
        + snapshot["frames_dropped"]
    )
    counts = Counter(track_id for ids in id_frames for track_id in ids)
    assert counts, "aucune detection via le worker"
    assert max(counts.values()) >= 5, "identifiants instables via le worker"


def test_unloaded_detector_counts_inference_errors(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "tiny.mp4")
    snapshot = run_file_session(
        str(video), PersonDetector(DetectorConfig())
    )
    assert snapshot["status"] == "done"
    assert snapshot["frames_processed"] == 0
    assert snapshot["inference_errors"] == snapshot["frames_received"]
    assert "load()" in str(snapshot["error"])


def test_gpu_session_runs_only_when_cuda_is_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA indisponible : aucun resultat GPU invente")
    detector = _loaded_detector(device="cuda")
    frames = _v01_excerpt(10)
    detections_total = 0
    for frame_idx, ts, frame in frames:
        detections = detector.track(frame, frame_idx, ts)
        detections_total += len(detections)
    assert detections_total > 0
