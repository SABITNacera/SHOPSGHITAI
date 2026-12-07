"""Tests du socle du moteur de streaming (B1).

Doublures de detecteur uniquement : aucune dependance torch ici. Le mode
batch reste inchange ; son isolation est verifiee par la suite de
regression complete executee a part.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from shopsight.perception import Detection
from shopsight.streaming import (
    BufferFullError,
    FrameBuffer,
    FramePacket,
    LiveState,
    iter_packets,
    run_file_session,
)
from shopsight.streaming.buffer import STOP


def _write_video(path: Path, frames: int = 6, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 36)
    )
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible sur cette machine")
    try:
        for index in range(frames):
            frame = np.full((36, 64, 3), index * 30 % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


class FakeDetector:
    """Doublure du contrat ``track(frame, frame_idx, ts)``."""

    def __init__(self, fail_on: set[int] | None = None) -> None:
        self.calls: list[tuple[int, float]] = []
        self.fail_on = fail_on or set()

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        self.calls.append((frame_idx, ts))
        if frame_idx in self.fail_on:
            raise RuntimeError(f"inference indisponible (frame {frame_idx})")
        return [
            Detection(
                frame_idx=frame_idx,
                ts=ts,
                track_id=1,
                bbox=(8.0, 8.0, 32.0, 28.0),
                conf=0.9,
            )
        ]


class SlowDetector(FakeDetector):
    """Detecteur lent : force le buffer borne a supprimer des frames."""

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        threading.Event().wait(0.05)
        return super().track(frame, frame_idx, ts)


def _packet(cap_seq: int, frame_idx: int) -> FramePacket:
    return FramePacket(
        cap_seq=cap_seq,
        frame_idx=frame_idx,
        ts_video=frame_idx / 10.0,
        ts_wall=float(cap_seq),
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
    )


def test_iter_packets_timestamps_and_indices_are_coherent(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=6, fps=10.0)
    packets = list(iter_packets(video))
    assert [p.cap_seq for p in packets] == list(range(6))
    assert [p.frame_idx for p in packets] == list(range(6))
    assert [p.ts_video for p in packets] == pytest.approx([i / 10.0 for i in range(6)])
    walls = [p.ts_wall for p in packets]
    assert walls == sorted(walls)
    assert all(p.frame.shape == (36, 64, 3) for p in packets)


def test_invalid_video_fails_the_session_not_the_caller(tmp_path: Path) -> None:
    snapshot = run_file_session(
        str(tmp_path / "absent.mp4"), FakeDetector()
    )
    assert snapshot["status"] == "failed"
    assert snapshot["capture_end_reason"] == "error"
    assert "absent.mp4" in str(snapshot["error"])
    assert snapshot["frames_received"] == 0


def test_get_on_empty_buffer_times_out() -> None:
    buffer = FrameBuffer(2)
    assert buffer.get(timeout=0.05) is None


def test_drop_oldest_policy_counts_and_keeps_order() -> None:
    state = LiveState()
    buffer = FrameBuffer(2, policy="drop_oldest", state=state)
    for index in range(4):
        assert buffer.put(_packet(index, index)) is True
    assert buffer.n_dropped == 2
    assert state.frames_dropped == 2
    kept = [buffer.get(timeout=0.1), buffer.get(timeout=0.1)]
    assert [p.frame_idx for p in kept if p is not STOP] == [2, 3]
    assert buffer.get(timeout=0.05) is None


def test_block_policy_waits_then_accepts() -> None:
    buffer = FrameBuffer(1, policy="block")
    assert buffer.put(_packet(0, 0)) is True
    assert buffer.put(_packet(1, 1), timeout=0.05) is False
    first = buffer.get(timeout=0.1)
    assert isinstance(first, FramePacket) and first.frame_idx == 0
    assert buffer.put(_packet(1, 1), timeout=0.1) is True


def test_close_pushes_stop_even_when_full() -> None:
    buffer = FrameBuffer(1, policy="block")
    buffer.put(_packet(0, 0))
    buffer.close()
    assert buffer.closed is True
    first = buffer.get(timeout=0.1)
    assert isinstance(first, FramePacket)
    assert buffer.get(timeout=0.1) is STOP


def test_put_after_close_is_refused() -> None:
    buffer = FrameBuffer(1)
    buffer.close()
    with pytest.raises(BufferFullError):
        buffer.put(_packet(0, 0))


def test_session_processes_every_frame(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=6, fps=10.0)
    detector = FakeDetector()
    results: list[tuple[int, float, int]] = []

    def sink(packet: FramePacket, detections: list[Detection]) -> None:
        results.append((packet.frame_idx, packet.ts_video, len(detections)))

    snapshot = run_file_session(str(video), detector, sink=sink)
    assert snapshot["status"] == "done"
    assert snapshot["capture_end_reason"] == "eof"
    assert snapshot["frames_received"] == 6
    assert snapshot["frames_processed"] == 6
    assert snapshot["frames_dropped"] == 0
    assert snapshot["inference_errors"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["last_frame_idx"] == 5
    assert snapshot["last_ts_video"] == pytest.approx(0.5)
    assert [r[0] for r in results] == list(range(6))
    assert [r[1] for r in results] == pytest.approx([i / 10.0 for i in range(6)])
    assert all(r[2] == 1 for r in results)
    assert [c[0] for c in detector.calls] == list(range(6))


def test_session_counts_isolated_inference_errors(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=6, fps=10.0)
    detector = FakeDetector(fail_on={2})
    snapshot = run_file_session(str(video), detector)
    assert snapshot["status"] == "done"
    assert snapshot["frames_processed"] == 5
    assert snapshot["inference_errors"] == 1
    assert snapshot["frames_received"] == 6
    assert snapshot["pending"] == 0
    assert "frame 2" in str(snapshot["error"])
    assert len(detector.calls) == 6


def test_stop_event_ends_session_cleanly(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=6, fps=10.0)
    stop_event = threading.Event()
    detector = FakeDetector()

    def sink(packet: FramePacket, detections: list[Detection]) -> None:
        if packet.frame_idx >= 1:
            stop_event.set()

    snapshot = run_file_session(
        str(video), detector, stop_event=stop_event, sink=sink
    )
    assert snapshot["status"] == "stopped"
    assert snapshot["capture_end_reason"] == "stopped"
    assert 1 <= snapshot["frames_processed"] <= 6
    assert snapshot["pending"] == 0


def test_small_buffer_drops_frames_and_keeps_invariant(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=12, fps=10.0)
    detector = SlowDetector()
    snapshot = run_file_session(str(video), detector, maxsize=2)
    assert snapshot["status"] == "done"
    assert snapshot["frames_received"] == 12
    assert snapshot["frames_dropped"] > 0
    assert snapshot["pending"] == 0
    assert (
        snapshot["frames_received"]
        == snapshot["frames_processed"]
        + snapshot["inference_errors"]
        + snapshot["frames_dropped"]
    )


def test_paced_replay_follows_video_time_without_drops(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "paced.mp4", frames=6, fps=10.0)
    started = time.monotonic()
    snapshot = run_file_session(str(video), FakeDetector(), pace=True)
    wall = time.monotonic() - started
    assert snapshot["status"] == "done"
    assert snapshot["frames_received"] == 6
    assert snapshot["frames_processed"] == 6
    assert snapshot["frames_dropped"] == 0
    assert snapshot["pending"] == 0
    # 6 frames a 10 fps : la premiere est immediate, la derniere arrive a ~0,5 s.
    assert wall >= 0.45
    assert wall < 3.0


def test_paced_replay_does_not_accumulate_delay_behind_a_slow_worker(
    tmp_path: Path,
) -> None:
    video = _write_video(tmp_path / "paced.mp4", frames=10, fps=10.0)
    started = time.monotonic()
    snapshot = run_file_session(
        str(video), SlowDetector(), maxsize=10, pace=True
    )
    wall = time.monotonic() - started
    assert snapshot["status"] == "done"
    assert snapshot["frames_dropped"] == 0
    # Deadline absolue : le retard du worker (0,5 s au total) ne s'ajoute
    # pas frame par frame au temps de replay (1,0 s de video).
    assert 0.95 <= wall < 2.0


def test_unpaced_replay_is_the_default(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "fast.mp4", frames=6, fps=10.0)
    started = time.monotonic()
    snapshot = run_file_session(str(video), FakeDetector())
    wall = time.monotonic() - started
    assert snapshot["status"] == "done"
    assert snapshot["frames_processed"] == 6
    # Defaut conserve : lecture non throttlée, la duree video (0,6 s)
    # n'est pas attendue.
    assert wall < 0.5


def test_sessions_are_isolated_from_each_other_and_from_batch(
    tmp_path: Path,
) -> None:
    video = _write_video(tmp_path / "short.mp4", frames=4, fps=10.0)
    first: list[tuple[int, float]] = []
    second: list[tuple[int, float]] = []
    run_file_session(
        str(video), FakeDetector(), sink=lambda p, d: first.append((p.frame_idx, p.ts_video))
    )
    run_file_session(
        str(video), FakeDetector(), sink=lambda p, d: second.append((p.frame_idx, p.ts_video))
    )
    assert first == second
    assert first == [(i, i / 10.0) for i in range(4)]

    # Le module batch reste importable et intact (aucune mutation croisee).
    from shopsight import pipeline

    assert callable(pipeline.run)
    assert callable(iter_packets)
