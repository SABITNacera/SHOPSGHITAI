"""Tests de la lecture video (metadonnees, erreurs, echantiollonnage)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from shopsight.video import iter_frames, probe, sha256_file


def _write_video(path: Path, width: int = 64, height: int = 36, frames: int = 12, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible sur cette machine")
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), index * 10 % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_probe_reports_metadata(tmp_path) -> None:
    path = _write_video(tmp_path / "clip.mp4", frames=12, fps=10.0)
    info = probe(path)
    assert (info.width, info.height) == (64, 36)
    assert info.fps == pytest.approx(10.0, rel=0.05)
    assert info.frame_count == 12
    assert info.duration_s == pytest.approx(1.2, rel=0.05)
    assert info.size_bytes == path.stat().st_size
    assert len(info.sha256) == 64


def test_probe_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "absent.mp4")


def test_probe_invalid_file_raises(tmp_path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        probe(broken)


def test_iter_frames_respects_stride_and_max_frames(tmp_path) -> None:
    path = _write_video(tmp_path / "clip.mp4", frames=12, fps=10.0)
    info = probe(path)

    everything = list(iter_frames(path, info.fps))
    assert [index for index, _, _ in everything] == list(range(12))

    strided = list(iter_frames(path, info.fps, stride=3))
    assert [index for index, _, _ in strided] == [0, 3, 6, 9]

    limited = list(iter_frames(path, info.fps, stride=1, max_frames=4))
    assert len(limited) == 4
    assert limited[3][1] == pytest.approx(0.3, rel=0.05)


def test_iter_frames_invalid_stride(tmp_path) -> None:
    path = _write_video(tmp_path / "clip.mp4", frames=3)
    with pytest.raises(ValueError):
        list(iter_frames(path, 10.0, stride=0))


def test_sha256_file_matches_bytes(tmp_path) -> None:
    target = tmp_path / "payload.bin"
    target.write_bytes(b"shopsight")
    other = tmp_path / "other.bin"
    other.write_bytes(b"shopsight!")
    assert sha256_file(target) == sha256_file(target)
    assert sha256_file(target) != sha256_file(other)
