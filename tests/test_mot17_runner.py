"""Tests du runner MOT17 : split verrouille, sequence img1, tracks et manifeste."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from shopsight.config import DetectorConfig
from shopsight.mot17_runner import (
    TRACK_COLUMNS,
    Mot17Split,
    build_detector_config,
    ensure_test_allowed,
    hash_frames,
    list_sequence_frames,
    load_split_config,
    read_sequence_info,
    resolve_sequence,
    run_sequence,
)
from shopsight.perception.detector import Detection
from shopsight.video import sha256_file

TRACKER_YAML = """\
tracker_type: bytetrack
track_high_thresh: 0.35
track_low_thresh: 0.10
new_track_thresh: 0.45
track_buffer: 26
match_thresh: 0.80
fuse_score: true
"""


def _write_sequence(
    root: Path,
    name: str = "MOT17-04-FRCNN",
    n_frames: int = 3,
    *,
    seq_length: int | None = None,
    image_dir: str = "img1",
) -> Path:
    sequence = root / "train" / name
    sequence.mkdir(parents=True, exist_ok=True)
    images = sequence / image_dir
    images.mkdir(parents=True, exist_ok=True)
    for index in range(1, n_frames + 1):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        assert cv2.imwrite(str(images / f"{index:06d}.jpg"), image)
    (sequence / "seqinfo.ini").write_text(
        f"""\
[Sequence]
name={name}
imDir={image_dir}
frameRate=30
seqLength={seq_length if seq_length is not None else n_frames}
imWidth=8
imHeight=8
imExt=.jpg
""",
        encoding="utf-8",
    )
    return sequence


def _split_payload(
    *,
    dev: list[str] | None = None,
    test: list[str] | None = None,
    **overrides: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset": "MOT17",
        "source_split": "train",
        "variant": "FRCNN",
        "dev": dev if dev is not None else ["MOT17-02-FRCNN"],
        "test": test if test is not None else ["MOT17-04-FRCNN"],
        "test_locked": True,
        "protocol": "Tuner sur dev uniquement ; test reste verrouille.",
    }
    payload.update(overrides)
    return payload


def _write_split(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_model_and_tracker(root: Path) -> tuple[Path, Path]:
    model = root / "model.pt"
    model.write_bytes(b"fake-model")
    tracker = root / "bytetrack.yaml"
    tracker.write_text(TRACKER_YAML, encoding="utf-8")
    return model, tracker


def _detector_config(model: Path, tracker: Path) -> DetectorConfig:
    return DetectorConfig(
        model_path=str(model),
        tracker=str(tracker),
        conf=0.25,
        iou=0.45,
        imgsz=1280,
        device="cpu",
        classes=[0],
        max_det=300,
    )


class _FakeDetector:
    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.model_path = config.model_path
        self.tracker_path = config.tracker
        self.calls: list[tuple[int, float, tuple[int, ...]]] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        self.calls.append((frame_idx, ts, frame.shape))
        return [
            Detection(
                frame_idx=frame_idx,
                ts=ts,
                track_id=1,
                bbox=(1.0, 1.0, 5.0, 7.0),
                conf=0.9,
            )
        ]


def _fake_detector_factory(model: Path, tracker: Path):
    def factory(config: DetectorConfig) -> _FakeDetector:
        assert config.model_path == str(model)
        assert config.tracker == str(tracker)
        return _FakeDetector(config)

    return factory


def _run(
    sequence: Path,
    out: Path,
    split: Mot17Split,
    split_path: Path,
    model: Path,
    tracker: Path,
    *,
    overwrite: bool = False,
    max_frames: int | None = None,
):
    info = read_sequence_info(sequence)
    detector = _FakeDetector(_detector_config(model, tracker))
    return run_sequence(
        info,
        detector,
        out,
        split="test" if info.name in split.test else "dev",
        split_config=split,
        split_config_path=split_path,
        overwrite=overwrite,
        max_frames=max_frames,
    )


def test_load_split_config_reads_dev_and_locked_test(tmp_path: Path) -> None:
    path = _write_split(tmp_path / "split.json", _split_payload())
    split = load_split_config(path)

    assert split.dev == ("MOT17-02-FRCNN",)
    assert split.test == ("MOT17-04-FRCNN",)
    assert split.test_locked is True
    assert split.sequences("all") == ("MOT17-02-FRCNN", "MOT17-04-FRCNN")
    assert split.split_of("MOT17-04-FRCNN") == "test"
    assert split.split_of("MOT17-02-FRCNN") == "dev"
    assert split.split_of("MOT17-99-FRCNN") is None


def test_load_split_config_rejects_overlap(tmp_path: Path) -> None:
    path = _write_split(
        tmp_path / "split.json",
        _split_payload(dev=["MOT17-04-FRCNN"], test=["MOT17-04-FRCNN"]),
    )
    with pytest.raises(ValueError, match="disjoint"):
        load_split_config(path)


def test_load_split_config_rejects_unknown_sequence(tmp_path: Path) -> None:
    path = _write_split(
        tmp_path / "split.json",
        _split_payload(dev=["MOT17-99-FRCNN"]),
    )
    with pytest.raises(ValueError, match="inconnue"):
        load_split_config(path)


def test_load_split_config_rejects_missing_key(tmp_path: Path) -> None:
    payload = _split_payload()
    del payload["protocol"]
    path = _write_split(tmp_path / "split.json", payload)
    with pytest.raises(ValueError, match="protocol"):
        load_split_config(path)


def test_load_split_config_rejects_invalid_locked_flag(tmp_path: Path) -> None:
    path = _write_split(tmp_path / "split.json", _split_payload(test_locked="oui"))
    with pytest.raises(ValueError, match="test_locked"):
        load_split_config(path)


def test_ensure_test_allowed_requires_confirmation_only_for_test() -> None:
    split = Mot17Split(
        dataset="MOT17",
        source_split="train",
        variant="FRCNN",
        dev=("MOT17-02-FRCNN",),
        test=("MOT17-04-FRCNN",),
        test_locked=True,
        protocol="dev only",
    )

    ensure_test_allowed(split, "dev", confirm_test=False)
    ensure_test_allowed(split, "test", confirm_test=True)
    ensure_test_allowed(split, "all", confirm_test=True)
    with pytest.raises(PermissionError, match="confirm-test"):
        ensure_test_allowed(split, "test", confirm_test=False)
    with pytest.raises(PermissionError, match="confirm-test"):
        ensure_test_allowed(split, "all", confirm_test=False)


def test_read_sequence_info_and_resolve_sequence(tmp_path: Path) -> None:
    sequence = _write_sequence(tmp_path, n_frames=3)
    info = read_sequence_info(sequence)

    assert info.name == "MOT17-04-FRCNN"
    assert info.fps == 30.0
    assert info.seq_length == 3
    assert info.width == 8
    assert info.height == 8
    assert info.image_dir == "img1"
    assert info.image_ext == ".jpg"
    assert resolve_sequence(tmp_path, "MOT17-04-FRCNN").name == info.name


def test_read_sequence_info_rejects_bad_image_directory(tmp_path: Path) -> None:
    sequence = _write_sequence(tmp_path, image_dir="..")
    with pytest.raises(ValueError, match="imDir"):
        read_sequence_info(sequence)


def test_list_sequence_frames_sorts_numerically(tmp_path: Path) -> None:
    sequence = _write_sequence(tmp_path, n_frames=3)
    info = read_sequence_info(sequence)
    frames = list_sequence_frames(info)

    assert [path.name for path in frames] == [
        "000001.jpg",
        "000002.jpg",
        "000003.jpg",
    ]


def test_list_sequence_frames_rejects_missing_frame(tmp_path: Path) -> None:
    sequence = _write_sequence(tmp_path, n_frames=3)
    (sequence / "img1" / "000002.jpg").unlink()
    info = read_sequence_info(sequence)
    with pytest.raises(ValueError, match="manquante"):
        list_sequence_frames(info)


def test_hash_frames_is_deterministic(tmp_path: Path) -> None:
    sequence = _write_sequence(tmp_path, n_frames=3)
    info = read_sequence_info(sequence)
    frames = list_sequence_frames(info)

    first = hash_frames(frames)
    second = hash_frames(frames)

    assert first == second
    assert len(first) == 64


def test_build_detector_config_sets_mot17_defaults() -> None:
    config = build_detector_config(
        model="models/yolo11n.pt",
        tracker="config/bytetrack.yaml",
        conf=0.25,
        iou=0.45,
        imgsz=1280,
        device="cpu",
        max_det=300,
    )

    assert config.classes == [0]
    assert config.max_det == 300
    assert config.imgsz == 1280


def test_run_sequence_writes_tracks_and_manifest(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    sequence = _write_sequence(dataset_root, n_frames=3)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    split = load_split_config(split_path)
    model, tracker = _write_model_and_tracker(tmp_path)
    out = tmp_path / "run"

    result = _run(sequence, out, split, split_path, model, tracker)

    tracks = pd.read_parquet(out / "tracks.parquet")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    assert list(tracks.columns) == list(TRACK_COLUMNS)
    assert tracks["frame_idx"].tolist() == [0, 1, 2]
    assert tracks["track_id"].tolist() == [1, 1, 1]
    assert result.n_frames == 3
    assert result.n_boxes == 3
    assert result.n_tracks == 1
    assert result.tracks_path == out / "tracks.parquet"
    assert result.manifest_path == out / "manifest.json"

    assert manifest["status"] == "TRACKS_WRITTEN"
    assert manifest["evaluation_scope"] == "mot17_public_benchmark"
    assert manifest["dataset"]["split"] == "test"
    assert manifest["dataset"]["test_locked"] is True
    assert manifest["sequence"]["name"] == "MOT17-04-FRCNN"
    assert manifest["sequence"]["n_frames"] == 3
    assert len(manifest["sequence"]["frames_sha256"]) == 64
    assert manifest["processing"]["n_frames_processed"] == 3
    assert manifest["processing"]["n_boxes"] == 3
    assert manifest["processing"]["n_tracks"] == 1
    assert manifest["predictions"]["sha256"] == sha256_file(out / "tracks.parquet")
    assert manifest["detector"]["model_sha256"] == sha256_file(model)
    assert manifest["tracker"]["sha256"] == sha256_file(tracker)


def test_run_sequence_refuses_existing_output_without_force(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    sequence = _write_sequence(dataset_root, n_frames=2)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    split = load_split_config(split_path)
    model, tracker = _write_model_and_tracker(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "ancien.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileExistsError, match="force"):
        _run(sequence, out, split, split_path, model, tracker)

    result = _run(sequence, out, split, split_path, model, tracker, overwrite=True)
    assert result.tracks_path.is_file()
    assert (out / "ancien.txt").is_file()


def test_run_sequence_honours_max_frames(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    sequence = _write_sequence(dataset_root, n_frames=3)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    split = load_split_config(split_path)
    model, tracker = _write_model_and_tracker(tmp_path)
    out = tmp_path / "run"

    result = _run(sequence, out, split, split_path, model, tracker, max_frames=2)
    tracks = pd.read_parquet(out / "tracks.parquet")

    assert result.n_frames == 2
    assert tracks["frame_idx"].tolist() == [0, 1]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sequence"]["n_frames"] == 3
    assert manifest["processing"]["n_frames_processed"] == 2


def test_run_sequence_rejects_invalid_detection(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    sequence = _write_sequence(dataset_root, n_frames=1)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    split = load_split_config(split_path)
    model, tracker = _write_model_and_tracker(tmp_path)
    info = read_sequence_info(sequence)
    detector = _FakeDetector(_detector_config(model, tracker))

    def invalid_track(frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        return [
            Detection(
                frame_idx=frame_idx,
                ts=ts,
                track_id=1,
                bbox=(5.0, 1.0, 5.0, 7.0),
                conf=0.9,
            )
        ]

    detector.track = invalid_track  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="boite"):
        run_sequence(
            info,
            detector,
            tmp_path / "run",
            split="test",
            split_config=split,
            split_config_path=split_path,
        )


def test_cli_dry_run_requires_test_confirmation(tmp_path: Path) -> None:
    from scripts.run_mot17 import main

    dataset_root = tmp_path / "datasets"
    _write_sequence(dataset_root, n_frames=2)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    out = tmp_path / "run"

    common = [
        "--dataset-root",
        str(dataset_root),
        "--split-config",
        str(split_path),
        "--sequence",
        "MOT17-04-FRCNN",
        "--out",
        str(out),
        "--dry-run",
    ]
    assert main(common) == 2
    assert not out.exists()

    assert main([*common, "--confirm-test"]) == 0
    assert not out.exists()


def test_cli_single_sequence_writes_run_with_detector_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_mot17

    dataset_root = tmp_path / "datasets"
    _write_sequence(dataset_root, n_frames=2)
    split_path = _write_split(tmp_path / "split.json", _split_payload())
    model, tracker = _write_model_and_tracker(tmp_path)
    out = tmp_path / "run"
    monkeypatch.setattr(
        run_mot17,
        "PersonDetector",
        _fake_detector_factory(model, tracker),
    )

    code = run_mot17.main(
        [
            "--dataset-root",
            str(dataset_root),
            "--split-config",
            str(split_path),
            "--sequence",
            "MOT17-04-FRCNN",
            "--out",
            str(out),
            "--model",
            str(model),
            "--tracker",
            str(tracker),
            "--confirm-test",
        ]
    )

    assert code == 0
    assert (out / "tracks.parquet").is_file()
    assert (out / "manifest.json").is_file()


def test_repository_split_config_keeps_measured_sequence_in_dev() -> None:
    path = Path(__file__).resolve().parents[1] / "config" / "mot17_split.json"
    split = load_split_config(path)

    assert split.dataset == "MOT17"
    assert split.source_split == "train"
    assert split.variant == "FRCNN"
    assert "MOT17-04-FRCNN" in split.dev
    assert "MOT17-04-FRCNN" not in split.test
    assert split.test_locked is True
