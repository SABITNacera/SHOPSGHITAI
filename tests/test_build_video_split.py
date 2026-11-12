"""Tests du split YOLO par video."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.build_video_split import build_video_split


def _write_case(
    source: Path,
    split: str,
    key: str,
    origin: str,
    label: str | None,
) -> None:
    image_dir = source / "images" / split
    label_dir = source / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(image_dir / f"{key}.jpg"), np.zeros((360, 640, 3), dtype=np.uint8)
    )
    if label is not None:
        (label_dir / f"{key}.txt").write_text(label, encoding="utf-8")


def _metadata(source: Path, rows: list[tuple[str, str, str]]) -> None:
    payload = {
        "images": {
            key: {"split": split, "origine": origin} for key, split, origin in rows
        }
    }
    (source / "resplit.json").write_text(json.dumps(payload), encoding="utf-8")


def test_split_par_video_et_negatifs(tmp_path: Path) -> None:
    source, out = tmp_path / "source", tmp_path / "out"
    rows = [
        ("V01-b00_000000", "train", "V01_000000.jpg"),
        ("V01-b00_000010", "train", "V01_000010.jpg"),
        ("V01-b00_000020", "train", "V01_000020.jpg"),
        ("V01-b00_000030", "train", "V01_000030.jpg"),
        ("V01-b00_000040", "train", "V01_000040.jpg"),
        ("V02-b00_000000", "train", "V02_000000.jpg"),
        ("V02-b00_000030", "train", "V02_000030.jpg"),
        ("V03-b00_000000", "test", "V03_000000.jpg"),
        ("V03-b00_000030", "test", "V03_000030.jpg"),
        ("V03-b00_000060", "test", "V03_000060.jpg"),
    ]
    for key, split, origin in rows:
        label = None if origin == "V03_000060.jpg" else "0 0.5 0.5 0.2 0.2\n"
        _write_case(source, split, key, origin, label)
    _metadata(source, rows)

    audit = build_video_split(source, out)

    assert audit["regle"]["val_cut_index"] == 40
    assert audit["videos"]["V01"] == {
        "images": 5,
        "train": 4,
        "val": 1,
        "test": 0,
        "boites": 5,
    }
    assert audit["videos"]["V02"]["train"] == 2
    assert audit["videos"]["V03"]["test"] == 3
    assert audit["splits"]["train"] == {
        "images": 6,
        "labels": 6,
        "negatifs": 0,
        "boites": 6,
    }
    assert audit["splits"]["val"]["images"] == 1
    assert audit["splits"]["test"] == {
        "images": 3,
        "labels": 2,
        "negatifs": 1,
        "boites": 2,
    }
    assert audit["total_images"] == 10
    assert audit["total_boites"] == 9

    assert (out / "images/val/V01_000040.jpg").is_file()
    assert (out / "labels/val/V01_000040.txt").is_file()
    assert (out / "labels/test/V03_000060.txt").read_text(encoding="utf-8") == ""
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml
    assert "test: images/test" in yaml
    assert "names: ['Person']" in yaml


def test_refuse_video_manquante_ou_val_egale_au_test(tmp_path: Path) -> None:
    source, out = tmp_path / "source", tmp_path / "out"
    rows = [("V01-b00_000000", "train", "V01_000000.jpg")]
    _write_case(source, "train", rows[0][0], rows[0][2], "0 0.5 0.5 0.2 0.2\n")
    _metadata(source, rows)

    with pytest.raises(ValueError, match="video absente"):
        build_video_split(source, out, test_video="V03")
    with pytest.raises(ValueError, match="differents"):
        build_video_split(source, out, val_video="V01", test_video="V01")
