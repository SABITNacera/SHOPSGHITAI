"""Tests de conversion LabelMe -> YOLO (dataset d'entrainement)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scripts.prepare_dataset import convert_dataset


def _write_case(
    source: Path,
    split: str,
    stem: str,
    boxes: list[list[list[float]]],
    with_json: bool = True,
) -> None:
    images = source / "images" / split
    images.mkdir(parents=True, exist_ok=True)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(images / f"{stem}.jpg"), image)
    if not with_json:
        return
    payload = {
        "imagePath": f"{stem}.jpg",
        "imageWidth": 640,
        "imageHeight": 360,
        "shapes": [
            {"label": "Person", "shape_type": "rectangle", "points": points}
            for points in boxes
        ],
    }
    (images / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_conversion_normalise_et_borne_les_boites(tmp_path: Path) -> None:
    source, out = tmp_path / "raw", tmp_path / "yolo"
    _write_case(source, "train", "V02_000000", [[[100, 50], [300, 250]]])
    _write_case(source, "train", "V02_000030", [[[-20, -10], [700, 400]]])

    audit = convert_dataset(source, out)

    assert audit["total_images_ecrites"] == 2
    assert audit["total_boites"] == 2
    line = (out / "labels/train/V02_000000.txt").read_text(encoding="utf-8").strip()
    assert line == "0 0.312500 0.416667 0.312500 0.555556"
    clamped = (out / "labels/train/V02_000030.txt").read_text(encoding="utf-8").strip()
    assert clamped == "0 0.500000 0.500000 1.000000 1.000000"
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml
    assert "names: ['Person']" in yaml


def test_images_sans_json_skip_ou_negative(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    _write_case(source, "test", "V03_000000", [])
    _write_case(source, "test", "V03_000030", [[[10, 10], [50, 50]]], with_json=False)

    skipped = convert_dataset(source, tmp_path / "skip")
    assert skipped["splits"][2]["images_sans_json"] == 1
    assert skipped["total_images_ecrites"] == 1
    assert not (tmp_path / "skip/labels/test/V03_000030.txt").exists()

    negatives = convert_dataset(source, tmp_path / "neg", missing="negative")
    assert negatives["splits"][2]["images_negatives"] == 1
    label = (tmp_path / "neg/labels/test/V03_000030.txt").read_text(encoding="utf-8")
    assert label == ""
