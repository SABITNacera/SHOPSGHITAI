"""Tests de la preparation d'un export Roboflow et du split par video."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.build_export_split import (
    build_export_split,
    label_to_boxes,
    main,
    parse_roboflow_stem,
    parse_size,
    prepare_export_dataset,
)

POLYGON = "0 0.10 0.10 0.30 0.10 0.30 0.40 0.10 0.40"
BOX = "0 0.5 0.5 0.2 0.2"


def _image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((16, 32, 3), value, dtype=np.uint8))


def _fixtures(tmp_path: Path) -> Path:
    export = tmp_path / "export"
    values = iter(range(1, 100))
    for video, indices, split in (
        ("V01", range(10), "train"),
        ("V02", range(2), "train"),
        ("V03", range(2), "val"),
    ):
        for index in indices:
            stem = f"{video}_frame_{index:06d}_jpg.rf.{next(values):032x}"
            _image(export / "images" / split / f"{stem}.jpg", next(values))
            label = export / "labels" / split / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(POLYGON if index % 2 else BOX, encoding="utf-8")
    return export


def test_parse_roboflow_stem() -> None:
    assert parse_roboflow_stem("V03_frame_000204_jpg.rf.abc123") == ("V03", 204)
    with pytest.raises(ValueError, match="non reconnu"):
        parse_roboflow_stem("V03_000204_jpg.rf.abc123")


def test_parse_size() -> None:
    assert parse_size("640x360") == (640, 360)
    with pytest.raises(ValueError, match="taille invalide"):
        parse_size("640")


def test_label_to_boxes_convertit_les_polygones() -> None:
    lines, stats = label_to_boxes(f"{BOX}\n{POLYGON}\n\n")

    assert lines == [BOX, "0 0.200000 0.250000 0.200000 0.300000"]
    assert stats == {
        "polygones_convertises": 1,
        "doublons_supprimes": 0,
        "classes_ignorees": {},
    }


def test_label_to_boxes_filtre_classes_et_doublons() -> None:
    text = f"{BOX}\n{BOX}\n1 0.1 0.1 0.1 0.2\n2 0.3 0.3 0.1 0.1\n"

    lines, stats = label_to_boxes(text)

    assert lines == [BOX]
    assert stats == {
        "polygones_convertises": 0,
        "doublons_supprimes": 1,
        "classes_ignorees": {"1": 1, "2": 1},
    }


def test_label_to_boxes_refuse_une_ligne_invalide() -> None:
    with pytest.raises(ValueError, match="ligne de label invalide"):
        label_to_boxes("0 0.1 0.2 0.3")


def test_preparation_renomme_normalise_et_redimensionne(tmp_path: Path) -> None:
    export = _fixtures(tmp_path)
    staging = tmp_path / "staging"

    report = prepare_export_dataset(export, staging, resize=(640, 360))

    assert report["images"] == 14
    assert report["par_video"] == {"V01": 10, "V02": 2, "V03": 2}
    assert report["boites"] == 14
    assert report["labels"] == 14
    assert report["negatifs"] == 0
    assert report["images_negatives"] == []
    assert report["polygones_convertises"] == 7
    assert report["doublons_supprimes"] == 0
    assert report["classes_ignorees"] == {}
    assert report["geometrie"] == [640, 360]

    resized = cv2.imread(str(staging / "images" / "train" / "V01_000001.jpg"))
    assert resized.shape[:2] == (360, 640)

    metadata = json.loads((staging / "resplit.json").read_text(encoding="utf-8"))
    assert metadata["images"]["V01_000003"] == {
        "split": "train",
        "origine": "V01_000003.jpg",
    }
    label = (staging / "labels" / "train" / "V01_000001.txt").read_text(encoding="utf-8")
    assert label.strip() == "0 0.200000 0.250000 0.200000 0.300000"


def test_preparation_garde_la_geometrie_par_defaut(tmp_path: Path) -> None:
    export = _fixtures(tmp_path)

    report = prepare_export_dataset(export, tmp_path / "staging")

    assert report["geometrie"] is None
    image = cv2.imread(str(tmp_path / "staging" / "images" / "train" / "V01_000001.jpg"))
    assert image.shape[:2] == (16, 32)


def test_preparation_refuse_un_doublon(tmp_path: Path) -> None:
    export = _fixtures(tmp_path)
    duplicate = export / "images" / "val" / "V01_frame_000000_jpg.rf.ffff.jpg"
    _image(duplicate, 200)

    with pytest.raises(ValueError, match="image en double"):
        prepare_export_dataset(export, tmp_path / "staging")


def test_split_par_video_regle_1_9(tmp_path: Path) -> None:
    export = _fixtures(tmp_path)

    report = build_export_split(export, tmp_path / "staging", tmp_path / "out")

    audit = report["split"]
    assert audit["regle"] == {
        "val_video": "V01",
        "test_video": "V03",
        "val_ratio": 0.2,
        "val_cut_index": 8,
        "autres_videos": "train",
    }
    assert audit["splits"]["train"]["images"] == 10
    assert audit["splits"]["val"]["images"] == 2
    assert audit["splits"]["test"]["images"] == 2
    assert audit["total_images"] == 14

    out = tmp_path / "out"
    assert sorted(p.name for p in (out / "images" / "test").glob("*.jpg")) == [
        "V03_000000.jpg",
        "V03_000001.jpg",
    ]
    assert sorted(p.name for p in (out / "images" / "val").glob("*.jpg")) == [
        "V01_000008.jpg",
        "V01_000009.jpg",
    ]
    assert (out / "data.yaml").read_text(encoding="utf-8").startswith(
        "train: images/train\n"
    )


def test_cli_ecrit_audit_et_refuse_source_vide(tmp_path: Path) -> None:
    export = _fixtures(tmp_path)
    out, staging = tmp_path / "out", tmp_path / "staging"

    assert (
        main(
            [
                "--source",
                str(export),
                "--staging",
                str(staging),
                "--out",
                str(out),
                "--resize",
                "640x360",
            ]
        )
        == 0
    )
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["total_images"] == 14
    assert audit["total_boites"] == 14

    empty = tmp_path / "empty"
    (empty / "images" / "train").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="aucune image"):
        prepare_export_dataset(empty, tmp_path / "staging2")
