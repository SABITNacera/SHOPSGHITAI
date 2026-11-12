"""Tests de l'audit d'un export d'entrainement externe."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.audit_training_export import audit_training_export, main

POOL = {
    "V01_frame_000000": 10,
    "V01_frame_000001": 20,
    "V01_frame_000002": 30,
    "V01_frame_000003": 40,
    "V02_frame_000000": 50,
    "V02_frame_000001": 60,
}
SPLIT = {
    "train": {"V01_frame_000000": "0 0.5 0.5 0.2 0.2\n", "V01_frame_000001": "", "V02_frame_000000": "0 0.4 0.4 0.2 0.2\n0 0.6 0.6 0.2 0.2\n"},
    "val": {"V01_frame_000002": "0 0.5 0.5 0.2 0.2\n"},
    "test": {"V01_frame_000003": "0 0.5 0.5 0.2 0.2\n", "V02_frame_000001": ""},
}
EXPORT = {
    "train": {
        "V01_frame_000000_jpg.rf.aaaa": 110,
        "V01_frame_000002_jpg.rf.bbbb": 120,
        "V02_frame_000000_jpg.rf.cccc": 130,
        "V09_frame_000000_jpg.rf.dddd": 140,
    },
    "val": {"V01_frame_000003_jpg.rf.eeee": 150},
}


def _image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def _fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    pool, split, export = tmp_path / "pool", tmp_path / "split", tmp_path / "export"
    for stem, value in POOL.items():
        video = stem.split("_frame")[0]
        _image(pool / "images" / ("train" if video == "V01" else "val") / f"{stem}.jpg", value)
    for name, items in SPLIT.items():
        for stem, label in items.items():
            _image(split / "images" / name / f"{stem}.jpg", POOL[stem])
            label_path = split / "labels" / name / f"{stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(label, encoding="utf-8")
    for name, items in EXPORT.items():
        for stem, value in items.items():
            _image(export / "images" / name / f"{stem}.jpg", value)
    return export, pool, split


def test_audit_recouvrement_et_negatifs(tmp_path: Path) -> None:
    export, pool, split = _fixtures(tmp_path)

    report = audit_training_export(export, pool, split)

    assert report["export"]["images"] == 5
    assert report["export"]["sans_radical_dans_pool"] == 1
    assert report["export"]["radicaux_dupliques"] == []
    assert report["export"]["splits"]["train"]["par_video"] == {"V01": 2, "V02": 1, "V09": 1}
    assert report["export"]["splits"]["val"] == {"images": 1, "par_video": {"V01": 1}}
    assert report["pool_upload"]["images"] == 6
    assert report["split_video"]["images"] == 6
    assert report["split_video"]["dans_pool"] == 6

    assert report["table_croisee"]["train"] == {
        "train": 2,
        "val": 1,
        "test": 0,
        "hors_split": 0,
        "absent": 1,
    }
    assert report["table_croisee"]["val"] == {
        "train": 0,
        "val": 0,
        "test": 1,
        "hors_split": 0,
        "absent": 0,
    }

    assert report["split_vu_par_export"]["train"] == {
        "images": 3,
        "vues_train": 2,
        "vues_val": 0,
        "non_vues": 1,
        "boites": {"total": 3, "vues": 3, "non_vues": 0},
    }
    assert report["split_vu_par_export"]["val"] == {
        "images": 1,
        "vues_train": 1,
        "vues_val": 0,
        "non_vues": 0,
        "boites": {"total": 1, "vues": 1, "non_vues": 0},
    }
    assert report["split_vu_par_export"]["test"] == {
        "images": 2,
        "vues_train": 0,
        "vues_val": 1,
        "non_vues": 1,
        "boites": {"total": 1, "vues": 1, "non_vues": 0},
    }
    assert report["total_images"] == 6
    assert report["total_images_vues"] == 4
    assert report["total_boites_vues"] == 5


def test_audit_adjacence_train_val(tmp_path: Path) -> None:
    export, pool, split = _fixtures(tmp_path)

    report = audit_training_export(export, pool, split)

    assert report["adjacence"]["V01"] == {"val": 1, "dans_1": 1, "dans_2": 1, "dans_3": 1}
    assert report["adjacence"]["V02"] == {"val": 0, "dans_1": 0, "dans_2": 0, "dans_3": 0}


def test_cli_ecrit_json_et_refuse_pool_vide(tmp_path: Path) -> None:
    export, pool, split = _fixtures(tmp_path)
    out = tmp_path / "audit" / "rapport.json"

    assert main(["--export", str(export), "--upload-pool", str(pool), "--split", str(split), "--out", str(out)]) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["split_vu_par_export"]["test"]["non_vues"] == 1

    empty = tmp_path / "empty"
    (empty / "images" / "train").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="pool d'upload vide"):
        audit_training_export(export, empty, split)
