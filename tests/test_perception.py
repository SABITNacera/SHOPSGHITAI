"""Tests de la resolution des poids et du contrat de Detection (sans torch)."""

from __future__ import annotations

import pytest

from shopsight.perception import Detection, resolve_model_path


def test_detection_foot_is_bottom_center() -> None:
    detection = Detection(
        frame_idx=3, ts=0.2, track_id=7, bbox=(10.0, 20.0, 30.0, 80.0), conf=0.9
    )
    assert detection.foot == pytest.approx((20.0, 80.0))
    assert detection.center == pytest.approx((20.0, 50.0))


def test_preferred_path_wins(tmp_path) -> None:
    preferred = tmp_path / "custom.pt"
    preferred.write_bytes(b"x")
    assert resolve_model_path(preferred, tmp_path) == str(preferred)


def test_falls_back_to_models_best(tmp_path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    best = models / "best.pt"
    best.write_bytes(b"x")
    assert resolve_model_path("models/absent.pt", tmp_path) == str(best)


def test_falls_back_to_coco_download_name(tmp_path) -> None:
    """Aucun fichier local : Ultralytics telechargera le poids COCO nomme."""
    assert resolve_model_path("models/absent.pt", tmp_path) == "yolo11n.pt"


def test_project_root_is_repository_root() -> None:
    """L'installation editable doit pointer sur le depot, pas sur site-packages."""
    from shopsight.perception import _default_project_root

    root = _default_project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "shopsight").is_dir()


def test_legacy_coco_weight_is_the_last_local_candidate(tmp_path) -> None:
    legacy = tmp_path / "legacy" / "cctv_heatmap"
    legacy.mkdir(parents=True)
    weight = legacy / "yolo11n.pt"
    weight.write_bytes(b"x")
    assert resolve_model_path("models/absent.pt", tmp_path) == str(weight)
