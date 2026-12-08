"""Tests de la configuration tracker epinglee (MS3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from shopsight.perception.tracker import (
    REQUIRED_KEYS,
    TrackerConfigError,
    load_tracker_config,
    parse_tracker_yaml,
    resolve_tracker_path,
    sha256_file,
    tracker_fingerprint,
    validate_tracker_config,
)

VALID_YAML = """\
# configuration de test
tracker_type: bytetrack
track_high_thresh: 0.35
track_low_thresh: 0.10
new_track_thresh: 0.45
track_buffer: 26
match_thresh: 0.80
fuse_score: true
"""


def test_parse_tracker_yaml_types_comments_and_spaces() -> None:
    parameters = parse_tracker_yaml(VALID_YAML.replace(":", " : ", 1))

    assert parameters["tracker_type"] == "bytetrack"
    assert parameters["track_high_thresh"] == pytest.approx(0.35)
    assert parameters["track_buffer"] == 26
    assert parameters["fuse_score"] is True


def test_parse_rejects_duplicate_key() -> None:
    with pytest.raises(TrackerConfigError, match="dupliquee"):
        parse_tracker_yaml("track_buffer: 26\ntrack_buffer: 30\n")


def test_parse_rejects_nested_structure() -> None:
    with pytest.raises(TrackerConfigError, match="imbriquee"):
        parse_tracker_yaml("parent: 1\n  child: 1\n")


def test_parse_rejects_missing_value() -> None:
    with pytest.raises(TrackerConfigError, match="valeur vide"):
        parse_tracker_yaml("track_buffer:\n")


def test_validate_rejects_missing_keys() -> None:
    parameters = parse_tracker_yaml(VALID_YAML)
    del parameters["match_thresh"]

    with pytest.raises(TrackerConfigError, match="match_thresh"):
        validate_tracker_config(parameters)


def test_validate_rejects_out_of_range_threshold() -> None:
    parameters = parse_tracker_yaml(VALID_YAML)
    parameters["track_high_thresh"] = 1.5

    with pytest.raises(TrackerConfigError, match="hors de"):
        validate_tracker_config(parameters)


def test_validate_rejects_non_integer_buffer() -> None:
    parameters = parse_tracker_yaml(VALID_YAML)
    parameters["track_buffer"] = 2.5

    with pytest.raises(TrackerConfigError, match="entier"):
        validate_tracker_config(parameters)


def test_validate_rejects_non_boolean_fuse_score() -> None:
    parameters = parse_tracker_yaml(VALID_YAML)
    parameters["fuse_score"] = "yes"

    with pytest.raises(TrackerConfigError, match="fuse_score"):
        validate_tracker_config(parameters)


def test_validate_rejects_high_below_low() -> None:
    parameters = parse_tracker_yaml(VALID_YAML)
    parameters["track_high_thresh"] = 0.05

    with pytest.raises(TrackerConfigError, match="track_high_thresh"):
        validate_tracker_config(parameters)


def test_repository_config_is_pinned_and_valid() -> None:
    path = resolve_tracker_path("config/bytetrack.yaml")

    parameters = load_tracker_config(path)

    assert path.is_file()
    assert set(REQUIRED_KEYS) <= set(parameters)
    assert parameters["tracker_type"] == "bytetrack"
    assert parameters["track_buffer"] == 26
    assert parameters["track_high_thresh"] == pytest.approx(0.35)
    assert parameters["track_low_thresh"] == pytest.approx(0.10)
    assert parameters["new_track_thresh"] == pytest.approx(0.45)
    assert parameters["match_thresh"] == pytest.approx(0.80)
    assert parameters["fuse_score"] is True


def test_fingerprint_hashes_file_and_converts_buffer_to_seconds(tmp_path: Path) -> None:
    path = tmp_path / "bytetrack.yaml"
    path.write_text(VALID_YAML, encoding="utf-8")

    fingerprint = tracker_fingerprint(path, fps_effective=13.09)
    payload = fingerprint.to_dict()

    assert payload["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert payload["sha256"] == sha256_file(path)
    assert payload["tracker_type"] == "bytetrack"
    assert payload["track_buffer_frames"] == 26
    assert payload["track_buffer_s"] == pytest.approx(26 / 13.09, abs=1e-4)
    assert payload["track_point"] == "bbox_center"
    assert payload["shelf_point"] == "bottom_center"
    assert payload["evaluation_scope"] == "same_clip"


def test_fingerprint_without_fps_leaves_buffer_seconds_undefined(tmp_path: Path) -> None:
    path = tmp_path / "bytetrack.yaml"
    path.write_text(VALID_YAML, encoding="utf-8")

    assert tracker_fingerprint(path).track_buffer_s is None


def test_absolute_path_wins_over_project_root(tmp_path: Path) -> None:
    absolute = tmp_path / "custom.yaml"
    assert resolve_tracker_path(absolute, tmp_path / "ignored") == absolute


def test_relative_path_is_anchored_on_project_root(tmp_path: Path) -> None:
    assert resolve_tracker_path("config/bytetrack.yaml", tmp_path) == (
        tmp_path / "config" / "bytetrack.yaml"
    )


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="introuvable"):
        load_tracker_config(tmp_path / "absent.yaml")
