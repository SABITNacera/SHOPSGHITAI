"""Tests de l'ecriture / relecture des artefacts et des empreintes."""

from __future__ import annotations

import pandas as pd
import pytest

from shopsight.artifacts import (
    hash_json,
    package_versions,
    read_json,
    read_table,
    sha256_text,
    write_json,
    write_table,
)


def test_sha256_text_is_stable() -> None:
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")


def test_hash_json_ignores_key_order() -> None:
    assert hash_json({"a": 1, "b": 2}) == hash_json({"b": 2, "a": 1})
    assert hash_json({"a": 1}) != hash_json({"a": 2})


def test_write_and_read_json(tmp_path) -> None:
    path = write_json({"x": [1, 2]}, tmp_path / "nested" / "payload.json")
    assert path.is_file()
    assert read_json(path) == {"x": [1, 2]}


def test_table_roundtrip_parquet(tmp_path) -> None:
    frame = pd.DataFrame({"track_id": [1, 2], "dwell_s": [0.5, 1.5]})
    path = write_table(frame, tmp_path / "t.parquet")
    reloaded = read_table(path)
    assert list(reloaded.columns) == ["track_id", "dwell_s"]
    assert reloaded["dwell_s"].tolist() == pytest.approx([0.5, 1.5])


def test_table_roundtrip_csv(tmp_path) -> None:
    frame = pd.DataFrame({"zone": ["a", "b"]})
    path = write_table(frame, tmp_path / "t.csv")
    assert read_table(path)["zone"].tolist() == ["a", "b"]


def test_unsupported_extension_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        write_table(pd.DataFrame(), tmp_path / "t.xlsx")


def test_missing_table_returns_empty_frame(tmp_path) -> None:
    assert read_table(tmp_path / "absent.parquet").empty


def test_empty_csv_returns_empty_frame(tmp_path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert read_table(empty).empty


def test_package_versions_reports_python() -> None:
    versions = package_versions()
    assert "python" in versions
    assert versions["python"].count(".") >= 1
