"""Tests du polygone de couverture camera (angles morts exclus)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from shopsight.coverage import CoveragePolygon, load_coverage


def _write_json(tmp_path, payload) -> str:
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_load_list_format_exposes_sha_and_mask(tmp_path) -> None:
    path = _write_json(tmp_path, [[0, 0], [20, 0], [20, 20], [0, 20]])
    coverage = load_coverage(path, 40, 30)

    assert isinstance(coverage, CoveragePolygon)
    assert coverage.points[0] == (0.0, 0.0)
    assert len(coverage.sha256) == 64
    assert coverage.path == path

    mask = coverage.mask(40, 30)
    assert mask.shape == (30, 40)
    assert mask.dtype == bool
    assert mask[10, 10]
    assert not mask[25, 35]
    assert 0.0 < mask.mean() < 1.0


def test_load_dict_format_accepts_polygon_key(tmp_path) -> None:
    path = _write_json(
        tmp_path,
        {"polygon": [[5, 5], [35, 5], [35, 25], [5, 25]], "note": "vitrine"},
    )
    coverage = load_coverage(path, 40, 30)
    assert len(coverage.points) == 4
    assert coverage.mask(40, 30)[15, 20]


def test_mask_rejects_invalid_dimensions(tmp_path) -> None:
    path = _write_json(tmp_path, [[0, 0], [10, 0], [10, 10]])
    coverage = load_coverage(path, 20, 20)
    with pytest.raises(ValueError):
        coverage.mask(0, 20)


@pytest.mark.parametrize(
    "payload",
    [
        [[0, 0], [10, 0]],
        [[0, 0], [0, 0], [0, 0]],
        [[0, 0], [10, 0], [10, 0]],
        [[0, 0], [10, 0], "x"],
        [[0, 0], [10, 0], [10]],
        [[0, 0], [10, 0], [math.inf, 5]],
        [[-100, 0], [10, 0], [10, 10]],
        [[0, 0], [10, 0], [10, 1000]],
        {"note": "sans polygone"},
        "pas une liste",
    ],
)
def test_invalid_payloads_are_rejected(tmp_path, payload) -> None:
    path = _write_json(tmp_path, payload)
    with pytest.raises(ValueError):
        load_coverage(path, 40, 30)


def test_missing_and_unreadable_files_are_rejected(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_coverage(tmp_path / "absent.json", 40, 30)

    broken = tmp_path / "broken.json"
    broken.write_text("{ceci n'est pas du json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_coverage(broken, 40, 30)


def test_points_slightly_outside_frame_are_tolerated(tmp_path) -> None:
    # Un polygone dessine a la main peut depasser d'un pixel : la tolerance
    # evite un rejet inutile sans accepter un polygone franchement hors cadre.
    path = _write_json(tmp_path, [[-0.5, 0], [39.5, 0], [39.5, 29.5], [0, 29.5]])
    coverage = load_coverage(path, 40, 30)
    assert np.count_nonzero(coverage.mask(40, 30)) > 0


def test_utf8_bom_is_accepted(tmp_path) -> None:
    # PowerShell 5.1 et certains editeurs Windows prependent un BOM.
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf[[0, 0], [10, 0], [10, 10], [0, 10]]")
    coverage = load_coverage(path, 20, 20)
    assert len(coverage.points) == 4
