"""Tests de l'accumulateur de heatmap et de sa persistance."""

from __future__ import annotations

import numpy as np
import pytest

from shopsight.heatmap import HeatmapAccumulator, load_heatmap


def test_empty_accumulator_renders_zeros() -> None:
    accumulator = HeatmapAccumulator(40, 30)
    assert accumulator.n_points == 0
    assert accumulator.max_count == 0.0
    image = accumulator.render()
    assert image.shape == (30, 40, 3)
    assert np.count_nonzero(image) == 0


def test_points_are_accumulated_and_clipped() -> None:
    accumulator = HeatmapAccumulator(20, 10)
    accumulator.add(5, 5)
    accumulator.add(5, 5)
    accumulator.add(-100, 1000)  # doit etre borne dans l'image
    assert accumulator.n_points == 3

    raw = accumulator.raw()
    assert raw.shape == (10, 20)
    assert raw[5, 5] == pytest.approx(2.0)
    assert raw[9, 0] == pytest.approx(1.0)
    assert accumulator.max_count == pytest.approx(2.0)


def test_raw_returns_copy() -> None:
    accumulator = HeatmapAccumulator(8, 8)
    accumulator.add(1, 1)
    raw = accumulator.raw()
    raw[0, 0] = 99.0
    assert accumulator.raw()[0, 0] == pytest.approx(0.0)


def test_render_with_background_keeps_shape() -> None:
    accumulator = HeatmapAccumulator(32, 24)
    accumulator.add(16, 12)
    background = np.full((24, 32, 3), 128, dtype=np.uint8)
    image = accumulator.render(background=background)
    assert image.shape == (24, 32, 3)
    assert image.dtype == np.uint8
    # la zone chaude doit differer du fond uniforme
    assert int(image[12, 16].sum()) != int(background[12, 16].sum())


def test_save_and_reload_roundtrip(tmp_path) -> None:
    accumulator = HeatmapAccumulator(16, 12)
    for x in range(16):
        accumulator.add(x, 6)
    paths = accumulator.save(tmp_path, prefix="hm", background=None)

    reloaded, n_points = load_heatmap(paths["raw"])
    assert n_points == 16
    assert reloaded.shape == (12, 16)
    assert reloaded.sum() == pytest.approx(accumulator.raw().sum())
    # Invariant MS4 : la somme brute egale le nombre de points de pied accumules.
    assert reloaded.sum() == pytest.approx(n_points)
    assert (tmp_path / "hm.png").is_file()


def test_invalid_dimensions_rejected() -> None:
    with pytest.raises(ValueError):
        HeatmapAccumulator(0, 10)


def test_coverage_rejects_points_outside_visible_polygon() -> None:
    accumulator = HeatmapAccumulator(40, 30)
    accumulator.set_coverage_polygon([(0, 0), (20, 0), (20, 30), (0, 30)])

    accumulator.add(5, 5)      # visible
    accumulator.add(15, 25)    # visible
    accumulator.add(30, 5)     # angle mort
    accumulator.add(39, 29)    # angle mort
    accumulator.add(-5, 5)     # hors cadre

    assert accumulator.n_points_attempted == 5
    assert accumulator.n_points_rejected == 3
    assert accumulator.n_points == 2
    assert accumulator.raw().sum() == pytest.approx(2.0)
    assert 0.4 < accumulator.coverage_fraction < 0.6


def test_coverage_renders_grey_outside_and_keeps_inside() -> None:
    from shopsight.coverage import COVERAGE_GREY

    accumulator = HeatmapAccumulator(20, 10)
    accumulator.set_coverage_polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    image = accumulator.render()

    assert tuple(image[5, 15]) == (COVERAGE_GREY, COVERAGE_GREY, COVERAGE_GREY)
    assert tuple(image[5, 5]) == (0, 0, 0)
    assert accumulator.coverage_mask() is not None
    assert accumulator.coverage_mask().sum() > 0


def test_coverage_is_persisted_in_npz(tmp_path) -> None:
    from shopsight.heatmap import load_heatmap_audit

    accumulator = HeatmapAccumulator(16, 12)
    accumulator.set_coverage_polygon([(0, 0), (8, 0), (8, 12), (0, 12)])
    accumulator.add(2, 2)
    accumulator.add(14, 2)
    paths = accumulator.save(tmp_path, prefix="covered")

    audit = load_heatmap_audit(paths["raw"])
    assert audit["n_points"] == 1
    assert audit["n_points_attempted"] == 2
    assert audit["n_points_rejected"] == 1
    assert audit["coverage_enabled"] is True
    assert audit["coverage"].shape == (12, 16)
    assert audit["coverage"][2, 2]
    assert not audit["coverage"][2, 14]


def test_legacy_npz_without_audit_fields_still_loads(tmp_path) -> None:
    from shopsight.heatmap import load_heatmap_audit

    path = tmp_path / "legacy.npz"
    np.savez_compressed(path, raw=np.zeros((4, 4), dtype=np.float32), n_points=np.int64(0))

    audit = load_heatmap_audit(path)
    assert audit["n_points"] == 0
    assert audit["n_points_rejected"] == 0
    assert audit["coverage_enabled"] is False
    assert audit["coverage"] is None


def test_coverage_rejects_degenerate_polygon() -> None:
    accumulator = HeatmapAccumulator(10, 10)
    with pytest.raises(ValueError):
        accumulator.set_coverage_polygon([(0, 0), (5, 5)])
