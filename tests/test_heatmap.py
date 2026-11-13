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
