"""Tests des descripteurs d'apparence Re-ID (MS5)."""

from __future__ import annotations

import numpy as np
import pytest

from shopsight.perception.reid import (
    DESCRIPTOR_DIMS,
    TrackDescriptor,
    TrackDescriptorAccumulator,
    cosine_similarity,
    describe_crop,
)


def _frame(color_bgr: tuple[int, int, int], size: int = 100) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = color_bgr
    return frame


def test_descriptor_is_deterministic_and_normalized() -> None:
    frame = _frame((0, 0, 255))
    first = describe_crop(frame, (10.0, 10.0, 80.0, 90.0), 0.9)
    second = describe_crop(frame, (10.0, 10.0, 80.0, 90.0), 0.9)

    assert first is not None
    assert second is not None
    assert first.shape == (DESCRIPTOR_DIMS,)
    assert np.allclose(first, second)
    assert float(np.linalg.norm(first)) == pytest.approx(1.0, abs=1e-6)


def test_rejected_crops_return_none() -> None:
    frame = _frame((10, 120, 200))

    assert describe_crop(frame, (10, 10, 80, 90), 0.4, min_conf=0.5) is None
    assert describe_crop(frame, (10, 10, 30, 90), 0.9, min_width_px=32) is None
    assert describe_crop(frame, (200, 200, 260, 260), 0.9) is None
    assert describe_crop(frame, (10, 10, 10, 90), 0.9) is None


def test_same_colour_is_more_similar_than_different_colours() -> None:
    red = describe_crop(_frame((0, 0, 255)), (10, 10, 80, 90), 0.9)
    red_bis = describe_crop(_frame((0, 0, 255)), (10, 10, 80, 90), 0.8)
    blue = describe_crop(_frame((255, 0, 0)), (10, 10, 80, 90), 0.9)
    assert red is not None and red_bis is not None and blue is not None

    same = cosine_similarity(red, red_bis)
    different = cosine_similarity(red, blue)

    assert same == pytest.approx(1.0, abs=1e-6)
    assert different < 0.9
    assert different <= same


def test_cosine_similarity_edge_cases() -> None:
    zero = np.zeros(4, dtype=float)
    unit = np.array([1.0, 0.0, 0.0, 0.0])

    assert cosine_similarity(zero, unit) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity(np.ones(3), np.ones(4))


def test_accumulator_averages_and_counts_crops() -> None:
    accumulator = TrackDescriptorAccumulator()
    vector = np.zeros(DESCRIPTOR_DIMS, dtype=np.float32)
    vector[0] = 1.0
    vector[-1] = 1.0
    vector /= np.linalg.norm(vector)

    accumulator.add(7, vector)
    accumulator.add(7, vector)
    accumulator.add(9, vector * 0.5)

    descriptors = accumulator.finish()

    assert accumulator.n_crops == 3
    assert accumulator.n_tracks == 2
    assert set(descriptors) == {7, 9}
    assert descriptors[7].n_crops == 2
    assert descriptors[7].dims == DESCRIPTOR_DIMS
    assert descriptors[7].backend == "hsv_histogram"
    assert float(np.linalg.norm(descriptors[7].vector)) == pytest.approx(1.0)
    assert len(descriptors[7].to_list()) == DESCRIPTOR_DIMS


def test_accumulator_rejects_wrong_dimension() -> None:
    accumulator = TrackDescriptorAccumulator()
    with pytest.raises(ValueError):
        accumulator.add(1, np.ones(8, dtype=np.float32))


def test_track_descriptor_reports_dims() -> None:
    descriptor = TrackDescriptor(
        track_id=3,
        backend="hsv_histogram",
        vector=np.array([1.0, 0.0]),
        n_crops=4,
    )
    assert descriptor.dims == 2
    assert descriptor.to_list() == [1.0, 0.0]
