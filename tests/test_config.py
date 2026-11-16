"""Tests de la configuration et de la validation Pydantic."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shopsight.config import DetectorConfig, FusionConfig, PipelineConfig


def test_defaults_are_coherent() -> None:
    config = PipelineConfig()
    assert config.detector.classes == [0]
    assert config.sample_stride == 1
    assert config.fusion.tau_dwell_s == pytest.approx(10.0)


def test_normalized_weights_sum_to_one() -> None:
    fusion = FusionConfig(weights={"T": 2.0, "D": 1.0, "V": 1.0})
    normalized = fusion.normalized_weights()
    assert pytest.approx(sum(normalized.values()), abs=1e-9) == 1.0
    assert pytest.approx(normalized["T"]) == 0.5


def test_reliability_keys_must_match_evidence() -> None:
    with pytest.raises(ValidationError):
        FusionConfig(reliability={"T": 0.9, "D": 0.8})


def test_weight_keys_must_match_evidence() -> None:
    with pytest.raises(ValidationError):
        FusionConfig(weights={"T": 0.5, "I": 0.5})


def test_reliability_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        FusionConfig(reliability={"T": 1.5, "D": 0.5, "V": 0.5})


def test_zero_weight_sum_rejected() -> None:
    with pytest.raises(ValidationError):
        FusionConfig(weights={"T": 0.0, "D": 0.0, "V": 0.0})


def test_u_max_default_and_bounds() -> None:
    assert FusionConfig().u_max == pytest.approx(0.50)
    assert FusionConfig(u_max=0.25).u_max == pytest.approx(0.25)
    with pytest.raises(ValidationError):
        FusionConfig(u_max=1.5)
    with pytest.raises(ValidationError):
        FusionConfig(u_max=-0.1)


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        DetectorConfig(unexpected=1)  # type: ignore[call-arg]


def test_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        DetectorConfig(conf=1.5)


def test_invalid_log_level_rejected() -> None:
    with pytest.raises(ValidationError):
        PipelineConfig(log_level="TRACE")  # type: ignore[arg-type]


def test_spatial_hysteresis_defaults() -> None:
    config = PipelineConfig()
    assert config.zone_enter_frames == 3
    assert config.zone_exit_frames == 3
    assert config.zone_min_revisit_absence_s == pytest.approx(3.0)
    assert config.zone_hysteresis_px == pytest.approx(6.0)


def test_spatial_hysteresis_bounds() -> None:
    for field in ("zone_enter_frames", "zone_exit_frames"):
        with pytest.raises(ValidationError):
            PipelineConfig(**{field: 0})
    with pytest.raises(ValidationError):
        PipelineConfig(zone_min_revisit_absence_s=-1.0)


def test_metric_calibration_is_optional() -> None:
    config = PipelineConfig()
    assert config.pixels_per_meter is None
    assert config.distance_min_step_px == pytest.approx(2.0)
    assert config.distance_max_step_bbox_heights == pytest.approx(2.0)

    calibrated = PipelineConfig(pixels_per_meter=42.0)
    assert calibrated.pixels_per_meter == pytest.approx(42.0)

    with pytest.raises(ValidationError):
        PipelineConfig(pixels_per_meter=0.0)
    with pytest.raises(ValidationError):
        PipelineConfig(pixels_per_meter=-3.0)
    with pytest.raises(ValidationError):
        PipelineConfig(distance_min_step_px=-1.0)
    with pytest.raises(ValidationError):
        PipelineConfig(distance_max_step_bbox_heights=0.0)
