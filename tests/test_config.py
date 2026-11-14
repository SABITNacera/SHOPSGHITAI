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
