"""Tests du decoupage personnel / clients du prototype legacy.

Le personnel est designe par le flag ``employee_zone`` (caisse). Ces tests
verifient le chargement du flag, les helpers de ``core/employee.py`` et le
rendu du compteur employe sans ouvrir de fenetre OpenCV.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy" / "cctv_heatmap"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


zone_manager = _load("legacy_emp_zone_manager", LEGACY / "core" / "zone_manager.py")
employee = _load("legacy_emp_employee", LEGACY / "core" / "employee.py")
metrics_dst = _load("legacy_emp_metrics_dst", LEGACY / "core" / "metrics_DST.py")

Zone = zone_manager.Zone
ZoneAnnotator = zone_manager.ZoneAnnotator


@dataclass
class FakeDetection:
    """Detection minimale exposeant ``track_id`` et ``foot_point``."""

    track_id: int
    x: float
    y: float = 100.0

    @property
    def foot_point(self) -> tuple[float, float]:
        return (self.x, self.y)


def _zone(name: str, employee_zone: bool = False) -> Zone:
    return Zone(
        zone_id=0,
        name=name,
        polygon=[(0, 0), (100, 0), (100, 200), (0, 200)],
        employee_zone=employee_zone,
    )


def test_zone_flag_roundtrip_and_default() -> None:
    flagged = Zone.from_dict(
        {
            "zone_id": 0,
            "name": "caisse",
            "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "color_bgr": [255, 100, 100],
            "employee_zone": True,
        }
    )
    assert flagged.employee_zone is True
    assert flagged.to_dict()["employee_zone"] is True

    legacy_zone = Zone.from_dict(
        {
            "zone_id": 1,
            "name": "centre",
            "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "color_bgr": [100, 255, 100],
        }
    )
    assert legacy_zone.employee_zone is False
    assert "employee_zone" not in legacy_zone.to_dict()


def test_shipped_zones_json_flags_only_caisse() -> None:
    zones = ZoneAnnotator.load(str(LEGACY / "zones.json"))
    flagged = [zone.name for zone in zones if zone.employee_zone]

    assert flagged == ["caisse"]
    assert all(not zone.employee_zone for zone in zones if zone.name != "caisse")


def test_employee_zone_helpers_accept_objects_and_dicts() -> None:
    zones = [_zone("caisse", True), _zone("centre")]
    dict_zones = [zone.to_dict() for zone in zones]

    assert employee.employee_zone_names(zones) == ["caisse"]
    assert employee.employee_zone_names(dict_zones) == ["caisse"]
    assert employee.employee_zones(dict_zones)[0]["name"] == "caisse"


def test_update_employee_ids_is_sticky_and_zone_scoped() -> None:
    zones = [_zone("caisse", True)]

    identifiers = employee.update_employee_ids(
        [FakeDetection(track_id=1, x=50.0), FakeDetection(track_id=2, x=500.0)],
        zones,
        set(),
    )
    assert identifiers == {1}

    # Une fois classe employe, la piste reste employee meme hors de la zone.
    identifiers = employee.update_employee_ids(
        [FakeDetection(track_id=1, x=900.0)], zones, identifiers
    )
    assert identifiers == {1}

    # Sans zone designee, aucune piste n'est employee.
    assert employee.update_employee_ids(
        [FakeDetection(track_id=3, x=50.0)], [_zone("centre")], set()
    ) == set()


def test_split_detections_preserves_order() -> None:
    detections = [
        FakeDetection(track_id=1, x=50.0),
        FakeDetection(track_id=2, x=500.0),
        FakeDetection(track_id=3, x=60.0),
    ]

    staff, customers = employee.split_detections(detections, {1, 3})

    assert [det.track_id for det in staff] == [1, 3]
    assert [det.track_id for det in customers] == [2]


def test_employee_engagement_summary_counts_tracks_and_mean_score() -> None:
    scores = {
        1: metrics_dst.EngagementScore(final_score=0.6, level="medium", track_id=1),
        3: metrics_dst.EngagementScore(final_score=0.8, level="high", track_id=3),
    }

    summary = employee.employee_engagement_summary(scores, {"caisse": 2})

    assert summary["n_tracks"] == 2
    assert summary["mean_score"] == pytest.approx(0.7)
    assert summary["zone_counts"] == {"caisse": 2}
    assert employee.employee_engagement_summary({})["n_tracks"] == 0


@pytest.fixture
def dashboard_module():
    """Charge le dashboard avec un shim ``core`` sans toucher au ``sys.path``."""
    saved = {
        key: sys.modules.get(key)
        for key in ("core", "core.zone_manager", "core.metrics_DST")
    }
    core_pkg = types.ModuleType("core")
    core_pkg.__path__ = []  # type: ignore[attr-defined]
    sys.modules["core"] = core_pkg
    sys.modules["core.zone_manager"] = zone_manager
    sys.modules["core.metrics_DST"] = metrics_dst
    try:
        yield _load("legacy_emp_dashboard", LEGACY / "utils" / "dashboard.py")
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def test_dashboard_employee_section_draws_counter_without_gui(dashboard_module) -> None:
    window = object.__new__(dashboard_module.DashboardWindow)
    window.W = 420
    window.PAD = 16
    window.zones = [_zone("caisse", True)]

    background = 12
    img = np.full((820, window.W, 3), background, dtype=np.uint8)
    score = metrics_dst.EngagementScore(final_score=0.75, level="high", track_id=7)

    end_y = window._section_employees(img, 64, {"caisse": 1}, {7: score})

    assert end_y > 64
    assert np.any(img != background)


def test_dashboard_employee_section_is_noop_without_staff(dashboard_module) -> None:
    window = object.__new__(dashboard_module.DashboardWindow)
    window.W = 420
    window.PAD = 16
    window.zones = [_zone("centre")]

    background = 12
    img = np.full((820, window.W, 3), background, dtype=np.uint8)

    assert window._section_employees(img, 64, {}, {}) == 64
    assert np.all(img == background)


def test_employee_rule_is_documented_as_heuristic() -> None:
    assert "heuristique" in employee.EMPLOYEE_RULE
    assert "employee_zone" in employee.EMPLOYEE_RULE
