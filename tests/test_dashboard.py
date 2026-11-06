"""Tests des fonctions pures du dashboard (sans executer Streamlit)."""

from __future__ import annotations

from shopsight.dashboard.app import available_runs, default_index


def test_default_index_selects_requested_run() -> None:
    runs = ["runs/20261105T091145Z_974a7f", "runs/20261105T090422Z_171ff1"]
    assert default_index(runs, "runs/20261105T090422Z_171ff1") == 1


def test_default_index_falls_back_to_most_recent() -> None:
    runs = ["runs/recent", "runs/ancien"]
    assert default_index(runs, None) == 0
    assert default_index(runs, "runs/absent") == 0


def test_available_runs_ignores_directories_without_manifest(tmp_path) -> None:
    (tmp_path / "valide").mkdir()
    (tmp_path / "valide" / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "incomplet").mkdir()
    (tmp_path / "fichier.txt").write_text("x", encoding="utf-8")

    assert available_runs(str(tmp_path)) == [str(tmp_path / "valide")]
