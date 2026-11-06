"""Tests E3 : comparaison de deux runs et rapport de reproductibilite."""

from __future__ import annotations

from pathlib import Path

from scripts.evaluate import compare


def _run(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir()
    return path


def test_compare_detects_differences_and_writes_report(tmp_path: Path) -> None:
    run_a = _run(tmp_path, "a")
    run_b = _run(tmp_path, "b")
    (run_a / "tracks.parquet").write_bytes(b"same")
    (run_b / "tracks.parquet").write_bytes(b"same")
    (run_a / "segments.parquet").write_bytes(b"a")
    (run_b / "segments.parquet").write_bytes(b"b")

    result = compare(run_a, run_b)

    assert result["identical"] == ["tracks.parquet"]
    assert result["different"] == ["segments.parquet"]
    report = run_a / "evaluation" / "reproducibility.md"
    text = report.read_text(encoding="utf-8")
    assert "E3 - Reproductibilite" in text
    assert "| `segments.parquet` | DIFFERENT |" in text
    assert "ecart detecte" in text


def test_compare_excludes_nondeterministic_artifacts(tmp_path: Path) -> None:
    run_a = _run(tmp_path, "a")
    run_b = _run(tmp_path, "b")
    (run_a / "zone_metrics.csv").write_text("x\n1\n", encoding="utf-8")
    (run_b / "zone_metrics.csv").write_text("x\n1\n", encoding="utf-8")
    (run_a / "manifest.json").write_text("{}", encoding="utf-8")
    (run_b / "manifest.json").write_text('{"run_id": "autre"}', encoding="utf-8")
    (run_a / "run.log").write_text("a", encoding="utf-8")
    (run_b / "run.log").write_text("b", encoding="utf-8")

    result = compare(run_a, run_b)

    assert result["different"] == []
    assert result["only_in_a"] == []
    assert result["only_in_b"] == []
    assert f"{len(result['identical'])}/{len(result['identical'])}" in (
        run_a / "evaluation" / "reproducibility.md"
    ).read_text(encoding="utf-8")
