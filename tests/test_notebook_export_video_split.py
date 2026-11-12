"""Tests du notebook Colab de reentrainement (split 293, D-18)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_export_video_split.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict[str, object]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells(notebook: dict[str, object]) -> list[str]:
    return [
        "".join(cell["source"])  # type: ignore[index]
        for cell in notebook["cells"]  # type: ignore[index]
        if cell["cell_type"] == "code"  # type: ignore[index]
    ]


def test_notebook_est_un_json_valide_sans_sortie(notebook: dict[str, object]) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    assert len(notebook["cells"]) == 8  # type: ignore[arg-type]
    for cell in notebook["cells"]:  # type: ignore[union-attr]
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_notebook_entraine_avec_les_hyperparametres_de_d18(
    notebook: dict[str, object],
) -> None:
    cells = _code_cells(notebook)
    train = next(cell for cell in cells if "model.train(" in cell)

    for expected in (
        "yolo11n.pt",
        "epochs=50",
        "imgsz=640",
        "batch=16",
        "device=0",
        "optimizer=\"AdamW\"",
        "lr0=0.002",
        "lrf=0.01",
        "patience=20",
        "seed=0",
        "deterministic=True",
        "close_mosaic=10",
    ):
        assert expected in train, expected


def test_notebook_valide_le_split_et_compare_les_deux_modeles(
    notebook: dict[str, object],
) -> None:
    cells = _code_cells(notebook)
    dataset = next(cell for cell in cells if "EXPECTED" in cell)
    assert "{'train': 135, 'val': 19, 'test': 139}" in dataset.replace('"', "'")

    comparison = next(cell for cell in cells if "BASELINE" in cell)
    assert "0.911" in comparison
    assert "0.594" in comparison
    assert "0.731" in comparison
    assert "0.479" in comparison
    assert "for tag, weights in ((\"best_pt\", BEST_PT), (\"export_video_split\", NEW_PT))" in (
        comparison
    )


def test_notebook_verifie_l_identite_du_modele_de_production(
    notebook: dict[str, object],
) -> None:
    cells = _code_cells(notebook)
    weights = next(cell for cell in cells if "PRODUCTION_SHA256" in cell)

    assert "a097ec742a5babc58e0edc525f75dc62ec0b84dade77616a212adf8a0047d98b" in weights
    assert "hashlib.sha256" in weights
    assert "assert digest == PRODUCTION_SHA256" in weights
    # le modele externe (5 505 626 octets) ne doit jamais servir de baseline
    assert "5505626" not in "".join(cells)
    assert "5 505 626" not in "".join("".join(c["source"]) for c in notebook["cells"])  # type: ignore[index]


def test_notebook_sauvegarde_les_artefacts_dans_drive(
    notebook: dict[str, object],
) -> None:
    cells = _code_cells(notebook)
    backup = next(cell for cell in cells if "runs_export_video_split\"" in cell)

    for artifact in ("best.pt", "last.pt", "results.csv", "results.png", "args.yaml"):
        assert artifact in backup
    assert "verdict.json" in backup
