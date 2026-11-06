"""Ecriture et relecture des artefacts d'un run.

Contrat : tout run produit un dossier autonome, lisible par le dashboard sans
recalcul ni acces video.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

DISTRIBUTIONS = (
    "torch",
    "torchvision",
    "ultralytics",
    "opencv-python",
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "streamlit",
    "plotly",
    "scipy",
    "matplotlib",
)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def package_versions() -> dict[str, str]:
    """Versions installees, sans importer les paquets lourds."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for distribution in DISTRIBUTIONS:
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "absent"
    return versions


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return sha256_text(canonical)


def write_json(payload: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return target


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    """Ecrit un DataFrame selon l'extension (``.parquet`` ou ``.csv``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        frame.to_parquet(target, index=False)
    elif target.suffix == ".csv":
        frame.to_csv(target, index=False, encoding="utf-8")
    else:
        raise ValueError(f"extension non supportee : {target.suffix}")
    return target


def read_table(path: str | Path) -> pd.DataFrame:
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        return pd.DataFrame()
    if target.suffix == ".parquet":
        return pd.read_parquet(target)
    if target.suffix == ".csv":
        try:
            return pd.read_csv(target)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    raise ValueError(f"extension non supportee : {target.suffix}")


def environment_block() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "inconnu",
    }
