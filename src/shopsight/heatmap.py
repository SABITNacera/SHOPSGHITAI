"""Heatmap de densite brute (points de pied) + rendu colore.

La matrice accumulee est sauvegardee telle quelle (``.npz``) : le rendu PNG est
une vue, pas la donnee. Cela rend la heatmap auditable et reproductible.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


class HeatmapAccumulator:
    """Accumulateur de points de pied a la resolution de la video."""

    def __init__(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"dimensions invalides : {width}x{height}")
        self.width = width
        self.height = height
        self._acc = np.zeros((height, width), dtype=np.float32)
        self._points = 0

    @property
    def n_points(self) -> int:
        return self._points

    @property
    def max_count(self) -> float:
        return float(self._acc.max()) if self._acc.size else 0.0

    def add(self, x: float, y: float) -> None:
        col = int(np.clip(round(x), 0, self.width - 1))
        row = int(np.clip(round(y), 0, self.height - 1))
        self._acc[row, col] += 1.0
        self._points += 1

    def raw(self) -> np.ndarray:
        """Copie de la matrice de comptage brute (pas normalisee)."""
        return self._acc.copy()

    def render(
        self,
        sigma_px: float = 25.0,
        background: np.ndarray | None = None,
        alpha: float = 0.55,
    ) -> np.ndarray:
        """Retourne une image BGR : heatmap seule ou superposition."""
        if self._points == 0:
            base = (
                background.copy()
                if background is not None
                else np.zeros((self.height, self.width, 3), dtype=np.uint8)
            )
            return base

        smoothed = gaussian_filter(self._acc, sigma=max(0.0, float(sigma_px)))
        peak = float(smoothed.max())
        if peak <= 0:
            peak = 1.0
        normalized = np.clip(smoothed / peak * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

        if background is None:
            return colored
        if background.shape[:2] != (self.height, self.width):
            background = cv2.resize(background, (self.width, self.height))
        return cv2.addWeighted(colored, alpha, background, 1.0 - alpha, 0.0)

    def save(
        self,
        out_dir: str | Path,
        prefix: str = "heatmap",
        sigma_px: float = 25.0,
        background: np.ndarray | None = None,
    ) -> dict[str, str]:
        """Ecrit ``<prefix>.npz`` (brut) et ``<prefix>.png`` (rendu)."""
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)

        npz_path = directory / f"{prefix}.npz"
        np.savez_compressed(
            npz_path,
            raw=self._acc,
            width=np.int32(self.width),
            height=np.int32(self.height),
            n_points=np.int64(self._points),
        )

        png_path = directory / f"{prefix}.png"
        cv2.imwrite(str(png_path), self.render(sigma_px=sigma_px, background=background))
        return {"raw": str(npz_path), "render": str(png_path)}


def load_heatmap(npz_path: str | Path) -> tuple[np.ndarray, int]:
    """Recharge une matrice brute et son nombre de points."""
    with np.load(Path(npz_path)) as payload:
        return payload["raw"].astype(np.float32), int(payload["n_points"])
