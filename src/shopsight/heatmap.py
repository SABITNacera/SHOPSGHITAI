"""Heatmap de densite brute (points de pied) + rendu colore.

La matrice accumulee est sauvegardee telle quelle (``.npz``) : le rendu PNG est
une vue, pas la donnee. Cela rend la heatmap auditable et reproductible.

Une couverture camera optionnelle permet d'ignorer les points hors du champ
reellement visible et de griser les angles morts au rendu, au lieu de les
colorer comme des zones sans trafic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from shopsight.coverage import COVERAGE_GREY


class HeatmapAccumulator:
    """Accumulateur de points de pied a la resolution de la video."""

    def __init__(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"dimensions invalides : {width}x{height}")
        self.width = width
        self.height = height
        self._acc = np.zeros((height, width), dtype=np.float32)
        self._coverage: np.ndarray | None = None
        self._points = 0
        self._attempted = 0
        self._rejected = 0

    @property
    def n_points(self) -> int:
        return self._points

    @property
    def n_points_attempted(self) -> int:
        return self._attempted

    @property
    def n_points_rejected(self) -> int:
        return self._rejected

    @property
    def has_coverage(self) -> bool:
        return self._coverage is not None

    @property
    def n_covered_pixels(self) -> int:
        if self._coverage is None:
            return self.width * self.height
        return int(self._coverage.sum())

    @property
    def coverage_fraction(self) -> float:
        return self.n_covered_pixels / float(self.width * self.height)

    @property
    def max_count(self) -> float:
        return float(self._acc.max()) if self._acc.size else 0.0

    def set_coverage_polygon(self, polygon: list[tuple[float, float]]) -> None:
        """Definit la zone visible ; tout point hors polygone est ignore."""
        if len(polygon) < 3:
            raise ValueError(f"couverture: au moins 3 points requis, recu {len(polygon)}")
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        pts = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 1)
        self._coverage = mask.astype(bool)

    def is_covered(self, x: float, y: float) -> bool:
        """Vrai si le point est dans le cadre et dans la couverture."""
        if not (0.0 <= x < self.width and 0.0 <= y < self.height):
            return False
        if self._coverage is None:
            return True
        return bool(self._coverage[int(y), int(x)])

    def add(self, x: float, y: float) -> None:
        self._attempted += 1
        if self.has_coverage and not self.is_covered(x, y):
            self._rejected += 1
            return
        col = int(np.clip(round(x), 0, self.width - 1))
        row = int(np.clip(round(y), 0, self.height - 1))
        self._acc[row, col] += 1.0
        self._points += 1

    def raw(self) -> np.ndarray:
        """Copie de la matrice de comptage brute (pas normalisee)."""
        return self._acc.copy()

    def coverage_mask(self) -> np.ndarray | None:
        """Copie du masque de couverture, ou ``None`` si desactive."""
        return None if self._coverage is None else self._coverage.copy()

    def _apply_coverage(self, image: np.ndarray) -> np.ndarray:
        if self._coverage is None:
            return image
        result = image.copy()
        result[~self._coverage] = COVERAGE_GREY
        return result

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
            return self._apply_coverage(base)

        smoothed = gaussian_filter(self._acc, sigma=max(0.0, float(sigma_px)))
        peak = float(smoothed.max())
        if peak <= 0:
            peak = 1.0
        normalized = np.clip(smoothed / peak * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

        if background is None:
            return self._apply_coverage(colored)
        if background.shape[:2] != (self.height, self.width):
            background = cv2.resize(background, (self.width, self.height))
        blended = cv2.addWeighted(colored, alpha, background, 1.0 - alpha, 0.0)
        return self._apply_coverage(blended)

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
            n_points_attempted=np.int64(self._attempted),
            n_points_rejected=np.int64(self._rejected),
            coverage_enabled=np.bool_(self._coverage is not None),
            coverage=(
                self._coverage
                if self._coverage is not None
                else np.ones((self.height, self.width), dtype=bool)
            ),
        )

        png_path = directory / f"{prefix}.png"
        cv2.imwrite(str(png_path), self.render(sigma_px=sigma_px, background=background))
        return {"raw": str(npz_path), "render": str(png_path)}


def load_heatmap(npz_path: str | Path) -> tuple[np.ndarray, int]:
    """Recharge une matrice brute et son nombre de points."""
    with np.load(Path(npz_path)) as payload:
        return payload["raw"].astype(np.float32), int(payload["n_points"])


def load_heatmap_audit(npz_path: str | Path) -> dict[str, Any]:
    """Recharge les metadonnees de couverture et de points d'une heatmap."""
    with np.load(Path(npz_path)) as payload:
        keys = set(payload.files)
        coverage = payload["coverage"].astype(bool) if "coverage" in keys else None
        return {
            "n_points": int(payload["n_points"]),
            "n_points_attempted": int(
                payload["n_points_attempted"] if "n_points_attempted" in keys else payload["n_points"]
            ),
            "n_points_rejected": int(
                payload["n_points_rejected"] if "n_points_rejected" in keys else 0
            ),
            "coverage_enabled": bool(
                payload["coverage_enabled"] if "coverage_enabled" in keys else False
            ),
            "coverage": coverage,
        }
