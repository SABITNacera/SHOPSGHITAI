"""Genere la figure d'architecture generale de ShopSight AI.

La figure est volontairement autonome : elle ne lit aucun artefact de run et
n'appelle aucun modele. Elle documente le flux ``entrees -> validation ->
perception -> analyse spatiale -> fusion M3 -> artefacts -> dashboard`` ainsi
que le module optionnel de distance a l'etagere.

Sorties :
- ``docs/figures/architecture.png`` (rendu pour le README et le rapport) ;
- ``docs/figures/architecture.svg`` (version vectorielle).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "figures"

INK = "#111827"
MUTED = "#4b5563"


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str] | None = None,
    *,
    face: str,
    edge: str,
    title_size: float = 10.5,
    body_size: float = 8.6,
) -> None:
    """Dessine un bloc arrondi avec un titre et un corps de texte."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.45,rounding_size=1.4",
        linewidth=1.3,
        edgecolor=edge,
        facecolor=face,
        alpha=0.96,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 1.6,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=edge,
        zorder=3,
    )
    if lines:
        ax.text(
            x + 1.6,
            y + h - 5.7,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=body_size,
            color=INK,
            linespacing=1.35,
            zorder=3,
        )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    label: str | None = None,
    dashed: bool = False,
    color: str = MUTED,
    label_offset: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Fleche orientee, avec un libelle optionnel."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.5,
            linestyle="--" if dashed else "-",
            color=color,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=1,
        )
    )
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=color,
            style="italic",
            zorder=4,
        )


def polyline_arrow(
    ax,
    points: list[tuple[float, float]],
    *,
    color: str = MUTED,
) -> None:
    """Fleche en tirets qui contourne les blocs intermediaires."""
    for start, end in zip(points[:-2], points[1:-1], strict=False):
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            linestyle="--",
            linewidth=1.5,
            color=color,
            zorder=1,
        )
    arrow(ax, points[-2], points[-1], dashed=True, color=color)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.2, 14.6))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 166)
    ax.axis("off")

    ax.text(
        60,
        163.5,
        "ShopSight AI — architecture générale",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        60,
        159.5,
        "Traitement offline d'une vidéo CCTV : composants, flux de données et interactions",
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )

    # ------------------------------------------------------------------
    # Entrees
    # ------------------------------------------------------------------
    top_y, top_h = 143.0, 11.5
    entries = [
        (1.5, 21.0, "Vidéo CCTV", ["MP4 / frames", "caméra fixe"]),
        (24.5, 21.0, "zones.json", ["schéma v2", "2 couches"]),
        (47.5, 21.0, "Poids YOLO11", ["best.pt", "yolo11n.pt"]),
        (70.5, 21.0, "bytetrack.yaml", ["paramètres", "de suivi"]),
        (93.5, 25.0, "Géométrie étagère", ["shelf_segments_reel.json", "(optionnel)"]),
    ]
    for x, w, title, lines in entries:
        box(
            ax,
            x,
            top_y,
            w,
            top_h,
            title,
            lines,
            face="#dbeafe",
            edge="#1d4ed8",
            title_size=9.6,
            body_size=7.8,
        )

    # ------------------------------------------------------------------
    # Validation et preparation
    # ------------------------------------------------------------------
    val_y, val_h = 125.0, 11.0
    box(
        ax,
        1.5,
        val_y,
        117.0,
        val_h,
        "Validation & préparation",
        [
            "probe vidéo (résolution, FPS, nombre de frames)  ·  validation du schéma de zones v2 + SHA-256",
            "résolution des poids et du tracker  ·  configuration figée pour un run reproductible",
        ],
        face="#e0e7ff",
        edge="#4338ca",
        title_size=10.5,
        body_size=8.4,
    )
    for x, w, *_ in entries:
        arrow(ax, (x + w / 2, top_y), (x + w / 2, val_y + val_h - 0.4))

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
    per_y, per_h = 100.0, 16.0
    box(
        ax,
        1.5,
        per_y,
        34.0,
        per_h,
        "Détection YOLO11",
        ["personnes", "boîte englobante + confiance", "classe « personne » uniquement"],
        face="#ccfbf1",
        edge="#0f766e",
        title_size=10.2,
        body_size=8.2,
    )
    box(
        ax,
        39.0,
        per_y,
        45.0,
        per_h,
        "Suivi ByteTrack + ReID (optionnel)",
        [
            "identifiant de piste stable (track_id)",
            "point de suivi = centre de boîte",
            "ReID : descripteurs d'apparence, jamais une identité",
        ],
        face="#ccfbf1",
        edge="#0f766e",
        title_size=10.2,
        body_size=8.2,
    )
    arrow(ax, (35.5, per_y + per_h / 2), (39.0, per_y + per_h / 2), label="crops")
    arrow(ax, (60.0, val_y), (60.0, per_y + per_h - 0.4), label="frames + configuration", label_offset=(0.0, 1.0))

    # ------------------------------------------------------------------
    # Analyse spatiale et distance etagere
    # ------------------------------------------------------------------
    spa_y, spa_h = 74.0, 18.0
    box(
        ax,
        1.5,
        spa_y,
        58.0,
        spa_h,
        "Analyse spatiale",
        [
            "affectation indépendante des 2 couches (fonctionnelle, commerciale)",
            "hystérésis géométrique + temporelle aux frontières",
            "segments de visite, temps de séjour, revisites, flux, événements",
            "distance parcourue par piste (pixels ; mètres seulement si calibré)",
        ],
        face="#dcfce7",
        edge="#15803d",
        title_size=10.5,
        body_size=8.2,
    )
    box(
        ax,
        63.5,
        spa_y,
        55.0,
        spa_h,
        "Distance étagère (optionnelle)",
        [
            "entrée : shelf_segments_reel.json validé + preuve visuelle",
            "distance mesurée au pied (bottom_center), pas au centre",
            "shelf_distance.parquet, en pixels ; jamais injectée dans M3",
            "aucun chiffre si la géométrie n'est pas validée",
        ],
        face="#fef3c7",
        edge="#b45309",
        title_size=10.5,
        body_size=8.2,
    )

    arrow(ax, (30.0, per_y), (30.0, spa_y + spa_h - 0.4), label="pistes suivies", label_offset=(0.0, 1.0))
    arrow(
        ax,
        (73.0, per_y),
        (82.0, spa_y + spa_h - 0.4),
        label="points de suivi (pied)",
        dashed=True,
        label_offset=(4.0, 1.0),
    )
    # La geometrie contourne la validation et la perception par la droite.
    polyline_arrow(
        ax,
        [(118.5, top_y), (119.4, top_y), (119.4, spa_y + spa_h - 0.4), (118.5, spa_y + spa_h - 0.4)],
    )

    # ------------------------------------------------------------------
    # Fusion M3
    # ------------------------------------------------------------------
    m3_y, m3_h = 46.0, 17.0
    box(
        ax,
        1.5,
        m3_y,
        58.0,
        m3_h,
        "Fusion M3",
        [
            "trois évidences : saturation du dwell, proximité du centre,",
            "effet des revisites",
            "score pondéré + fusion Dempster-Shafer (croyance, plausibilité, conflit)",
            "décision tri-état : engagée / non engagée / indécise + garde u_max",
        ],
        face="#ffedd5",
        edge="#c2410c",
        title_size=10.5,
        body_size=8.2,
    )
    arrow(ax, (30.0, spa_y), (30.0, m3_y + m3_h - 0.4), label="segments + indicateurs", label_offset=(0.0, 1.0))

    # ------------------------------------------------------------------
    # Artefacts du run
    # ------------------------------------------------------------------
    art_y, art_h = 24.0, 15.0
    box(
        ax,
        1.5,
        art_y,
        117.0,
        art_h,
        "Artefacts du run — runs/<run_id>/",
        [
            "manifest.json (source de vérité : entrées, SHA-256 zones/tracker/modèle, statuts, limites)",
            "tracks · segments · zone_metrics · events · visits · engagement · flow_matrix (parquet/csv)",
            "heatmap.npz · overlay.mp4 (H.264 faststart) · shelf_distance.parquet (optionnel)",
        ],
        face="#ede9fe",
        edge="#6d28d9",
        title_size=10.5,
        body_size=8.2,
    )
    arrow(ax, (30.0, m3_y), (30.0, art_y + art_h - 0.4), label="écriture déterministe", label_offset=(0.0, 1.0))
    arrow(
        ax,
        (91.0, spa_y),
        (91.0, art_y + art_h - 0.4),
        label="shelf_distance",
        dashed=True,
        label_offset=(0.0, 1.0),
    )

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------
    dash_y, dash_h = 5.5, 13.0
    box(
        ax,
        1.5,
        dash_y,
        117.0,
        dash_h,
        "Dashboard Streamlit — lecture seule",
        [
            "6 vues : Synthèse · Démonstration vidéo · Zones · Heatmap · Trajectoires · Preuves M3",
            "lit runs/ sans jamais modifier un artefact ; signale un fichier absent au lieu d'inventer un chiffre",
            "cache de lecture du navigateur (MP4 faststart) hors du dossier du run",
        ],
        face="#f3f4f6",
        edge="#374151",
        title_size=10.5,
        body_size=8.2,
    )
    arrow(ax, (60.0, art_y), (60.0, dash_y + dash_h - 0.4), label="lecture seule", label_offset=(0.0, 1.0))

    ax.text(
        60,
        1.0,
        "Traitement offline, sans accès réseau au runtime ; aucune promesse de temps réel.\n"
        "Le point de suivi (centre de boîte) sert aux zones, à la heatmap et aux trajectoires ; "
        "la distance étagère conserve le pied.",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=MUTED,
        style="italic",
        linespacing=1.4,
    )

    fig.tight_layout(pad=0.4)
    png_path = OUT_DIR / "architecture.png"
    svg_path = OUT_DIR / "architecture.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"ecrit : {png_path}")
    print(f"ecrit : {svg_path}")


if __name__ == "__main__":
    main()
