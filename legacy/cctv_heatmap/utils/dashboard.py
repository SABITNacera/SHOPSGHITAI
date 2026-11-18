# ══════════════════════════════════════════════════════════════════════════════
# Dashboard — Fenêtre séparée de la vidéo  [PALETTE VIVIDE v2]
# ══════════════════════════════════════════════════════════════════════════════

import cv2
import numpy as np
from typing import Dict, List, Optional
from core.zone_manager import Zone
from core.metrics_DST import TrackMetrics, EngagementScore

# ── Palette de couleurs (BGR) ──────────────────────────────────────────────────
#   Fond très sombre, accents néon bien lisibles
C_WHITE     = (255, 255, 255)
C_BLACK     = (0,   0,   0)

# Néons principaux
C_GREEN     = (106, 255,  0)    # Vert vif  – compteurs / zones OK
C_CYAN      = (255, 229,  0)    # Cyan électrique – valeurs uniques
C_YELLOW    = (0,   224, 255)   # Jaune ambre – titres de section
C_ORANGE    = (0,   140, 255)   # Orange – alertes douces
C_RED       = (68,  68,  255)   # Rouge néon – alertes fortes
C_PURPLE    = (220,  80, 200)   # Violet – accents décoratifs

# Neutres
C_GRAY      = (160, 160, 180)   # Texte secondaire
C_DARK_GRAY = (80,  80,  100)   # Texte tertiaire
C_WHITE_DIM = (210, 210, 220)   # Texte principal

# Fonds & bordures
C_BG        = (12,  12,  18)    # Fond général (quasi-noir bleuté)
C_PANEL     = (22,  22,  32)    # Fond des cartes
C_PANEL_ALT = (18,  18,  28)    # Fond alternatif (sections)
C_BORDER    = (45,  45,  75)    # Bordures fines
C_BORDER_LT = (65,  65, 105)    # Bordures plus visibles (highlight)

# Engagement : high / medium / low
ENGAGEMENT_COLORS = {
    "high":   (106, 255,  0),   # Vert vif
    "medium": (0,   140, 255),  # Orange
    "low":    (100, 100, 120),  # Gris bleuté
}

# Couleurs heatmap (dégradé bleu → rouge, dans l'ordre "chaud")
HEATMAP_COLORS = [
    (255,   0,   0),   # Bleu froid
    (255, 128,   0),   # Bleu-cyan
    (0,   255, 128),   # Vert-cyan
    (0,   255,   0),   # Vert
    (0,   200, 255),   # Jaune-vert
    (0,   0,   255),   # Rouge chaud
]


# ── Primitives de dessin ───────────────────────────────────────────────────────

def _rect(img, x1, y1, x2, y2, color, alpha=1.0, radius=0):
    """Rectangle plein, avec transparence optionnelle et coins arrondis."""
    if alpha < 1.0:
        ov = img.copy()
        if radius > 0:
            _rounded_rect_filled(ov, x1, y1, x2, y2, color, radius)
        else:
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
    else:
        if radius > 0:
            _rounded_rect_filled(img, x1, y1, x2, y2, color, radius)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)


def _rounded_rect_filled(img, x1, y1, x2, y2, color, r):
    r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r),
                   (x1 + r, y2 - r), (x2 - r, y2 - r)]:
        cv2.circle(img, (cx, cy), r, color, -1)


def _border(img, x1, y1, x2, y2, color=C_BORDER, thickness=1, radius=0):
    """Bordure rectangulaire (ou arrondie)."""
    if radius > 0:
        r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        for cx, cy, a1, a2 in [
            (x1 + r, y1 + r, 180, 270),
            (x2 - r, y1 + r, 270, 360),
            (x1 + r, y2 - r, 90,  180),
            (x2 - r, y2 - r, 0,   90),
        ]:
            cv2.ellipse(img, (cx, cy), (r, r), 0, a1, a2, color, thickness)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def _text(img, txt, x, y, scale=0.55, color=C_WHITE_DIM, bold=False):
    th = 2 if bold else 1
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, th, cv2.LINE_AA)


def _text_size(txt, scale=0.55, bold=False):
    th = 2 if bold else 1
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    return w, h


def _separator(img, x1, x2, y, color=C_BORDER):
    cv2.line(img, (x1, y), (x2, y), color, 1)


def _glow_bar(img, x1, y1, x2, y2, color, fill_ratio):
    """Barre de progression avec effet de luminosité sur le remplissage."""
    _rect(img, x1, y1, x2, y2, (30, 30, 45))          # fond sombre
    bar_w = x2 - x1
    fill = max(0, int(bar_w * fill_ratio))
    if fill > 0:
        _rect(img, x1, y1, x1 + fill, y2, color)
        # Surbrillance sur la moitié haute
        bright = tuple(min(255, int(c * 1.4)) for c in color)
        _rect(img, x1, y1, x1 + fill, y1 + max(1, (y2 - y1) // 2),
              bright, alpha=0.45)
    _border(img, x1, y1, x2, y2, C_BORDER)


# ══════════════════════════════════════════════════════════════════════════════

class DashboardWindow:
    """
    Dashboard affiché dans une fenêtre SÉPARÉE de la vidéo.
    Palette vivide v2 : fond quasi-noir bleuté + accents néon.
    Dimensions : 420 × 820 pixels (redimensionnable).
    """

    W        = 420
    H        = 820
    PAD      = 16
    WIN_NAME = "Dashboard ShopSight AI"

    def __init__(self, zones: List[Zone]):
        self.zones   = zones
        self._canvas = np.full((self.H, self.W, 3), C_BG[0], dtype=np.uint8)
        cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN_NAME, self.W, self.H)

    # ── Mise à jour principale ─────────────────────────────────────────────────

    def update(self,
               total_customers: int,
               unique_customers: int,
               zone_counts: Dict[str, int],          # ← clés = zone.name (str)
               zone_dwell_avgs: Dict[str, float],    # ← clés = zone.name (str)
               engagement_scores: Dict[int, EngagementScore],
               fps: float = 0.0,
               lost_tracks: int = 0,
               employee_zone_counts: Dict[str, int] | None = None,
               employee_engagement_scores: Dict[int, EngagementScore] | None = None):
        img = np.full((self.H, self.W, 3), C_BG, dtype=np.uint8)

        y = self._header(img, fps)
        y = self._section_global(img, y, total_customers, unique_customers, lost_tracks)
        y = self._section_employees(
            img, y, employee_zone_counts or {}, employee_engagement_scores or {}
        )
        y = self._section_zones(img, y, zone_counts, zone_dwell_avgs)
        y = self._section_engagement(img, y, engagement_scores)
        y = self._section_legend(img, y)

        self._canvas = img
        cv2.imshow(self.WIN_NAME, img)
        cv2.waitKey(1)

    # ── En-tête ───────────────────────────────────────────────────────────────

    def _header(self, img, fps):
        W = self.W
        # Bande titre avec léger dégradé simulé
        _rect(img, 0, 0, W, 54, (20, 20, 30))
        # Trait décoratif gauche
        cv2.line(img, (0, 0), (0, 54), C_CYAN, 4)

        _text(img, "ShopSight AI", 12, 24, scale=0.75, color=C_CYAN, bold=True)
        _text(img, "Customer Behavior Dashboard", 12, 42, scale=0.44, color=C_DARK_GRAY)

        # Badge FPS
        fps_txt = f"FPS {fps:.1f}"
        tw, _ = _text_size(fps_txt, 0.44)
        bx1, bx2 = W - tw - 28, W - 8
        _rect(img, bx1, 16, bx2, 38, C_PANEL, radius=4)
        _border(img, bx1, 16, bx2, 38, C_BORDER_LT, radius=4)
        # Point d'état (vert = OK)
        cv2.circle(img, (bx1 + 10, 27), 4, C_GREEN, -1)
        _text(img, fps_txt, bx1 + 18, 33, scale=0.44, color=C_GREEN)

        _separator(img, 0, W, 54, C_BORDER)
        return 64

    # ── Compteurs globaux ──────────────────────────────────────────────────────

    def _section_global(self, img, y, total, unique, lost):
        W, PAD = self.W, self.PAD
        self._section_label(img, y, "COMPTEURS")
        y += 16

        card_w = (W - PAD * 2 - 10) // 2
        card_h = 76
        configs = [
            ("Dans le magasin", str(total),  C_GREEN,  PAD),
            ("Clients uniques",  str(unique), C_CYAN,   PAD + card_w + 10),
        ]
        for label, val, col, cx in configs:
            _rect(img, cx, y, cx + card_w, y + card_h, C_PANEL, radius=6)
            _border(img, cx, y, cx + card_w, y + card_h, col, radius=6)
            # Valeur centrale
            tw, _ = _text_size(val, scale=1.55, bold=True)
            _text(img, val, cx + (card_w - tw) // 2, y + 50,
                  scale=1.55, color=col, bold=True)
            # Label en bas
            tw2, _ = _text_size(label, scale=0.40)
            _text(img, label, cx + (card_w - tw2) // 2, y + 68,
                  scale=0.40, color=C_DARK_GRAY)

        y += card_h + 10

        # Pistes perdues
        lost_col = C_ORANGE if lost > 0 else C_DARK_GRAY
        icon = "!" if lost > 0 else "."
        _text(img, f"{icon} Pistes en attente Re-ID : {lost}", PAD, y,
              scale=0.46, color=lost_col)
        y += 18
        _separator(img, PAD, W - PAD, y)
        return y + 12

    # ── Personnel (jamais inclus dans les compteurs clients) ──────────────────

    def _section_employees(self, img, y, zone_counts, scores) -> int:
        W, PAD = self.W, self.PAD
        zone_names = [
            zone.name for zone in self.zones
            if getattr(zone, "employee_zone", False)
        ]
        if not zone_names and not scores:
            return y

        self._section_label(img, y, "EMPLOYES (hors clients)")
        y += 16

        card_h = 38
        _rect(img, PAD, y, W - PAD, y + card_h, C_PANEL, radius=6)
        _border(img, PAD, y, W - PAD, y + card_h, C_PURPLE, radius=6)

        usable = [score for score in scores.values() if score is not None]
        n_tracks = len({score.track_id for score in usable}) if usable else sum(zone_counts.values())
        mean_score = (
            sum(score.final_score for score in usable) / len(usable) if usable else None
        )
        _text(img, "Pistes", PAD + 10, y + 15, scale=0.40, color=C_DARK_GRAY)
        _text(img, str(n_tracks), PAD + 10, y + 32, scale=0.70, color=C_PURPLE, bold=True)
        _text(img, "Engagement moyen", PAD + 110, y + 15, scale=0.40, color=C_DARK_GRAY)
        score_text = f"{mean_score:.3f}" if mean_score is not None else "n/d"
        _text(img, score_text, PAD + 110, y + 32, scale=0.70, color=C_PURPLE, bold=True)
        y += card_h + 6

        for name in zone_names or sorted(zone_counts):
            count = zone_counts.get(name, 0)
            _text(img, f"  {name} : {count} employe(s)", PAD, y,
                  scale=0.40, color=C_GRAY)
            y += 15

        _separator(img, PAD, W - PAD, y)
        return y + 12

    # ── Zones ─────────────────────────────────────────────────────────────────

    def _section_zones(self, img, y, counts, dwell_avgs) -> int:
        W, PAD = self.W, self.PAD
        self._section_label(img, y, "ZONES")
        y += 18

        if not self.zones:
            _text(img, "Aucune zone definie", PAD, y, 0.44, color=C_GRAY)
            return y + 20

        # ▼▼▼ Clés = nom de la zone (str) ▼▼▼
        max_count = max((counts.get(z.name, 0) for z in self.zones), default=1) or 1

        for zone in self.zones:
            # On utilise zone.name (str) comme clé
            count = counts.get(zone.name, 0)
            dwell = dwell_avgs.get(zone.name, 0.0)
            col   = zone.color_bgr

            # Pastille couleur de zone
            cv2.rectangle(img, (PAD, y - 10), (PAD + 10, y + 2), col, -1)
            name_short = zone.name[:22] + ("..." if len(zone.name) > 22 else "")
            _text(img, name_short, PAD + 16, y, scale=0.50, color=C_WHITE_DIM)

            # Compteur à droite
            cnt_txt = f"{count} pers."
            tw, _ = _text_size(cnt_txt, 0.50, bold=True)
            cnt_col = col if count > 0 else C_DARK_GRAY
            _text(img, cnt_txt, W - PAD - tw, y, scale=0.50, color=cnt_col, bold=True)
            y += 16

            # Barre avec effet lumineux
            _glow_bar(img, PAD, y, W - PAD, y + 7, col,
                      count / max_count if max_count > 0 else 0)
            y += 11

            # Dwell time
            _text(img, f"  Dwell moy : {dwell:.0f}s", PAD, y,
                  scale=0.40, color=C_DARK_GRAY)
            y += 18

        _separator(img, PAD, W - PAD, y)
        return y + 12

    # ── Engagement ────────────────────────────────────────────────────────────

    def _section_engagement(self, img, y, scores):
        W, PAD = self.W, self.PAD
        self._section_label(img, y, "ENGAGEMENT  (top 6)")
        y += 8

        # Légende niveaux sur une ligne
        offsets = {"high": 0, "medium": 90, "low": 190}
        for level, col in ENGAGEMENT_COLORS.items():
            _text(img, f"* {level}", PAD + offsets[level], y + 12,
                  scale=0.38, color=col)
        y += 24

        if not scores:
            _text(img, "En attente de detections...", PAD, y,
                  scale=0.46, color=C_DARK_GRAY)
            return y + 20

        sorted_scores = sorted(scores.values(),
                               key=lambda s: s.final_score, reverse=True)

        for score in sorted_scores[:6]:
            col = ENGAGEMENT_COLORS.get(score.level, C_DARK_GRAY)

            # Fond de ligne alterné
            _rect(img, PAD, y - 12, W - PAD, y + 18, C_PANEL_ALT, alpha=0.5, radius=4)

            # ID + score + niveau
            id_txt  = f"ID {score.track_id:>3}"
            val_txt = f"{score.final_score:.2f}"
            _text(img, id_txt,  PAD + 4,   y, scale=0.48, color=C_WHITE_DIM)
            _text(img, val_txt, PAD + 62,  y, scale=0.50, color=col, bold=True)
            _text(img, score.level, PAD + 108, y, scale=0.40, color=col)

            # Barre de score néon
            bar_x = PAD + 175
            bar_w = W - bar_x - PAD
            _glow_bar(img, bar_x, y - 10, bar_x + bar_w, y + 2,
                      col, score.final_score)

            # Composantes T / D_inv / I / V  (noms exacts de EngagementScore)
            """comp = (f"T={score.T:.2f}  "
                    f"D={score.D_inv:.2f}  "
                    f"I={score.I:.2f}  "
                    f"V={score.V:.2f}")"""
            
            comp = (f"m(E)={score.m_E:.3f}  "
                    f"m(¬E)={score.m_nE:.3f}  "
                    f"m(Θ)={score.m_Th:.3f}  "
                    f"conf={score.confidence:.2f}")

            _text(img, comp, PAD + 4, y + 16, scale=0.36, color=(80, 80, 110))
            y += 36

        _separator(img, PAD, W - PAD, y)
        return y + 12

    # ── Légende heatmap ────────────────────────────────────────────────────────

    def _section_legend(self, img, y):
        W, PAD = self.W, self.PAD
        if y > self.H - 60:
            return y

        self._section_label(img, y, "ECHELLE HEATMAP")
        y += 14

        bar_w = W - PAD * 2
        seg   = bar_w // len(HEATMAP_COLORS)
        for i, c in enumerate(HEATMAP_COLORS):
            x0 = PAD + i * seg
            x1 = x0 + seg + (1 if i == len(HEATMAP_COLORS) - 1 else 0)
            _rect(img, x0, y, x1, y + 16, c)
        _border(img, PAD, y, PAD + bar_w, y + 16, C_BORDER)
        y += 20

        _text(img, "Faible", PAD, y, scale=0.40, color=C_GRAY)
        tw, _ = _text_size("Eleve", 0.40)
        _text(img, "Eleve", W - PAD - tw, y, scale=0.40, color=C_RED)

        return y + 20

    # ── Utilitaire : titre de section ──────────────────────────────────────────

    def _section_label(self, img, y, label: str):
        PAD = self.PAD
        _text(img, label, PAD, y, scale=0.48, color=C_YELLOW, bold=True)
        # Petite barre décorative sous le titre
        tw, _ = _text_size(label, 0.48, bold=True)
        cv2.line(img, (PAD, y + 4), (PAD + tw, y + 4), C_YELLOW, 1)

    # ── Fermeture ──────────────────────────────────────────────────────────────

    def close(self):
        cv2.destroyWindow(self.WIN_NAME)
