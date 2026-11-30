# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Annotation manuelle des zones (ROI)
# ══════════════════════════════════════════════════════════════════════════════
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import json

from shopsight.shelf_annotation import (
    draw_shelf_line,
    save_shelf_line_annotation,
)


@dataclass
class Zone:
    zone_id: int
    name: str
    polygon: List[Tuple[int, int]]
    color_bgr: Tuple[int, int, int] = (100, 255, 100)
    center: Tuple[float, float] = field(init=False)
    area_px: float = field(init=False)

    def __post_init__(self):
        pts = np.array(self.polygon, dtype=np.float32)
        self.center = tuple(pts.mean(axis=0).tolist())
        self.area_px = float(cv2.contourArea(np.array(self.polygon, dtype=np.int32)))

    def contains_point(self, x: float, y: float) -> bool:
        result = cv2.pointPolygonTest(
            np.array(self.polygon, dtype=np.int32), (float(x), float(y)), measureDist=False)
        return result >= 0

    def distance_to_center(self, x: float, y: float) -> float:
        cx, cy = self.center
        return np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    def to_dict(self) -> dict:
        payload = {"zone_id": self.zone_id, "name": self.name,
                   "polygon": self.polygon, "color_bgr": list(self.color_bgr)}
        return payload

    @classmethod
    def from_dict(cls, d: dict) -> "Zone":
        return cls(zone_id=d["zone_id"], name=d["name"],
                   polygon=[tuple(p) for p in d["polygon"]],
                   color_bgr=tuple(d["color_bgr"]))


class ZoneAnnotator:
    DEFAULT_COLORS = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (255, 100, 255), (100, 255, 255),
    ]

    def __init__(self, frame: np.ndarray, zones_file: str = "zones.json",
                 shelf_line_file: Optional[str] = None,
                 shelf_line_id: Optional[str] = None,
                 shelf_d_ref: Optional[float] = None):
        self.base_frame = frame.copy()
        self.zones_file = zones_file
        self.zones: List[Zone] = []
        self.current_points: List[Tuple[int, int]] = []
        self._color_idx = 0
        # Trait d'étagère : fichier distinct de zones.json (schéma produit figé).
        self.shelf_line_file = shelf_line_file
        self.shelf_line_id = shelf_line_id
        self.shelf_d_ref = shelf_d_ref
        self.shelf_line_payload: Optional[dict] = None
        self.shelf_evidence_file: Optional[str] = None
        self._shelf_points: List[Tuple[int, int]] = []

    def save(self, path: Optional[str] = None):
        path = path or self.zones_file
        with open(path, "w", encoding="utf-8") as f:
            json.dump([z.to_dict() for z in self.zones], f, indent=2, ensure_ascii=False)
        print(f"[ZoneAnnotator] {len(self.zones)} zones sauvegardees -> {path}")

    @staticmethod
    def load(path: str) -> List[Zone]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        zones = [Zone.from_dict(d) for d in data]
        print(f"[ZoneAnnotator] {len(zones)} zones chargees depuis {path}")
        return zones

    def _get_display_frame(self) -> np.ndarray:
        frame = self.base_frame.copy()
        for zone in self.zones:
            overlay = frame.copy()
            pts = np.array(zone.polygon, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], zone.color_bgr)
            cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=zone.color_bgr, thickness=2)
            cx, cy = int(zone.center[0]), int(zone.center[1])
            cv2.putText(frame, zone.name, (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, zone.color_bgr, 2, cv2.LINE_AA)

        if self.current_points:
            color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
            for pt in self.current_points:
                cv2.circle(frame, pt, 6, color, -1)
            if len(self.current_points) > 1:
                cv2.polylines(frame, [np.array(self.current_points, dtype=np.int32)],
                              isClosed=False, color=color, thickness=2)

        # Instructions avec grand texte et fond noir lisible
        lines = [
            f"Zones: {len(self.zones)}  |  Points: {len(self.current_points)}",
            "CLIC GAUCHE=ajouter point   N=valider zone   Z=annuler   Q=terminer",
        ]
        y = 40
        for txt in lines:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            cv2.rectangle(frame, (8, y - th - 8), (8 + tw + 12, y + 8), (0, 0, 0), -1)
            cv2.putText(frame, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (0, 255, 255), 2, cv2.LINE_AA)
            y += th + 22
        return frame

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append((x, y))
            print(f"  Point ajoute : ({x}, {y})  — total : {len(self.current_points)}")

    def _shelf_mouse_callback(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(self._shelf_points) >= 2:
            self._shelf_points = [(x, y)]
            print(f"  Nouveau trait : premiere extremite ({x}, {y})")
        else:
            self._shelf_points.append((x, y))
            print(f"  Extremite {len(self._shelf_points)} : ({x}, {y})")

    def _get_shelf_display_frame(self) -> np.ndarray:
        frame = self.base_frame.copy()
        for zone in self.zones:
            pts = np.array(zone.polygon, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=zone.color_bgr, thickness=1)

        if len(self._shelf_points) == 2:
            frame = draw_shelf_line(frame, self._shelf_points[0], self._shelf_points[1])
        else:
            for pt in self._shelf_points:
                cv2.circle(frame, pt, 7, (0, 0, 255), -1, cv2.LINE_AA)

        lines = [
            f"Trait d'etagere : {len(self._shelf_points)}/2 extremite(s)",
            "CLIC GAUCHE=poser extremite   N=valider   Z=annuler   Q=quitter sans trait",
            "La frame annotee sert de preuve visuelle (fichier *_evidence.png).",
        ]
        y = 40
        for txt in lines:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            cv2.rectangle(frame, (8, y - th - 8), (8 + tw + 12, y + 8), (0, 0, 0), -1)
            cv2.putText(frame, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (0, 255, 255), 2, cv2.LINE_AA)
            y += th + 22
        return frame

    def annotate_shelf_line(self) -> Optional[dict]:
        """Dessine le trait à deux extrémités et sauvegarde géométrie + preuve."""
        win = "Annotateur du trait d'etagere — 2 clics puis N"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        h, w = self.base_frame.shape[:2]
        cv2.resizeWindow(win, min(w, 1200), min(h, 700))
        cv2.setMouseCallback(win, self._shelf_mouse_callback)

        print("\n================================================")
        print("  TRAIT D'ETAGERE")
        print("  Deux clics gauche : poser les extremites du segment")
        print("  N (ou Entree)     : valider et sauvegarder la preuve")
        print("  Z                 : annuler la derniere extremite")
        print("  Q                 : quitter sans enregistrer le trait")
        print("================================================\n")

        while True:
            cv2.imshow(win, self._get_shelf_display_frame())
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("  Trait abandonne : aucune geometrie enregistree.")
                break
            if key == ord('z') and self._shelf_points:
                removed = self._shelf_points.pop()
                print(f"  Extremite {removed} annulee.")
                continue
            if key not in (ord('n'), 13, 10):
                continue
            if len(self._shelf_points) != 2:
                print("  ATTENTION : deux extremites sont requises.")
                continue

            line_id = self.shelf_line_id
            if not line_id:
                line_id = input("\n  >>> Identifiant du trait (Entree = null) : ").strip() or None
            d_ref = self.shelf_d_ref
            if d_ref is None:
                raw = input("  >>> d_ref de reference (Entree = null) : ").strip()
                if raw:
                    try:
                        d_ref = float(raw)
                    except ValueError:
                        print("  d_ref doit etre un nombre ; validation annulee.")
                        continue
            try:
                payload, evidence = save_shelf_line_annotation(
                    self.base_frame,
                    self._shelf_points,
                    self.shelf_line_file,
                    line_id=line_id,
                    d_ref=d_ref,
                )
            except Exception as error:
                print(f"  Geometrie refusee : {error}")
                continue
            self.shelf_line_payload = payload
            self.shelf_evidence_file = str(evidence)
            print(f"  Trait valide -> {self.shelf_line_file}")
            print(f"  Preuve visuelle -> {evidence}")
            break

        cv2.destroyWindow(win)
        return self.shelf_line_payload

    def annotate(self) -> List[Zone]:
        win = "Annotateur de zones — Lis les instructions en haut"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        h, w = self.base_frame.shape[:2]
        cv2.resizeWindow(win, min(w, 1200), min(h, 700))
        cv2.setMouseCallback(win, self._mouse_callback)

        print("\n================================================")
        print("  FENETRE OUVERTE")
        print("  Clic gauche : poser un point")
        print("  N           : valider la zone (min 3 points)")
        print("  Z           : annuler le dernier point")
        print("  Q           : terminer et sauvegarder")
        print("================================================\n")

        while True:
            cv2.imshow(win, self._get_display_frame())
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('z') and self.current_points:
                removed = self.current_points.pop()
                print(f"  Point {removed} annule. Reste : {len(self.current_points)}")
            elif key == ord('n'):
                if len(self.current_points) < 3:
                    print("  ATTENTION : minimum 3 points requis !")
                    continue
                default = f"Zone {len(self.zones) + 1}"
                name = input(f"\n  >>> Nom de la zone [{default}] : ").strip() or default
                color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
                zone = Zone(zone_id=len(self.zones), name=name,
                            polygon=list(self.current_points), color_bgr=color)
                self.zones.append(zone)
                print(f"  Zone '{name}' validee ! ({len(self.current_points)} points)")
                self.current_points = []
                self._color_idx += 1

        cv2.destroyWindow(win)
        self.save()
        if self.shelf_line_file:
            print("\n--- Annotation du trait d'etagere ---")
            self.annotate_shelf_line()
        return self.zones


def draw_zones(frame: np.ndarray, zones: List[Zone],
               alpha: float = 0.25, counts: Optional[Dict[int, int]] = None) -> np.ndarray:
    overlay = frame.copy()
    for zone in zones:
        pts = np.array(zone.polygon, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], zone.color_bgr)
        cv2.polylines(frame, [pts], isClosed=True, color=zone.color_bgr, thickness=2)
        cx, cy = int(zone.center[0]), int(zone.center[1])
        label = zone.name + (f" [{counts[zone.zone_id]}]" if counts and zone.zone_id in counts else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (cx - tw//2 - 4, cy - th - 4), (cx + tw//2 + 4, cy + 4), (0,0,0), -1)
        cv2.putText(frame, label, (cx - tw//2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, zone.color_bgr, 2)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


# ══════════════════════════════════════════════════════════════════════════════
# EXECUTION DIRECTE
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse, sys

    parser = argparse.ArgumentParser(description="Annotation de zones CCTV")
    parser.add_argument("--source", type=str, default=None, help="Chemin video ou '0' webcam")
    parser.add_argument("--output", type=str, default="zones.json", help="Fichier JSON sortie")
    parser.add_argument("--load",   type=str, default=None,         help="Charger zones existantes")
    parser.add_argument("--shelf-line", type=str, default=None,
                        help="JSON du trait d'etagere a dessiner (avec preuve image)")
    args = parser.parse_args()

    # Obtenir la frame
    if args.source is None:
        print("\n[Zone Annotator] Pas de source -> canvas de test")
        print("  Conseil : python core/zone_manager.py --source ta_video.mp4\n")
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        for x in range(0, 1280, 120):
            cv2.line(frame, (x, 0), (x, 720), (70, 70, 70), 1)
        for y in range(0, 720, 100):
            cv2.line(frame, (0, y), (1280, y), (70, 70, 70), 1)
        # Titre et instructions bien lisibles
        cv2.putText(frame, "ZONE ANNOTATOR - Canvas de test",
                    (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 255), 3, cv2.LINE_AA)
        lignes = [
            "1. Clique sur la fenetre pour poser des points",
            "2. Pose au moins 3 points pour former un polygone",
            "3. Appuie N -> tape le nom dans le terminal -> Entree",
            "4. Repete pour chaque zone du magasin",
            "5. Appuie Q pour terminer et sauvegarder",
            "",
            "Avec ta video : python core/zone_manager.py --source video.mp4",
        ]
        for i, ligne in enumerate(lignes):
            col = (0, 255, 150) if "python" in ligne else (200, 200, 200)
            cv2.putText(frame, ligne, (60, 160 + i * 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
    else:
        src = 0 if args.source == "0" else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[ERREUR] Impossible d'ouvrir : {args.source}")
            sys.exit(1)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("[ERREUR] Impossible de lire la premiere frame.")
            sys.exit(1)
        h, w = frame.shape[:2]
        print(f"[Zone Annotator] Video : {args.source}  ({w}x{h})")

    # Mode chargement
    if args.load:
        zones = ZoneAnnotator.load(args.load)
        preview = draw_zones(frame.copy(), zones)
        win = "Zones chargees - Q pour fermer"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1100, 650)
        cv2.imshow(win, preview)
        for z in zones:
            print(f"  [{z.zone_id}] {z.name}  aire={z.area_px:.0f}px2")
        while cv2.waitKey(0) & 0xFF != ord('q'):
            pass
        cv2.destroyAllWindows()
        sys.exit(0)

    # Annotation
    annotator = ZoneAnnotator(frame, zones_file=args.output,
                              shelf_line_file=args.shelf_line)
    zones = annotator.annotate()

    # Résumé
    print("\n================================================")
    print(f"  {len(zones)} zone(s) enregistree(s) -> {args.output}")
    print("================================================")
    for z in zones:
        print(f"  [{z.zone_id}] {z.name}  centre=({z.center[0]:.0f},{z.center[1]:.0f})  aire={z.area_px:.0f}px2")
    if annotator.shelf_line_payload:
        print(f"  Trait d'etagere -> {args.shelf_line}")
        print(f"  Preuve visuelle -> {annotator.shelf_evidence_file}")

    if zones:
        preview = draw_zones(frame.copy(), zones)
        win = "Resultat final - Q pour fermer"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1100, 650)
        cv2.imshow(win, preview)
        print("\nPrevisualisation finale ouverte. Appuie sur Q pour fermer.")
        while cv2.waitKey(0) & 0xFF != ord('q'):
            pass
        cv2.destroyAllWindows()

    print(f"\nProchaine etape :")
    print(f"  python main.py --source ta_video.mp4 --zones {args.output}\n")
