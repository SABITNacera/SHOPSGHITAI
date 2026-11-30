# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Configuration du magasin : zones + trait d'étagère (même écran)
# ══════════════════════════════════════════════════════════════════════════════
import cv2
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import json

from shopsight.geometry import GeometryValidationError
from shopsight.shelf_annotation import (
    ENDPOINT_RADIUS_PX,
    ShelfLineDraft,
    delete_shelf_line_annotation,
    draw_shelf_line,
    nearest_point_index,
    save_shelf_line_annotation,
)
from shopsight.shelf_segment_annotation import (
    evidence_path_for_segment_set,
    build_segment_entry,
    confirm_segment,
    draw_segments,
    load_segment_payload,
    save_segment_set,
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
        self.refresh()

    def refresh(self) -> None:
        """Recalcule centroïde et aire après un déplacement de sommet."""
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
    """Écran unique : polygone, ligne d'étagère et sélection sur la même image."""

    DEFAULT_COLORS = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (255, 100, 255), (100, 255, 255),
    ]
    TOOL_KEYS = {"1": "polygon", "2": "shelf", "3": "select"}
    DELETE_KEYS = (8, 127, ord('d'))
    # Barre d'outils cliquable : alternative au clavier quand OpenCV n'a pas le focus.
    HUD_ACTIONS = [
        ("1 POLY", "tool:polygon"),
        ("2 SEG", "tool:shelf"),
        ("3 SEL", "tool:select"),
        ("N ADD", "validate"),
        ("C OK", "confirm"),
        ("DEL", "delete"),
        ("H AIDE", "hud"),
        ("Q FIN", "quit"),
    ]

    def __init__(self, frame: np.ndarray, zones_file: str = "zones.json",
                 shelf_line_file: Optional[str] = None,
                 shelf_line_id: Optional[str] = None,
                 shelf_d_ref: Optional[float] = None,
                 shelf_segments_file: Optional[str] = None,
                 source_image: Optional[str] = None):
        self.base_frame = frame.copy()
        self.zones_file = zones_file
        self.zones: List[Zone] = []
        self.current_points: List[Tuple[int, int]] = []
        self._color_idx = 0
        # Fichier distinct de zones.json (schéma produit figé, extra="forbid").
        self.shelf_line_file = shelf_line_file or str(
            Path(zones_file).with_name("shelf_line.json")
        )
        self.shelf_line_id = shelf_line_id
        self.shelf_d_ref = shelf_d_ref
        self.shelf_line_payload: Optional[dict] = None
        self.shelf_evidence_file: Optional[str] = None
        self.draft = ShelfLineDraft()
        self.tool = "polygon"
        self._drag_target: Optional[tuple] = None
        self._selected_zone: Optional[int] = None
        self._shelf_dirty = False

        # ── Mode multi-segments (fichier distinct de zones.json) ──
        self.shelf_segments_file = shelf_segments_file
        self.source_image = source_image
        self.segment_payload: List[dict] = []
        self.segment_draft: List[Tuple[float, float]] = []
        self._active_segment_id: Optional[str] = None
        self._segment_dirty = False
        self._zones_readonly = False
        self._preload_path: Optional[str] = None
        self._show_hud = True
        self._hud_hotspots: List[Tuple[int, int, int, int, str]] = []
        self._quit_requested = False
        if self._multi_mode and Path(self.shelf_segments_file).is_file():
            self.segment_payload = load_segment_payload(self.shelf_segments_file)

    @property
    def _multi_mode(self) -> bool:
        """Vrai quand l'outil de segments remplace le trait unique historique."""
        return self.shelf_segments_file is not None

    @property
    def shelf_points(self) -> list[tuple[float, float]]:
        return self.draft.points

    def _selected_zone_label(self) -> str:
        if self._selected_zone is None or not (0 <= self._selected_zone < len(self.zones)):
            return "(aucune)"
        zone = self.zones[self._selected_zone]
        return f"{zone.name} [commercial/{zone.zone_id}]"

    def _persist_segments(self) -> None:
        """Écrit la preuve visuelle commune puis la configuration des segments."""
        if not self._multi_mode:
            return
        evidence_frame = self._get_composed_frame(show_draft=False, include_segments=False)
        save_segment_set(
            self.shelf_segments_file,
            evidence_frame,
            self.segment_payload,
            source_image=self.source_image,
        )
        self._segment_dirty = False

    def save(self, path: Optional[str] = None):
        path = path or self.zones_file
        with open(path, "w", encoding="utf-8") as f:
            json.dump([z.to_dict() for z in self.zones], f, indent=2, ensure_ascii=False)
        print(f"[ZoneAnnotator] {len(self.zones)} zones sauvegardees -> {path}")

    @staticmethod
    def load(path: str) -> List[Zone]:
        """Charge un JSON de zones legacy (liste) ou v2 (objet ``{"zones": []}``)."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("zones", []) if isinstance(data, dict) else data
        zones = [Zone.from_dict(d) for d in entries]
        print(f"[ZoneAnnotator] {len(zones)} zones chargees depuis {path}")
        return zones

    def preload_zones(self, path: str) -> None:
        """Charge des zones existantes dans l'écran d'annotation interactif.

        Les zones préchargées sont référentielles : ``annotate()`` ne les
        réécrira pas, afin de ne pas écraser un ``zones.json`` v2 avec une
        liste legacy ni modifier des polygones déjà validés.
        """
        self.zones = self.load(path)
        self._color_idx = len(self.zones)
        self._zones_readonly = True
        self._preload_path = path

    def _save_zones_if_writable(self) -> None:
        """Évite d'écraser un zones.json préchargé à la fermeture de l'écran."""
        if self._zones_readonly:
            print(f"  Zones préchargées conservées telles quelles : {self._preload_path}")
            return
        self.save()

    def _dispatch_hud_action(self, action: str) -> None:
        """Exécute une action du clavier OU de la barre cliquable."""
        if action.startswith("tool:"):
            self.tool = action.split(":", 1)[1]
            self._drag_target = None
            print(f"  Outil actif : {self.tool}")
        elif action == "validate":
            if self.tool == "polygon":
                self._validate_zone()
            elif self.tool == "shelf" and self._multi_mode:
                self.add_segment()
            elif self.tool == "shelf":
                self.validate_shelf_line()
            else:
                print("  Selection : deplacer un element, puis passer en outil Polygone ou Ligne.")
        elif action == "confirm":
            if self._multi_mode:
                self.confirm_active_segment()
            else:
                print("  Confirmation visuelle disponible seulement en mode segments.")
        elif action == "delete":
            if not self._multi_mode:
                print("  Suppression disponible seulement en mode segments.")
            elif not self.delete_active_segment():
                print("  Aucun segment actif : sélectionne-le avec 3 SEL puis clic près d'une extrémité.")
        elif action == "hud":
            self._show_hud = not self._show_hud
            print(f"  Aide {'affichee' if self._show_hud else 'masquee'} (touche H).")
        elif action == "quit":
            self._quit_requested = True

    # ── Dessin ────────────────────────────────────────────────────────────────
    def _get_composed_frame(
        self, *, show_draft: bool = True, include_segments: bool = True
    ) -> np.ndarray:
        """Zones + trait sur l'image, sans la barre d'outils (utile pour la preuve)."""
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

        if self._multi_mode and include_segments:
            frame = draw_segments(
                frame,
                self.segment_payload,
                self.segment_draft if show_draft else None,
                active_id=self._active_segment_id,
            )

        if show_draft:
            if len(self.draft.points) == 2:
                frame = draw_shelf_line(frame, self.draft.points[0], self.draft.points[1])
            else:
                for pt in self.draft.points:
                    cv2.circle(frame, (int(round(pt[0])), int(round(pt[1]))),
                               7, (0, 0, 255), -1, cv2.LINE_AA)
            color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
            for pt in self.current_points:
                cv2.circle(frame, pt, 6, color, -1)
            if len(self.current_points) > 1:
                cv2.polylines(frame, [np.array(self.current_points, dtype=np.int32)],
                              isClosed=False, color=color, thickness=2)
            if self._selected_zone is not None and 0 <= self._selected_zone < len(self.zones):
                for pt in self.zones[self._selected_zone].polygon:
                    cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        return frame

    def _status_lines(self) -> list[str]:
        h, w = self.base_frame.shape[:2]
        tool_label = {"polygon": "POLYGONE", "shelf": "LIGNE D'ETAGERE",
                      "select": "SELECTION"}[self.tool]
        if self._multi_mode:
            published = sum(
                1 for entry in self.segment_payload
                if entry.get("geometry_valid") and entry.get("visual_confirmed")
            )
            status = (
                f"ZONE : {self._selected_zone_label()}  |  segments : "
                f"{len(self.segment_payload)} (publiables : {published})"
            )
            if self._segment_dirty:
                status += "  |  MODIFIE"
            hint = {
                "polygon": "clic=ajouter sommet  N=valider zone  Z=annuler",
                "shelf": "2 clics=segment dans la zone  N=ajouter  Z=annuler",
                "select": "clic=zone/segment  glisser=extremite  C=confirmer  SUPPR=effacer",
            }[self.tool]
            return [
                f"OUTILS  [1] Polygone   [2] Segments rayonnage   [3] Selection"
                f"   |   ACTIF : {tool_label}",
                f"{status}  |  actif : {self._active_segment_id or '-'}",
                f"{hint}   |   H=aide   Q=terminer",
            ]
        valid, reason = self.draft.validity(width=w, height=h)
        if self.shelf_line_payload and self._shelf_dirty:
            shelf_status = "TRAIT MODIFIE — revalidez avec N"
        elif self.shelf_line_payload:
            shelf_status = "TRAIT VALIDE ET SAUVEGARDE"
        elif valid:
            shelf_status = "TRAIT PRET — N pour enregistrer"
        else:
            shelf_status = f"TRAIT : {reason}"
        hint = {
            "polygon": "clic=ajouter sommet  N=valider zone  Z=annuler",
            "shelf": "2 clics=extremites  glisser=deplacer  N=valider  SUPPR=effacer",
            "select": "glisser=deplacer extremite/sommet  SUPPR=effacer le trait",
        }[self.tool]
        return [
            f"OUTILS  [1] Polygone   [2] Ligne d'etagere   [3] Selection   |   ACTIF : {tool_label}",
            f"Zones : {len(self.zones)}  |  {hint}",
            f"{shelf_status}   |   H=aide   Q=terminer",
        ]

    def _get_display_frame(self) -> np.ndarray:
        """Image annotée avec barre cliquable ; la touche H permet de la masquer."""
        frame = self._get_composed_frame()
        h, w = self.base_frame.shape[:2]
        self._hud_hotspots = []
        if not self._show_hud:
            # Bouton minimal toujours présent pour réafficher la barre sans clavier.
            cv2.rectangle(frame, (w - 34, 6), (w - 6, 34), (60, 60, 60), -1)
            cv2.putText(frame, "?", (w - 27, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2, cv2.LINE_AA)
            self._hud_hotspots.append((w - 34, 6, w - 6, 34, "hud"))
            return frame

        slot = max(58, (w - 12) // len(self.HUD_ACTIONS))
        for index, (label, action) in enumerate(self.HUD_ACTIONS):
            x0 = 6 + index * slot
            x1 = x0 + slot - 4
            color = (0, 110, 0) if action == f"tool:{self.tool}" else (45, 45, 45)
            cv2.rectangle(frame, (x0, 6), (x1, 34), color, -1)
            cv2.rectangle(frame, (x0, 6), (x1, 34), (210, 210, 210), 1)
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(frame, label, (x0 + (slot - 4 - tw) // 2, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            self._hud_hotspots.append((x0, 6, x1, 34, action))

        y = 52
        for txt in self._status_lines():
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(frame, (8, y - th - 8), (8 + tw + 12, y + 8), (0, 0, 0), -1)
            cv2.putText(frame, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0, 255, 255), 2, cv2.LINE_AA)
            y += th + 20
        return frame

    # ── Souris ────────────────────────────────────────────────────────────────
    def _find_selectable(self, x: float, y: float) -> Optional[tuple]:
        h, w = self.base_frame.shape[:2]
        if self._multi_mode:
            for entry in self.segment_payload:
                if any(entry.get(name) is None for name in ("x1", "y1", "x2", "y2")):
                    continue
                first = (float(entry["x1"]) * w, float(entry["y1"]) * h)
                second = (float(entry["x2"]) * w, float(entry["y2"]) * h)
                if math.hypot(first[0] - x, first[1] - y) <= ENDPOINT_RADIUS_PX:
                    return ("segment", entry["segment_id"], 0)
                if math.hypot(second[0] - x, second[1] - y) <= ENDPOINT_RADIUS_PX:
                    return ("segment", entry["segment_id"], 2)
            for zone_index, zone in enumerate(self.zones):
                if zone.contains_point(x, y):
                    return ("zone", zone_index, None)
            return None
        index = nearest_point_index(self.draft.points, x, y, radius=ENDPOINT_RADIUS_PX)
        if index is not None:
            return ("shelf", index)
        for zone_index, zone in enumerate(self.zones):
            vertex = nearest_point_index(zone.polygon, x, y, radius=ENDPOINT_RADIUS_PX)
            if vertex is not None:
                return ("zone", zone_index, vertex)
        return None

    def _apply_drag(self, x: float, y: float) -> None:
        if not self._drag_target:
            return
        h, w = self.base_frame.shape[:2]
        clamped_x = min(max(float(x), 0.0), float(w))
        clamped_y = min(max(float(y), 0.0), float(h))
        if self._drag_target[0] == "segment":
            _, segment_id, index = self._drag_target
            for entry in self.segment_payload:
                if entry.get("segment_id") != segment_id:
                    continue
                prefix = "1" if index == 0 else "2"
                entry[f"x{prefix}"] = round(min(max(clamped_x / w, 0.0), 1.0), 6)
                entry[f"y{prefix}"] = round(min(max(clamped_y / h, 0.0), 1.0), 6)
                # Toute modification géométrique invalide la confirmation visuelle.
                entry["visual_confirmed"] = False
                entry["visual_confirmation_note"] = None
                self._active_segment_id = segment_id
                self._segment_dirty = True
            return
        if self._drag_target[0] == "shelf":
            self.draft.move_endpoint(self._drag_target[1], clamped_x, clamped_y,
                                     width=w, height=h)
            if self.shelf_line_payload:
                self._shelf_dirty = True
        elif self._drag_target[0] == "zone":
            _, zone_index, vertex_index = self._drag_target
            zone = self.zones[zone_index]
            zone.polygon[vertex_index] = (int(round(clamped_x)), int(round(clamped_y)))
            zone.refresh()

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            if self._drag_target is not None and flags & cv2.EVENT_FLAG_LBUTTON:
                self._apply_drag(float(x), float(y))
            return
        if event == cv2.EVENT_LBUTTONUP:
            self._drag_target = None
            if self._multi_mode and self._segment_dirty:
                self._persist_segments()
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # La barre d'outils cliquable consomme le clic : aucun point n'est ajouté.
        for x0, y0, x1, y1, action in self._hud_hotspots:
            if x0 <= x <= x1 and y0 <= y <= y1:
                self._dispatch_hud_action(action)
                return

        if self.tool == "select":
            self._drag_target = self._find_selectable(float(x), float(y))
            if self._drag_target and self._drag_target[0] == "zone":
                self._selected_zone = self._drag_target[1]
            elif self._multi_mode and self._drag_target and self._drag_target[0] == "segment":
                self._active_segment_id = self._drag_target[1]
            elif self._drag_target is None:
                self._selected_zone = None
                self._active_segment_id = None
            return

        if self.tool == "shelf" and self._multi_mode:
            if len(self.segment_draft) >= 2:
                self.segment_draft = [(float(x), float(y))]
            else:
                self.segment_draft.append((float(x), float(y)))
            print(f"  Extremite segment {len(self.segment_draft)}/2 : ({x}, {y})")
            return

        if self.tool == "shelf":
            index = nearest_point_index(self.draft.points, float(x), float(y))
            if index is not None:
                self._drag_target = ("shelf", index)
                return
            self.draft.place(float(x), float(y))
            if self.shelf_line_payload:
                self._shelf_dirty = True
            print(f"  Extremite {len(self.draft.points)} : ({x}, {y})")
            return

        self.current_points.append((int(x), int(y)))
        print(f"  Point ajoute : ({x}, {y})  — total : {len(self.current_points)}")

    # ── Actions clavier ───────────────────────────────────────────────────────
    def _validate_zone(self) -> None:
        if len(self.current_points) < 3:
            print("  ATTENTION : minimum 3 points requis !")
            return
        default = f"Zone {len(self.zones) + 1}"
        name = input(f"\n  >>> Nom de la zone [{default}] : ").strip() or default
        color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
        zone = Zone(zone_id=len(self.zones), name=name,
                    polygon=list(self.current_points), color_bgr=color)
        self.zones.append(zone)
        print(f"  Zone '{name}' validee ! ({len(self.current_points)} points)")
        self.current_points = []
        self._color_idx += 1

    def validate_shelf_line(self) -> None:
        """Enregistre le trait dessiné avec une image de preuve complète."""
        h, w = self.base_frame.shape[:2]
        valid, reason = self.draft.validity(width=w, height=h)
        if not valid:
            print(f"  ATTENTION : trait non valide ({reason}).")
            return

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
                    return

        evidence_frame = self._get_composed_frame(show_draft=False)
        try:
            payload, evidence = save_shelf_line_annotation(
                evidence_frame,
                self.draft.points,
                self.shelf_line_file,
                line_id=line_id,
                d_ref=d_ref,
            )
        except Exception as error:
            print(f"  Geometrie refusee : {error}")
            return
        self.shelf_line_payload = payload
        self.shelf_evidence_file = str(evidence)
        self._shelf_dirty = False
        print(f"  Trait valide -> {self.shelf_line_file}")
        print(f"  Preuve visuelle -> {evidence}")

    def delete_shelf_line(self) -> None:
        """Supprime le trait affiché, le JSON validé et sa preuve."""
        self.draft.clear()
        self.shelf_line_payload = None
        self.shelf_evidence_file = None
        self._shelf_dirty = False
        self._drag_target = None
        removed = delete_shelf_line_annotation(self.shelf_line_file)
        for path in removed:
            print(f"  Trait supprime -> {path}")
        if not removed:
            print("  Trait supprime (aucun fichier a effacer).")

    # ── Segments de rayonnage (mode multi-segments) ──────────────────────────
    def _effective_d_ref(self) -> Optional[float]:
        """Aucune valeur numérique par défaut : d_ref reste null si absent."""
        if self.shelf_d_ref is not None:
            return self.shelf_d_ref
        return next(
            (entry.get("d_ref") for entry in self.segment_payload
             if entry.get("d_ref") is not None),
            None,
        )

    def add_segment(self) -> None:
        """Valide géométriquement le brouillon et l'ajoute à la zone sélectionnée."""
        if not self._multi_mode:
            return
        if len(self.segment_draft) != 2:
            print("  ATTENTION : deux extrémités sont requises pour un segment.")
            return
        if self._selected_zone is None or not (0 <= self._selected_zone < len(self.zones)):
            print("  ATTENTION : sélectionne d'abord une zone (outil 3).")
            return
        h, w = self.base_frame.shape[:2]
        segment_id = input("  >>> Identifiant du segment : ").strip()
        if not segment_id:
            print("  Identifiant requis ; ajout annulé.")
            return
        if any(entry.get("segment_id") == segment_id for entry in self.segment_payload):
            print("  Identifiant déjà utilisé ; ajout annulé.")
            return
        try:
            entry = build_segment_entry(
                segment_id,
                zone_layer="commercial",
                zone_id=self.zones[self._selected_zone].zone_id,
                points=self.segment_draft,
                width=w,
                height=h,
                evidence_path=evidence_path_for_segment_set(self.shelf_segments_file),
                d_ref=self._effective_d_ref(),
            )
        except GeometryValidationError as error:
            print(f"  Géométrie refusée : {error}")
            return
        self.segment_payload.append(entry)
        self.segment_draft = []
        self._active_segment_id = segment_id
        self._segment_dirty = True
        self._persist_segments()
        print(
            f"  Segment '{segment_id}' ajouté : géométrie validée, "
            "confirmation visuelle en attente (C)."
        )

    def confirm_active_segment(self) -> None:
        """Enregistre la confirmation visuelle explicite avec une note de l'auteur."""
        if not self._multi_mode or not self._active_segment_id:
            print("  ATTENTION : sélectionne un segment (outil 3) avant de confirmer.")
            return
        note = input(
            "  >>> Note de confirmation visuelle (correspondance réelle au rayonnage) : "
        ).strip()
        if not note:
            print("  Note explicite requise ; confirmation annulée.")
            return
        try:
            confirm_segment(self.shelf_segments_file, self._active_segment_id, note)
        except (GeometryValidationError, OSError, ValueError) as error:
            print(f"  Confirmation refusée : {error}")
            return
        self.segment_payload = load_segment_payload(self.shelf_segments_file)
        print(f"  Segment '{self._active_segment_id}' confirmé visuellement.")

    def delete_active_segment(self) -> bool:
        """Supprime le segment actif ; vrai si un segment a été supprimé."""
        if not self._multi_mode or not self._active_segment_id:
            return False
        segment_id = self._active_segment_id
        self.segment_payload = [
            entry for entry in self.segment_payload
            if entry.get("segment_id") != segment_id
        ]
        self._active_segment_id = None
        self._segment_dirty = True
        self._persist_segments()
        print(f"  Segment '{segment_id}' supprimé.")
        return True

    def annotate(self) -> List[Zone]:
        win = "Configuration magasin — zones + trait d'etagere"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        h, w = self.base_frame.shape[:2]
        cv2.resizeWindow(win, min(w, 1200), min(h, 700))
        cv2.setMouseCallback(win, self._mouse_callback)

        print("\n================================================")
        if self._multi_mode:
            print("  MEME ECRAN : zones + segments de rayonnage (fichier distinct)")
            print("  [1] Polygone   [2] Segments   [3] Selection")
            print("  Selectionner une zone, 2 clics puis N=ajouter un segment")
            print("  C=confirmation   SUPPR/DEL=effacer   H=masquer l'aide   Q=terminer")
            print("  Les coordonnees normalisees 0..1 sont generees par les clics.")
        else:
            print("  MEME ECRAN : zones commerciales + trait d'etagere")
            print("  [1] Polygone   [2] Ligne d'etagere   [3] Selection")
            print("  N=valider   Z=annuler   SUPPR/D=effacer   H=masquer l'aide   Q=terminer")
            print("  Les coordonnees sont generees par les clics, jamais saisies.")
        print("================================================\n")
        print("  Astuce : les boutons du haut sont cliquables si le clavier n'est pas pris en compte.")
        self._quit_requested = False

        while True:
            cv2.imshow(win, self._get_display_frame())
            if self._quit_requested:
                break
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                self._dispatch_hud_action("quit")
                break
            if key == ord('h'):
                self._dispatch_hud_action("hud")
                continue
            if key in self.TOOL_KEYS:
                self._dispatch_hud_action("tool:" + self.TOOL_KEYS[key])
                continue
            if key == ord('z'):
                if self.tool == "polygon" and self.current_points:
                    removed = self.current_points.pop()
                    print(f"  Point {removed} annule. Reste : {len(self.current_points)}")
                elif self.tool == "shelf" and self._multi_mode and self.segment_draft:
                    self.segment_draft.pop()
                    print("  Extremite du segment annulee.")
                elif self.tool == "shelf" and self.draft.points:
                    self.draft.points.pop()
                    if self.shelf_line_payload:
                        self._shelf_dirty = True
                    print("  Extremite annulee.")
                continue
            if key in self.DELETE_KEYS:
                if self._multi_mode and self.delete_active_segment():
                    continue
                if self._selected_zone is not None:
                    removed_zone = self.zones.pop(self._selected_zone)
                    print(f"  Zone '{removed_zone.name}' supprimee.")
                    self._selected_zone = None
                elif not self._multi_mode:
                    self.delete_shelf_line()
                continue
            if key == ord('n'):
                self._dispatch_hud_action("validate")
                continue
            if key == ord('c'):
                self._dispatch_hud_action("confirm")
                continue

        cv2.destroyWindow(win)
        self._save_zones_if_writable()
        if self._multi_mode:
            published = sum(
                1 for entry in self.segment_payload
                if entry.get("geometry_valid") and entry.get("visual_confirmed")
            )
            print(f"  Segments -> {self.shelf_segments_file} "
                  f"({published}/{len(self.segment_payload)} publiables)")
            if published < len(self.segment_payload):
                print("  ATTENTION : confirmation visuelle (C) manquante sur certains segments.")
        else:
            valid, _ = self.draft.validity(width=w, height=h)
            if valid and not self.shelf_line_payload:
                print("  ATTENTION : trait dessine mais non valide — aucun JSON ecrit.")
            elif self._shelf_dirty:
                print("  ATTENTION : trait modifie apres validation — revalidez avec N.")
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

    parser = argparse.ArgumentParser(description="Configuration magasin : zones + trait d'etagere")
    parser.add_argument("--source", type=str, default=None, help="Chemin video ou '0' webcam")
    parser.add_argument("--image", type=str, default=None,
                        help="Image representative de la video (canvas de configuration)")
    parser.add_argument("--output", type=str, default="zones.json", help="Fichier JSON sortie")
    parser.add_argument("--load",   type=str, default=None,
                        help="Aperçu des zones existantes (utiliser --preload-zones pour annoter)")
    parser.add_argument("--preload-zones", type=str, default=None,
                        help="Charge un zones.json existant dans l'écran d'annotation (non réécrit)")
    parser.add_argument("--shelf-line", type=str, default=None,
                        help="JSON du trait d'etagere (derive de --output sinon)")
    parser.add_argument("--shelf-segments", type=str, default=None,
                        help="JSON multi-segments par zone (coordonnees normalisees 0..1)")
    args = parser.parse_args()

    if args.shelf_line and args.shelf_segments:
        print("[ERREUR] Choisir --shelf-line ou --shelf-segments, pas les deux.")
        sys.exit(1)

    # Obtenir la frame de configuration
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERREUR] Image illisible : {args.image}")
            sys.exit(1)
        h, w = frame.shape[:2]
        print(f"[Zone Annotator] Image : {args.image}  ({w}x{h})")
    elif args.source is None:
        print("\n[Zone Annotator] Pas de source -> canvas de test")
        print("  Conseil : python core/zone_manager.py --source ta_video.mp4\n")
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        for x in range(0, 1280, 120):
            cv2.line(frame, (x, 0), (x, 720), (70, 70, 70), 1)
        for y in range(0, 720, 100):
            cv2.line(frame, (0, y), (1280, y), (70, 70, 70), 1)
        cv2.putText(frame, "ZONE ANNOTATOR - Canvas de test",
                    (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 255), 3, cv2.LINE_AA)
        lignes = [
            "1. Choisis l'outil : [1] Polygone  [2] Ligne d'etagere  [3] Selection",
            "2. Pose au moins 3 points et appuie N pour valider une zone",
            "3. Pour le trait : outil 2, deux clics, puis N (preuve image jointe)",
            "4. Selection : glisse les extremites ou les sommets pour corriger",
            "5. Appuie Q pour terminer et sauvegarder",
            "",
            "Avec une image : python core/zone_manager.py --image photo.jpg",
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

    # Annotation dans le même écran
    annotator = ZoneAnnotator(
        frame,
        zones_file=args.output,
        shelf_line_file=args.shelf_line,
        shelf_segments_file=args.shelf_segments,
        source_image=args.image,
    )
    if args.preload_zones:
        annotator.preload_zones(args.preload_zones)
    zones = annotator.annotate()

    # Résumé
    print("\n================================================")
    if args.preload_zones:
        print(f"  {len(zones)} zone(s) préchargée(s) depuis {args.preload_zones} (non réécrites)")
    else:
        print(f"  {len(zones)} zone(s) enregistree(s) -> {args.output}")
    print("================================================")
    for z in zones:
        print(f"  [{z.zone_id}] {z.name}  centre=({z.center[0]:.0f},{z.center[1]:.0f})  aire={z.area_px:.0f}px2")
    if annotator.shelf_line_payload:
        print(f"  Trait d'etagere -> {annotator.shelf_line_file}")
        print(f"  Preuve visuelle -> {annotator.shelf_evidence_file}")
    if annotator._multi_mode:
        print(f"  Segments -> {annotator.shelf_segments_file}")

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
