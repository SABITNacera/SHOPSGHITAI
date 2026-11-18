# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 7 — Pipeline de notre approche complète : Détection + Tracking + Kalman
#  + Re-ID + Heatmap + Metrics
# ══════════════════════════════════════════════════════════════════════════════
#
# ARCHITECTURE DU PIPELINE (frame par frame) :
#
#   ┌─────────────┐    ┌────────────────┐    ┌──────────────────┐
#   │  VideoCapture│───▶│ PersonDetector │───▶│  MetricsEngine │
#   │  (OpenCV)   │    │  + ByteTrack   │    │  (dwell, zones,  │
#   └─────────────┘    │  (YOLO11n)     │    │  interactions)   │
#                      └────────────────┘    └──────────────────┘
#                                                     │
#                      ┌──────────────────────────────┼──────────────────────┐
#                      │                              │                      │
#               ┌──────▼──────┐             ┌─────────▼───────┐   ┌─────────▼──────┐
#               │  Heatmap    │             │  EngagementScore│   │  Zone Counts   │
#               │  Generator  │             │  Computation    │   │  & Dwell Time  │
#               └──────┬──────┘             └─────────┬───────┘   └─────────┬──────┘
#                      │                              │                      │
#                      └──────────────┬───────────────┘                      │
#                                     │◄────────────────────────────────────┘
#                               ┌─────▼─────┐
#                               │ Dashboard │
#                               │  Overlay  │
#                               └─────┬─────┘
#                                     │
#                          ┌──────────▼──────────┐
#                          │  Output (display /  │
#                          │  video / CSV / PNG) │
#                          └─────────────────────┘
#
# UTILISATION :
#   python main.py --source HD_CCTV.mp4
#   python main.py --source 0                    # Webcam
#   python main.py --source rtsp://...           # Flux RTSP
#   python main.py --source HD_CCTV.mp4 --zones zones.json --debug-lrp

import os
import sys
from typing import Dict
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Console Windows cp1252 : les cadres Unicode des messages planteraient
# l'encodage. On force UTF-8 sans dépendre d'une variable d'environnement.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import argparse
import time
import cv2
import numpy as np
from pathlib import Path

from core.config import Config
from core.detector import PersonDetectorTracker, draw_detections, Detection
from core.employee import (
    EMPLOYEE_RULE,
    employee_engagement_summary,
    employee_zone_names,
    employee_zones,
    split_detections,
    update_employee_ids,
)
from core.heatmap import HeatmapGenerator
from core.metrics_DST import MetricsEngine, dedupe_detections
from core.zone_manager import ZoneAnnotator, draw_zones
from utils.dashboard import DashboardWindow
from core.reid import ReIDManager


def parse_args():
    parser = argparse.ArgumentParser(description="CCTV Heatmap & Customer Tracking")
    parser.add_argument("--source", type=str, default="cctv.mp4",
                        help="Vidéo source (.mp4, .avi, 0 pour webcam, rtsp://...)")
    parser.add_argument("--zones", type=str, default=None,
                        help="Fichier JSON de zones préenregistrées")
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="Modèle YOLO11 (yolo11n.pt / yolo11s.pt / ...)")
    parser.add_argument("--output", type=str, default="output",
                        help="Dossier de sortie")
    parser.add_argument("--no-display", action="store_true",
                        help="Traitement headless (sans fenêtre)")
    parser.add_argument("--no-heatmap", action="store_true",
                        help="Désactiver l'overlay heatmap")
    parser.add_argument("--device", type=str, default="cpu",
                        help="cpu / cuda / mps")
    parser.add_argument("--debug-lrp", action="store_true",
                        help="Enable LRP explainability (debug mode)")
    parser.add_argument("--lrp-frequency", type=int, default=10,
                        help="LRP every N frames (default: 10)")
    return parser.parse_args()


def run(cfg: Config = None, args=None):
    """
    Fonction principale du pipeline.
    Peut être appelée depuis le CLI (args) ou depuis du code (cfg).
    """
    if args is None:
        args = parse_args()

    if cfg is None:
        cfg = Config()

    # ── Répertoire de sortie ───────────────────────────────────────────────────
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ════════════════════════════════════════════════════════════════════════════
    # ÉTAPE 1 : Ouvrir la vidéo source
    # ════════════════════════════════════════════════════════════════════════════
    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {args.source}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n{'═'*60}")
    print(f"  Source   : {args.source}")
    print(f"  Résolution: {W}×{H} px   FPS: {fps:.1f}")
    print(f"  Frames   : {total_frames if total_frames > 0 else 'flux live'}")
    print(f"{'═'*60}\n")

    # ════════════════════════════════════════════════════════════════════════════
    # ÉTAPE 2 : Annotation des zones (ou chargement depuis JSON)
    # ════════════════════════════════════════════════════════════════════════════
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Impossible de lire la première frame.")

    if args.zones and Path(args.zones).exists():
        # Charger les zones sauvegardées
        zones = ZoneAnnotator.load(args.zones)
    else:
        # Lancer l'interface d'annotation interactive
        print("═══ ANNOTATION DES ZONES ════════════════════════════════════")
        print("  Dessine tes zones sur la fenêtre qui va s'ouvrir.")
        print("  Si tu ne veux pas de zones, appuie directement sur Q.")
        annotator = ZoneAnnotator(first_frame, str(out_dir / "zones.json"))
        zones = annotator.annotate()
        if not zones:
            print("  Aucune zone définie. Le pipeline fonctionnera sans zones.")

    # Rembobiner la vidéo au début
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ════════════════════════════════════════════════════════════════════════════
    # ÉTAPE 3 : Initialiser tous les modules
    # ════════════════════════════════════════════════════════════════════════════

    detector = PersonDetectorTracker(
        model_path=args.model,
        confidence=cfg.detection.confidence_threshold,
        iou=cfg.detection.iou_threshold,
        device=args.device,
    )
    
    
    heatmap = HeatmapGenerator(
        frame_shape=(H, W),
        sigma=cfg.heatmap.gaussian_sigma,
        alpha=cfg.heatmap.alpha,
        decay_factor=cfg.heatmap.decay_factor,
    )

    # pixels_per_meter : calibre la distance réelle
    # Mesure un objet de taille connue dans ta vidéo et ajuste cette valeur
    # Ex : si une personne de 170cm fait 200px de haut → 200/1.7 ≈ 118 px/m
    metrics = MetricsEngine(
        zones=zones,
        fps=fps,
        pixels_per_meter=100.0,   # ← ajuste selon ta caméra
    )

    # Personnel : zone designee, moteur de metriques separes. Les employes ne
    # sont jamais injectes dans les compteurs clients ni dans la heatmap.
    staff_zones = employee_zones(zones)
    employee_metrics = (
        MetricsEngine(zones=staff_zones, fps=fps, pixels_per_meter=100.0)
        if staff_zones else None
    )
    employee_ids: set = set()

    dashboard = DashboardWindow(zones=zones)

    reid = ReIDManager(
        fps=fps,
        max_lost_age_seconds=3.0,   # Chercher l'ID perdu pendant 3 secondes
        match_threshold=0.50,        # Score minimum pour dire "meme personne"
        max_distance_px=180.0,       # Distance max de deplacement entre frames
        w_position=0.45,
        w_size=0.25,
        w_color=0.30,
    )

    # **** Initialiser LRP (optionnel)***********
    lrp_enabled = args.debug_lrp
    lrp_frequency = args.lrp_frequency
    lrp_explainer = None
    
    if lrp_enabled:
        try:
            from core.lrp_explainability import LRPExplainer
            print("[Setup] Initializing LRP explainability...")
            lrp_explainer = LRPExplainer(detector.model, device=args.device)
            os.makedirs(str(out_dir / "debug_lrp"), exist_ok=True)
            print("[Setup] LRP ready ✓")
        except ImportError:
            print("[Setup] LRP disabled: zennit library not installed")
            lrp_enabled = False

    
   

    
    # ════════════════════════════════════════════════════════════════════════
    # ÉTAPE 4 — Boucle principale
    # ════════════════════════════════════════════════════════════════════════
    

    frame_idx   = 0
    t_start     = time.time()
    fps_display = 0.0
    writer      = None                          
    out_path    = str(out_dir / "output_tracked.mp4") # Sortie vidéo

    # ajouter pour traclet 
    from core.tracklet_linking import TrackletLinker
    linker = TrackletLinker(
        fps            = fps,
        min_gap_frames = int(fps * 1.5),  # 1.5s minimum
        max_gap_frames = int(fps * 30),   # 30s maximum
        cost_threshold = 0.45,
        )
    #####

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_frame_start = time.time()
        frame_idx += 1

        # ── Détection ────────────────────────────────────────────────────────
        detections = detector.process_frame(frame)

        # ── Personnel vs clients ────────────────────────────────────────────
        # Une piste vue en zone employee reste employee pour tout le run.
        employee_ids = update_employee_ids(detections, zones, employee_ids)
        raw_employee_detections, detections = split_detections(detections, employee_ids)
        dedup_employee_detections = dedupe_detections(raw_employee_detections)

        # ── LRP (optionnel) ──────────────────────────────────────────────────
        if lrp_enabled and len(detections) > 0 and frame_idx % lrp_frequency == 0:
            try:
                det = detections[0]
                relevance_map = lrp_explainer.explain_detection(frame, det.bbox)
                save_path = str(out_dir / f"debug_lrp/lrp_{frame_idx:06d}.png")
                cv2.imwrite(save_path, relevance_map)
            except Exception as e:
                print(f"[LRP] Error at frame {frame_idx}: {e}")

        # ── Re-ID ────────────────────────────────────────────────────────────
        active_raw = {det.track_id for det in detections}
        reid.update_active(active_raw, frame_idx)
        reid_detections = []
        for det in detections:
            resolved_id = reid.resolve(det.track_id, det.bbox, frame)
            ##from core.detector import Detection
            new_det_obj = Detection(
                track_id   = resolved_id,
                bbox       = det.bbox,
                centroid   = det.centroid,
                foot_point = det.foot_point,
                confidence = det.confidence,
            )
            reid_detections.append(new_det_obj)
        detections = reid_detections

        # ── Update  tracklet──────────────────────────────────────────────────
        linking_map: Dict[int, int] = linker.update(frame_idx, detections, frame)

         # Résoudre IDs
        for i, det in enumerate(detections):
            resolved = linker.resolve_id(det.track_id)
            
            if resolved != det.track_id:
                detections[i] = Detection(
                    track_id=resolved, bbox=det.bbox,
                    centroid=det.centroid, foot_point=det.foot_point,
                    confidence=det.confidence,
                    )

        # ── Métriques ────────────────────────────────────────────────────────
                # ── Métriques ────────────────────────────────────────────────────────
        # Un ID = une seule boîte par frame. Les collisions Re-ID / linker
        # dupliquaient dwell, distance, revisites et points de heatmap.
        detections = dedupe_detections(detections)

        tracks         = metrics.update(detections)
        zone_counts    = metrics.zone_counts()          # ← CLIENTS (personnel exclu)
        zone_dwell_avg = metrics.zone_dwell_times()     # ← CLIENTS
        eng_scores     = metrics.get_engagement_scores()
        if employee_metrics is not None:
            employee_metrics.update(dedup_employee_detections)
        employee_scores = (
            employee_metrics.get_engagement_scores() if employee_metrics is not None else {}
        )
        employee_zone_counts = (
            employee_metrics.zone_counts() if employee_metrics is not None else {}
        )
        employee_engagement = employee_engagement_summary(
            employee_scores, employee_zone_counts
        )

        # ▼▼▼ NORMALISATION pour le Dashboard (clés = zone.name en str) ▼▼▼
        zone_counts_by_name: Dict[str, int] = {}
        zone_dwell_by_name: Dict[str, float] = {}
        for idx, z in enumerate(zones):
            # Si metrics renvoie déjà la clé z.name → OK ; sinon on prend l'index entier
            zone_counts_by_name[z.name] = zone_counts.get(z.name, zone_counts.get(idx, 0))
            zone_dwell_by_name[z.name]  = zone_dwell_avg.get(z.name, zone_dwell_avg.get(idx, 0.0))
        # ▲▲▲ FIN NORMALISATION ▲▲▲

        # ── Heatmap ──────────────────────────────────────────────────────────
        if not args.no_heatmap:
            heatmap.decay()
            for det in detections:
                track  = tracks.get(det.track_id)
                weight = 1.0 + (track.dwell_time_seconds * 0.1 if track else 0)
                heatmap.add_point(*det.foot_point, weight=weight)

        # ════════════════════════════════════════════════════════════════════
        # ── Composition visuelle  (output est créé ICI) ──────────────────────
        # ════════════════════════════════════════════════════════════════════
        output = frame.copy()                          # ← output NAIT ici

        if not args.no_heatmap:
            output = heatmap.get_overlay(output)

        if zones:
            output = draw_zones(output, zones, alpha=0.2, counts=zone_counts)

        output = draw_detections(output, detections, show_id=True)

        # Marquage explicite du personnel dans la video annotee.
        for det in dedup_employee_detections:
            x1, y1 = det.bbox[0], det.bbox[1]
            cv2.putText(
                output, "EMP", (int(x1), max(0, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA,
            )

        for det in detections:
            score = eng_scores.get(det.track_id)
            if score:
                x1, y1 = det.bbox[0], det.bbox[1]
                color_eng = {
                    "high":   (50, 220, 50),
                    "medium": (50, 165, 255),
                    "low":    (160, 160, 160),
                }[score.level]
                cv2.putText(
                    output,
                    f"Eng:{score.final_score:.2f}",
                    (x1, y1 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color_eng, 1, cv2.LINE_AA,
                )

        dashboard.update(
            total_customers             = metrics.total_customers,
            unique_customers            = reid.unique_customers,
            zone_counts                 = zone_counts,
            zone_dwell_avgs             = zone_dwell_avg,
            engagement_scores           = eng_scores,
            fps                         = fps_display,
            lost_tracks                 = reid.lost_count,
            employee_zone_counts        = employee_zone_counts,
            employee_engagement_scores  = employee_scores,
        )

        # ════════════════════════════════════════════════════════════════════
        # ── Writer — créé APRÈS output (taille réelle connue) ────────────────
        # ════════════════════════════════════════════════════════════════════
        if cfg.video.save_video:
            if writer is None:                         # première frame seulement
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    out_path, fourcc, fps,
                    (output.shape[1], output.shape[0]) # ← taille réelle
                )
                print(f"[Pipeline] Writer → {out_path}  "
                      f"({output.shape[1]}×{output.shape[0]})")
            writer.write(output)

        # ── Affichage ────────────────────────────────────────────────────────
        '''if not args.no_display:
            cv2.namedWindow("CCTV Analytics - Q pour quitter", cv2.WINDOW_NORMAL)
            cv2.imshow("CCTV Analytics - Q pour quitter", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[Pipeline] Arrêt demandé par l'utilisateur.")
                break
            elif key == ord('s'):
                heatmap.save(str(out_dir / f"heatmap_frame{frame_idx}.png"), frame)'''
        
        if not args.no_display:
            cv2.namedWindow("ShopSight AI - Q pour quitter", cv2.WINDOW_NORMAL)
            cv2.imshow("ShopSight AI - Q pour quitter", output)
            key = cv2.waitKey(1) & 0xFF   # ← EN DEHORS du if, toujours appelé
            if key == ord('q'):
                print("\n[Pipeline] Arrêt demandé.")
                break
            elif key == ord('s'):
                heatmap.save(str(out_dir / f"heatmap_frame{frame_idx}.png"), frame)
        # ── FPS ──────────────────────────────────────────────────────────────
        t_elapsed   = time.time() - t_frame_start
        fps_display = 1.0 / max(t_elapsed, 1e-6)

        # ── Log console ──────────────────────────────────────────────────────
        if frame_idx % 30 == 0:
            avg_eng = (
                np.mean([s.final_score for s in eng_scores.values()])
                if eng_scores else 0.0
            )
            print(f"{frame_idx:>8} | {metrics.total_customers:>5} | "
                  f"{fps_display:>6.1f} | {heatmap.total_accumulated:>9.0f} | "
                  f"{avg_eng:>16.3f} | employes={len(employee_ids)}")

        #______Stats(optionnel)_____________________
        if frame_idx % 100 == 0:
            stats = linker.get_stats()
            print(f"[Link] Liens={stats['links_created']}")
    # ════════════════════════════════════════════════════════════════════════
    # ÉTAPE 5 — Finalisation
    # ════════════════════════════════════════════════════════════════════════

    cap.release()
    if writer is not None:
        writer.release()
    dashboard.close()
    cv2.destroyAllWindows()

    
    total_time = time.time() - t_start
    print(f"{'═'*60}")
    print(f"  Traitement terminé en {total_time:.1f}s "
          f"({frame_idx / max(total_time, 1):.1f} fps moyen)")
    print(f"  Pistes uniques detectees (brut)  : {len(metrics.get_all_tracks())}")
    print(f"  Clients uniques (apres Re-ID)   : {reid.unique_customers}")
    print(f"  Employes (zones designees)      : {len(employee_ids)} "
          f"[{', '.join(employee_zone_names(zones))}]")
    print(f"  Regle employe                   : {EMPLOYEE_RULE}")
    print(f"{'═'*60}\n")

    # ────────────────────────────────────────────────────────────────────────────
    # Sauvegarder la heatmap finale
    # ────────────────────────────────────────────────────────────────────────────
    if cfg.video.save_heatmap_image:
        heatmap.save(str(out_dir / "heatmap_final.png"), first_frame)

    # ────────────────────────────────────────────────────────────────────────────
    # Exporter les métriques en CSV
    # ────────────────────────────────────────────────────────────────────────────
    if cfg.video.save_metrics_csv:
        metrics.export_summary(str(out_dir / "metrics_summary.csv"))
        if employee_metrics is not None:
            employee_metrics.export_summary(str(out_dir / "employee_metrics_summary.csv"))

    print("[Pipeline] Tous les fichiers sauvegardés dans :", str(out_dir))
    print("[Pipeline] Fichiers générés:")
    print(f"  ✓ output_tracked.mp4")
    print(f"  ✓ heatmap_final.png")
    print(f"  ✓ metrics_summary.csv")
    if employee_metrics is not None:
        print(f"  ✓ employee_metrics_summary.csv")
    #print(f"  ✓ mot_metrics.csv")
    if lrp_enabled:
        print(f"  ✓ debug_lrp/ (dossier avec explainabilité LRP)")


if __name__ == "__main__":
    run()
