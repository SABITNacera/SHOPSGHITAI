"""Orchestration d'un run complet : video -> artefacts.

Le pipeline est strictement offline et deterministe a parametres egaux :
- aucun acces reseau (les poids sont resolus localement) ;
- aucun usage de l'horloge murale dans les calculs de duree ;
- ordre de traitement stable (frames croissantes, tracks tries).
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import random
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from shopsight import __version__
from shopsight.artifacts import (
    ensure_dir,
    environment_block,
    hash_json,
    package_versions,
    write_json,
    write_table,
)
from shopsight.config import PipelineConfig
from shopsight.coverage import load_coverage
from shopsight.fusion import agreement, fuse, short_decision, weighted_decision
from shopsight.heatmap import HeatmapAccumulator
from shopsight.logging_setup import LogHandle, configure_logging
from shopsight.m3_metrics import summarize_observations
from shopsight.perception import (
    Detection,
    PersonDetector,
    TrackDescriptorAccumulator,
    build_tracklets,
    build_visits,
    candidate_links,
    describe_crop,
    resolve_tracker_path,
    select_links,
    tracker_fingerprint,
)
from shopsight.shelf_distance import (
    SHELF_ARTIFACT,
    SHELF_DISTANCE_COLUMNS,
    compute_shelf_distances,
    compute_zone_shelf_distances,
    load_shelf_segment,
    load_shelf_segments,
    measured_block,
    measured_segments_block,
    pending_block,
)
from shopsight.spatial import (
    TrackPoint,
    assign_zones,
    build_segments,
    flow_matrix,
    segment_evidence,
    total_tracks,
    track_distances,
    zone_events,
    zone_metrics,
    zone_transitions,
)
from shopsight.video import iter_frames, probe
from shopsight.zones import LAYERS, Layer, ZoneSet, load_zone_set, sha256_zones

LIMITATIONS = [
    "Re-ID same-camera non evaluee (aucune paire annotee) : les visites sont des "
    "chaines de tracklets, jamais des identites de personnes.",
    "Re-ID cross-camera hors perimetre v1.",
    "Une seule video source ; les resultats ne sont pas generalisables a un autre magasin.",
    "Evaluation en distribution (meme clip) : voir evaluation_scope.",
    "Calibration metrique optionnelle (--ppm) : une valeur unique ne corrige pas "
    "la perspective ; sans calibration, toutes les distances restent en pixels.",
    "Trait d'etagere : sans preuve visuelle, la geometrie reste non validee "
    "(coordonnees nulles) et aucun score de proximite n'est calcule.",
    "Aucune annotation MOT : pas de MOTA/IDF1/HOTA.",
    "Aucune etiquette d'engagement annotee : AUC et Brier M3 restent PENDING.",
    "Aucune analyse demographique ni reconnaissance faciale.",
]

TRACK_COLUMNS = [
    "frame_idx", "ts", "track_id", "x", "y", "x1", "y1", "x2", "y2", "conf",
    "functional_zone_id", "commercial_zone_id",
]
TRACK_DISTANCE_COLUMNS = [
    "track_id", "n_points", "distance_px", "calibrated", "pixels_per_meter",
    "n_steps", "n_noise_ignored", "n_jumps_ignored", "n_gaps_skipped",
]
SEGMENT_COLUMNS = [
    "layer", "zone_id", "track_id", "start_frame", "end_frame",
    "start_ts", "end_ts", "n_frames", "dwell_s", "mean_dist_norm", "revisit",
]
TRANSITION_COLUMNS = ["layer", "from_zone", "to_zone", "count"]
FLOW_COLUMNS = [
    "layer", "from_zone", "from_zone_name", "to_zone", "to_zone_name",
    "count", "share_from_origin",
]
EVENT_COLUMNS = ["layer", "track_id", "zone_id", "zone_name", "event", "frame_idx", "ts"]
REID_COLUMNS = [
    "track_id", "camera_id", "backend", "descriptor_dims", "n_crops", "descriptor",
]
LINK_COLUMNS = [
    "link_id", "camera_id", "from_track", "to_track", "score", "similarity",
    "gap_frames", "gap_s", "distance_px", "distance_norm", "time_score",
    "space_score", "from_zone_id", "from_zone_name", "to_zone_id", "to_zone_name",
    "method",
]
VISIT_COLUMNS = [
    "visit_id", "camera_id", "track_uids", "n_tracklets", "n_observations",
    "start_frame", "end_frame", "start_ts", "end_ts", "start_ts_ms", "end_ts_ms",
    "zone_sequence", "revisit_count", "link_confidence", "link_method",
]
ENGAGEMENT_COLUMNS = [
    "layer", "zone_id", "zone_name", "track_id", "dwell_s", "n_visits", "revisits",
    "mean_dist_norm", "v_T", "v_D", "v_V", "m_e", "m_n", "m_u", "belief_e",
    "plausibility_e", "uncertainty", "conflict", "weighted_score", "decision",
]
OBSERVATION_COLUMNS = [
    "observation_id", "layer", "zone_id", "zone_name", "track_uid", "visit_id",
    "n_visits", "revisits", "dwell_s", "mean_dist_norm",
    "v_T", "v_D", "v_V",
    "weighted_score", "weighted_decision",
    "m_e", "m_n", "m_u",
    "dst_belief", "dst_plausibility", "dst_uncertainty", "dst_conflict",
    "decision", "agreement",
]


def _frame_or_empty(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """DataFrame avec un schema stable meme quand aucune ligne n'est produite."""
    return pd.DataFrame(rows, columns=columns)


def _seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:  # torch absent ou restriction plateforme : non bloquant
        pass


def _build_zone_overlay(
    shape: tuple[int, int],
    zone_set: ZoneSet,
    layer: Layer,
) -> tuple[np.ndarray, np.ndarray]:
    """Precalcule la couche de zones et son masque (une seule fois par run)."""
    height, width = shape
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    for zone in zone_set.by_layer(layer):
        pts = np.asarray(zone.polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)
        cv2.fillPoly(canvas, [pts], zone.color_bgr)
    return canvas, mask.astype(bool)


def _open_overlay_writer(
    path: Path, fps: float, size: tuple[int, int]
) -> cv2.VideoWriter | None:
    """Ouvre l'overlay en H.264 (lisible navigateur), avec repli MPEG-4.

    Le H.264 est le codec attendu par la balise ``<video>`` des navigateurs.
    Si l'encodeur n'est pas disponible sur la machine, le repli ``mp4v`` garde
    l'artefact produit ; le dashboard le convertit alors pour l'affichage.
    """
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if writer.isOpened():
            return writer
        writer.release()
    return None


def _draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        label = f"#{det.track_id} {det.conf:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_run_id() -> str:
    return f"{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"


def run(
    video_path: str | Path,
    zones_path: str | Path,
    out_root: str | Path,
    config: PipelineConfig | None = None,
    run_id: str | None = None,
    model_path: str | None = None,
    coverage_path: str | Path | None = None,
    logger: logging.Logger | None = None,
    shelf_line_path: str | Path | None = None,
    shelf_d_ref: float | None = None,
    shelf_segments_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute le pipeline complet et retourne le manifeste ecrit."""
    if shelf_line_path is not None and shelf_segments_path is not None:
        raise ValueError("choisir --shelf-line ou --shelf-segments, pas les deux")
    if shelf_d_ref is not None and (
        not math.isfinite(shelf_d_ref) or shelf_d_ref <= 0.0
    ):
        raise ValueError("shelf_d_ref doit etre strictement positif et fini")
    cfg = config or PipelineConfig()
    if model_path is not None:
        cfg = cfg.model_copy(
            update={"detector": cfg.detector.model_copy(update={"model_path": model_path})}
        )
    started_at = _now_utc()
    wall_start = time.perf_counter()

    resolved_run_id = run_id or _new_run_id()
    run_dir = ensure_dir(Path(out_root) / resolved_run_id)

    log_handle: LogHandle | None = None
    if logger is None:
        log_handle = configure_logging(run_dir / "run.log", cfg.log_level, console=True)
        log = log_handle.logger
    else:
        log = logger

    try:
        log.info("demarrage du run", extra={"event": "run_start", "run_id": resolved_run_id})
        _seed_everything(0)

        stage_start = time.perf_counter()
        video = probe(video_path)
        zone_set = load_zone_set(zones_path)
        if (zone_set.video_width, zone_set.video_height) != (video.width, video.height):
            raise ValueError(
                "les zones ne correspondent pas a la video : "
                f"zones={zone_set.video_width}x{zone_set.video_height}, "
                f"video={video.width}x{video.height}"
            )
        log.info(
            "video et zones validees",
            extra={
                "event": "inputs_validated",
                "video": video.path,
                "width": video.width,
                "height": video.height,
                "fps": round(video.fps, 3),
                "frames": video.frame_count,
                "zones": len(zone_set.zones),
            },
        )

        coverage = (
            load_coverage(coverage_path, video.width, video.height)
            if coverage_path is not None
            else None
        )
        if coverage is not None:
            log.info(
                "couverture chargee",
                extra={
                    "event": "coverage_loaded",
                    "path": coverage.path,
                    "sha256": coverage.sha256,
                    "n_points": len(coverage.points),
                },
            )

        shelf_geometry = None
        shelf_segment_set = None
        shelf_pending_reason: str | None = None
        if shelf_segments_path is not None:
            try:
                shelf_segment_set = load_shelf_segments(
                    shelf_segments_path, width=video.width, height=video.height
                )
            except (FileNotFoundError, ValueError) as error:
                raise ValueError(
                    f"configuration multi-segments invalide : {error}"
                ) from error
            if not any(segment.publishable for segment in shelf_segment_set.segments):
                shelf_pending_reason = (
                    "aucun segment publiable : validation geometrique et "
                    "confirmation visuelle exigees"
                )
                log.warning(
                    "segments d'etagere non publiables : aucune distance ni score",
                    extra={"event": "shelf_segments_pending"},
                )
        elif shelf_line_path is not None:
            try:
                shelf_geometry = load_shelf_segment(
                    shelf_line_path, width=video.width, height=video.height
                )
            except (FileNotFoundError, ValueError) as error:
                raise ValueError(
                    f"configuration du trait d'etagere invalide : {error}"
                ) from error
            if not shelf_geometry.validated:
                shelf_pending_reason = (
                    "geometrie non validee : preuve visuelle requise "
                    "(validated=true et visual_evidence_ref)"
                )
                log.warning(
                    "trait d'etagere non valide : aucune distance ni score",
                    extra={"event": "shelf_geometry_pending"},
                )
        else:
            shelf_pending_reason = "aucune geometrie d'etagere fournie"

        detector = PersonDetector(cfg.detector, logger=log)
        fps_effective = video.fps / cfg.sample_stride
        tracker_path = resolve_tracker_path(cfg.detector.tracker)
        if not tracker_path.is_file():
            raise FileNotFoundError(f"configuration tracker introuvable : {tracker_path}")
        tracker_block = tracker_fingerprint(
            cfg.detector.tracker,
            fps_effective=fps_effective,
        ).to_dict()
        tracker_block["metrics_status"] = "PENDING"
        tracker_block["metrics_pending_reason"] = (
            "aucune verite terrain MOT annotee : utiliser scripts/evaluate_tracking.py "
            "quand elle existe ; aucun score n'est invente sans annotation"
        )
        detector.load()
        stage_inputs_s = time.perf_counter() - stage_start

        heatmap = HeatmapAccumulator(video.width, video.height)
        if coverage is not None:
            heatmap.set_coverage_polygon(list(coverage.points))

        zone_canvas: np.ndarray | None = None
        zone_mask: np.ndarray | None = None
        writer: cv2.VideoWriter | None = None
        overlay_disabled = False

        detection_rows: list[dict[str, Any]] = []
        track_points: list[TrackPoint] = []
        frames_payload: list[tuple[int, float, list[tuple[int, float, float]]]] = []
        descriptor_accumulator = (
            TrackDescriptorAccumulator(cfg.reid.backend) if cfg.reid.enabled else None
        )
        n_processed = 0

        stage_start = time.perf_counter()
        for frame_idx, ts, frame in iter_frames(
            video.path,
            video.fps,
            stride=cfg.sample_stride,
            max_frames=cfg.max_frames,
        ):
            if cfg.save_overlay and writer is None and not overlay_disabled:
                zone_canvas, zone_mask = _build_zone_overlay(
                    (video.height, video.width), zone_set, "functional"
                )
                writer = _open_overlay_writer(
                    run_dir / "overlay.mp4", fps_effective, (video.width, video.height)
                )
                if writer is None:
                    log.warning("VideoWriter indisponible : overlay desactive",
                                extra={"event": "overlay_disabled"})
                    overlay_disabled = True

            detections = detector.track(frame, frame_idx, ts)
            points: list[tuple[int, float, float]] = []
            for det in detections:
                # Le tracking (zones, heatmap, trajectoire, distance parcourue)
                # utilise le centre de la boite, plus stable que le point de
                # pied. Le pied reste disponible pour la distance au sol.
                x, y = det.center
                foot_x, foot_y = det.foot
                points.append((det.track_id, x, y))
                heatmap.add(x, y)
                x1, y1, x2, y2 = det.bbox
                track_points.append(
                    TrackPoint(
                        frame_idx=frame_idx,
                        track_id=det.track_id,
                        x=x,
                        y=y,
                        bbox_height=max(y2 - y1, 1.0),
                        foot_x=foot_x,
                        foot_y=foot_y,
                    )
                )
                detection_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "ts": ts,
                        "track_id": det.track_id,
                        "x": x,
                        "y": y,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "conf": det.conf,
                    }
                )
                if descriptor_accumulator is not None:
                    vector = describe_crop(
                        frame,
                        det.bbox,
                        det.conf,
                        min_width_px=cfg.reid.min_width_px,
                        min_conf=cfg.reid.min_conf,
                    )
                    if vector is not None:
                        descriptor_accumulator.add(det.track_id, vector)
            frames_payload.append((frame_idx, ts, points))

            if writer is not None:
                canvas = frame.copy()
                if zone_canvas is not None and zone_mask is not None:
                    canvas[zone_mask] = (
                        0.75 * canvas[zone_mask] + 0.25 * zone_canvas[zone_mask]
                    ).astype(np.uint8)
                _draw_detections(canvas, detections)
                writer.write(canvas)

            n_processed += 1
            if n_processed % 100 == 0:
                log.info(
                    "progression",
                    extra={
                        "event": "progress",
                        "frames": n_processed,
                        "tracks": len({row["track_id"] for row in detection_rows}),
                    },
                )

        if writer is not None:
            writer.release()
        stage_detect_s = time.perf_counter() - stage_start

        if n_processed == 0:
            raise RuntimeError("aucune frame traitee : verifier le codec ou max_frames")

        log.info("detection terminee", extra={"event": "detection_done", "frames": n_processed})

        stage_start = time.perf_counter()
        observations = assign_zones(
            frames_payload,
            zone_set,
            hysteresis_px=cfg.zone_hysteresis_px,
            enter_frames=cfg.zone_enter_frames,
            exit_frames=cfg.zone_exit_frames,
        )
        tracks_df = _frame_or_empty(detection_rows, TRACK_COLUMNS[:10])
        zone_df = _frame_or_empty(
            [
                {
                    "frame_idx": obs.frame_idx,
                    "track_id": obs.track_id,
                    "functional_zone_id": obs.functional_zone_id,
                    "commercial_zone_id": obs.commercial_zone_id,
                }
                for obs in observations
            ],
            ["frame_idx", "track_id", "functional_zone_id", "commercial_zone_id"],
        )
        tracks_df = tracks_df.merge(zone_df, on=["frame_idx", "track_id"], how="left")
        tracks_df = tracks_df[TRACK_COLUMNS]

        segments_by_layer = {
            layer: build_segments(
                observations,
                zone_set,
                layer,
                fps_effective=fps_effective,
                max_gap_frames=cfg.max_gap_frames,
                min_revisit_absence_s=cfg.zone_min_revisit_absence_s,
            )
            for layer in LAYERS
        }
        segments_df = _frame_or_empty(
            [segment.to_dict() for layer in LAYERS for segment in segments_by_layer[layer]],
            SEGMENT_COLUMNS,
        )

        # Un pas n'est additionne qu'entre deux observations consecutives : un
        # trou de tracking n'est jamais comble par une ligne droite inventee.
        distances = track_distances(
            track_points,
            min_step_px=cfg.distance_min_step_px,
            max_step_bbox_heights=cfg.distance_max_step_bbox_heights,
            max_frame_gap=cfg.sample_stride,
            pixels_per_meter=cfg.pixels_per_meter,
        )
        distance_columns = list(TRACK_DISTANCE_COLUMNS)
        if cfg.pixels_per_meter is not None:
            distance_columns.append("distance_m")
        track_metrics_df = _frame_or_empty(
            [distance.to_dict() for distance in distances],
            distance_columns,
        )
        shelf_measured = shelf_pending_reason is None and (
            shelf_geometry is not None or shelf_segment_set is not None
        )
        if shelf_measured and shelf_segment_set is not None:
            zone_lookup = {
                (obs.frame_idx, obs.track_id): (layer, obs.zone_for(layer))
                for layer in LAYERS
                for obs in observations
            }
            shelf_frame = compute_zone_shelf_distances(
                track_points,
                shelf_segment_set,
                zone_lookup,
                width=video.width,
                height=video.height,
                d_ref=shelf_d_ref,
            )
        elif shelf_measured:
            shelf_frame = compute_shelf_distances(
                track_points,
                shelf_geometry,
                width=video.width,
                height=video.height,
                d_ref=shelf_d_ref,
            )
        else:
            shelf_frame = _frame_or_empty([], SHELF_DISTANCE_COLUMNS)

        stage_reid_start = time.perf_counter()
        camera_id = Path(video.path).stem
        zone_names = {zone.zone_id: zone.name for zone in zone_set.by_layer("functional")}
        descriptors = (
            descriptor_accumulator.finish() if descriptor_accumulator is not None else {}
        )
        tracklets = build_tracklets(observations, descriptors, camera_id=camera_id)
        candidates = candidate_links(
            tracklets,
            fps_effective,
            math.hypot(video.width, video.height),
            similarity_threshold=cfg.reid.similarity_threshold,
            min_gap_s=cfg.reid.min_gap_s,
            max_gap_s=cfg.reid.max_gap_s,
            max_distance_norm=cfg.reid.max_distance_norm,
            time_tau_s=cfg.reid.time_tau_s,
            weights=cfg.reid.normalized_weights(),
        )
        links = select_links(candidates, zone_names=zone_names)
        visits = build_visits(
            tracklets,
            links,
            segments_by_layer["functional"],
            camera_id=camera_id,
            zone_names=zone_names,
            layer="functional",
        )
        reid_df = _frame_or_empty(
            [
                {
                    "track_id": track_id,
                    "camera_id": camera_id,
                    "backend": descriptor.backend,
                    "descriptor_dims": descriptor.dims,
                    "n_crops": descriptor.n_crops,
                    "descriptor": descriptor.to_list(),
                }
                for track_id, descriptor in sorted(descriptors.items())
            ],
            REID_COLUMNS,
        )
        links_df = _frame_or_empty(links, LINK_COLUMNS)
        visits_df = _frame_or_empty(visits, VISIT_COLUMNS)
        n_tracklets = len(tracklets)
        link_rate = (
            (n_tracklets - len(visits)) / n_tracklets if n_tracklets else 0.0
        )
        stage_reid_s = time.perf_counter() - stage_reid_start

        metrics_frames: list[pd.DataFrame] = []
        transitions_frames: list[pd.DataFrame] = []
        flow_frames: list[pd.DataFrame] = []
        event_frames: list[pd.DataFrame] = []
        for layer in LAYERS:
            metrics_frames.append(
                pd.DataFrame(
                    zone_metrics(
                        observations,
                        segments_by_layer[layer],
                        zone_set,
                        layer,
                        n_frames_processed=n_processed,
                    )
                )
            )
            transitions_frames.append(
                _frame_or_empty(
                    zone_transitions(segments_by_layer[layer], layer),
                    TRANSITION_COLUMNS,
                )
            )
            flow_frames.append(
                _frame_or_empty(
                    flow_matrix(segments_by_layer[layer], layer, zone_set),
                    FLOW_COLUMNS,
                )
            )
            event_frames.append(
                _frame_or_empty(
                    zone_events(
                        observations,
                        segments_by_layer[layer],
                        zone_set,
                        layer,
                    ),
                    EVENT_COLUMNS,
                )
            )

        zone_metrics_df = pd.concat(metrics_frames, ignore_index=True)
        transitions_df = pd.concat(transitions_frames, ignore_index=True)
        flow_df = pd.concat(flow_frames, ignore_index=True)
        events_df = pd.concat(event_frames, ignore_index=True)
        stage_spatial_s = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        visit_id_by_track = {
            int(track_id): str(visit["visit_id"])
            for visit in visits
            for track_id in visit["track_uids"]
        }
        engagement_rows: list[dict[str, Any]] = []
        observation_rows: list[dict[str, Any]] = []
        for layer in LAYERS:
            for evidence_row in segment_evidence(
                segments_by_layer[layer],
                zone_set,
                layer,
                tau_dwell_s=cfg.fusion.tau_dwell_s,
                reach_k=cfg.fusion.reach_k,
            ):
                reliability = dict(cfg.fusion.reliability)
                # V est une source unilaterale : une revisite soutient E, mais son
                # absence ne prouve pas N (un client peut s'arreter longuement une
                # seule fois). Sans revisite, la masse de V est donc vide (m(Theta)=1).
                if not evidence_row["revisits"]:
                    reliability["V"] = 0.0
                result = fuse(
                    evidence={
                        "T": float(evidence_row["v_T"]),
                        "D": float(evidence_row["v_D"]),
                        "V": float(evidence_row["v_V"]),
                    },
                    reliability=reliability,
                    weights=cfg.fusion.weights,
                    engaged_threshold=cfg.fusion.engaged_belief,
                    margin=cfg.fusion.decision_margin,
                    u_max=cfg.fusion.u_max,
                )
                engagement_rows.append({**evidence_row, **result.to_dict()})

                weighted = weighted_decision(
                    result.weighted_score,
                    cfg.fusion.engaged_belief,
                    cfg.fusion.decision_margin,
                )
                track_id = int(evidence_row["track_id"])
                zone_id = int(evidence_row["zone_id"])
                observation_rows.append(
                    {
                        "observation_id": f"{layer}:{zone_id}:{track_id}",
                        "layer": layer,
                        "zone_id": zone_id,
                        "zone_name": evidence_row["zone_name"],
                        "track_uid": track_id,
                        "visit_id": visit_id_by_track.get(track_id),
                        "n_visits": int(evidence_row["n_visits"]),
                        "revisits": int(evidence_row["revisits"]),
                        "dwell_s": float(evidence_row["dwell_s"]),
                        "mean_dist_norm": float(evidence_row["mean_dist_norm"]),
                        "v_T": float(evidence_row["v_T"]),
                        "v_D": float(evidence_row["v_D"]),
                        "v_V": float(evidence_row["v_V"]),
                        "weighted_score": result.weighted_score,
                        "weighted_decision": short_decision(weighted),
                        "m_e": result.m_e,
                        "m_n": result.m_n,
                        "m_u": result.m_u,
                        "dst_belief": result.belief_e,
                        "dst_plausibility": result.plausibility_e,
                        "dst_uncertainty": result.uncertainty,
                        "dst_conflict": result.conflict,
                        "decision": short_decision(result.decision),
                        "agreement": agreement(weighted, result.decision),
                    }
                )

        engagement_df = _frame_or_empty(engagement_rows, ENGAGEMENT_COLUMNS)
        observations_df = _frame_or_empty(observation_rows, OBSERVATION_COLUMNS)
        zone_engagement_df = _aggregate_engagement(engagement_df, zone_metrics_df)
        m3_summary = summarize_observations(observations_df, cfg.fusion.u_max)
        stage_fusion_s = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        background = None
        if zone_canvas is not None:
            background = zone_canvas.copy()
        heatmap_paths = heatmap.save(
            run_dir,
            prefix="heatmap",
            sigma_px=25.0,
            background=background,
        )

        write_table(tracks_df, run_dir / "tracks.parquet")
        write_table(segments_df, run_dir / "segments.parquet")
        write_table(track_metrics_df, run_dir / "track_metrics.parquet")
        write_table(zone_metrics_df, run_dir / "zone_metrics.parquet")
        write_table(zone_metrics_df, run_dir / "zone_metrics.csv")
        write_table(transitions_df, run_dir / "transitions.csv")
        write_table(flow_df, run_dir / "flow_matrix.parquet")
        write_table(events_df, run_dir / "events.parquet")
        write_table(reid_df, run_dir / "reid.parquet")
        write_table(links_df, run_dir / "links.parquet")
        write_table(visits_df, run_dir / "visits.parquet")
        write_table(engagement_df, run_dir / "engagement.parquet")
        write_table(observations_df, run_dir / "observations.parquet")
        write_table(zone_engagement_df, run_dir / "zone_engagement.csv")
        if shelf_measured:
            write_table(shelf_frame, run_dir / SHELF_ARTIFACT)
        stage_write_s = time.perf_counter() - stage_start

        if engagement_df.empty:
            n_engaged_visits = 0
            n_decided_visits = 0
            mean_belief_e = 0.0
            mean_conflict = 0.0
        else:
            n_engaged_visits = int((engagement_df["decision"] == "engaged").sum())
            n_decided_visits = int(
                engagement_df["decision"].isin(("engaged", "not_engaged")).sum()
            )
            mean_belief_e = float(engagement_df["belief_e"].mean())
            mean_conflict = float(engagement_df["conflict"].mean())
        engagement_rate = n_engaged_visits / n_decided_visits if n_decided_visits else 0.0

        wall_time = time.perf_counter() - wall_start
        manifest = {
            "run_id": resolved_run_id,
            "shopsight_version": __version__,
            "created_at_utc": started_at,
            "finished_at_utc": _now_utc(),
            "video": video.to_dict(),
            "zones": {
                "path": str(zones_path),
                "sha256": sha256_zones(zones_path),
                "n_zones": len(zone_set.zones),
                "layers": list(LAYERS),
            },
            "zone_hysteresis": {
                "geometric_px": cfg.zone_hysteresis_px,
                "enter_frames": cfg.zone_enter_frames,
                "exit_frames": cfg.zone_exit_frames,
                "min_revisit_absence_s": cfg.zone_min_revisit_absence_s,
                "counted_on": "processed_observations",
            },
            "coverage": {
                "enabled": coverage is not None,
                "path": coverage.path if coverage is not None else None,
                "sha256": coverage.sha256 if coverage is not None else None,
                "n_polygon_points": len(coverage.points) if coverage is not None else 0,
                "covered_fraction": round(heatmap.coverage_fraction, 6),
                "n_points_attempted": heatmap.n_points_attempted,
                "n_points_retained": heatmap.n_points,
                "n_points_rejected": heatmap.n_points_rejected,
                "mask_artifact": "heatmap.npz:coverage",
            },
            "model": {"path": detector.model_path},
            "calibration": {
                "pixels_per_meter": cfg.pixels_per_meter,
                "calibrated": cfg.pixels_per_meter is not None,
                "distance_unit": "meters" if cfg.pixels_per_meter is not None else "pixels",
                "metric_distance_available": cfg.pixels_per_meter is not None,
                "distance_min_step_px": cfg.distance_min_step_px,
                "distance_max_step_bbox_heights": cfg.distance_max_step_bbox_heights,
                "warning": (
                    "une valeur unique de pixels_per_meter ne corrige pas la "
                    "perspective : distance_m reste une approximation"
                    if cfg.pixels_per_meter is not None
                    else "non calibre : aucune distance en metres n'est produite"
                ),
            },
            "shelf_line_distance": (
                measured_segments_block(
                    shelf_segment_set,
                    shelf_segments_path,
                    shelf_frame,
                    width=video.width,
                    height=video.height,
                    d_ref=shelf_d_ref,
                )
                if shelf_measured and shelf_segment_set is not None
                else measured_block(
                    shelf_geometry,
                    shelf_line_path,
                    shelf_frame,
                    width=video.width,
                    height=video.height,
                    d_ref=shelf_d_ref,
                )
                if shelf_measured
                else pending_block(
                    shelf_pending_reason or "geometrie d'etagere indisponible"
                )
            ),
            "tracking": tracker_block,
            "reid": {
                "enabled": cfg.reid.enabled,
                "backend": cfg.reid.backend,
                "descriptor_dims": (
                    next(iter(descriptors.values())).dims if descriptors else 0
                ),
                "min_width_px": cfg.reid.min_width_px,
                "min_conf": cfg.reid.min_conf,
                "similarity_threshold": cfg.reid.similarity_threshold,
                "min_gap_s": cfg.reid.min_gap_s,
                "max_gap_s": cfg.reid.max_gap_s,
                "max_distance_norm": cfg.reid.max_distance_norm,
                "time_tau_s": cfg.reid.time_tau_s,
                "weights": {
                    key: round(value, 6)
                    for key, value in cfg.reid.normalized_weights().items()
                },
                "n_tracklets": n_tracklets,
                "n_tracks_with_descriptor": len(descriptors),
                "n_links": len(links),
                "n_visits": len(visits),
                "link_rate": round(link_rate, 6),
                "evaluation_scope": "same_clip",
                "cross_camera_status": "PENDING",
                "metrics_status": "PENDING",
                "metrics_pending_reason": (
                    "aucune paire same-camera annotee : utiliser "
                    "scripts/evaluate_reid.py quand elle existe ; aucun score n'est invente"
                ),
            },
            "m3": {
                "u_max": cfg.fusion.u_max,
                "engaged_belief": cfg.fusion.engaged_belief,
                "decision_margin": cfg.fusion.decision_margin,
                "weights": {
                    key: round(value, 6)
                    for key, value in cfg.fusion.normalized_weights().items()
                },
                "reliability": {
                    key: round(value, 6) for key, value in cfg.fusion.reliability.items()
                },
                **m3_summary,
                "calibration_status": "PENDING",
                "calibration_pending_reason": (
                    "aucune etiquette observation_id,label : AUC et Brier ne sont "
                    "pas mesures ; utiliser scripts/evaluate_m3.py --labels quand "
                    "elle existe ; aucun score n'est invente"
                ),
                "evaluation_scope": "same_clip",
            },
            "config": cfg.model_dump(),
            "config_sha256": hash_json(cfg.model_dump()),
            "processing": {
                "n_frames_processed": n_processed,
                "sample_stride": cfg.sample_stride,
                "fps_source": round(video.fps, 4),
                "fps_effective": round(fps_effective, 4),
                "duration_processed_s": round(n_processed / fps_effective, 3),
                "wall_time_s": round(wall_time, 3),
                "fps_throughput": round(n_processed / wall_time, 3) if wall_time > 0 else 0.0,
                "stage_seconds": {
                    "inputs_and_model": round(stage_inputs_s, 3),
                    "detection_tracking": round(stage_detect_s, 3),
                    "spatial": round(stage_spatial_s, 3),
                    "reid_linkage": round(stage_reid_s, 3),
                    "fusion": round(stage_fusion_s, 3),
                    "artifacts": round(stage_write_s, 3),
                },
            },
            "summary": {
                "n_tracks": total_tracks(observations),
                "n_observations": len(observations),
                "n_segments": {layer: len(segments_by_layer[layer]) for layer in LAYERS},
                "n_track_metrics": len(distances),
                "total_distance_px": round(sum(d.distance_px for d in distances), 3),
                "n_distance_jumps_ignored": sum(d.n_jumps_ignored for d in distances),
                "n_tracklets": n_tracklets,
                "n_links": len(links),
                "n_visits": len(visits),
                "link_rate": round(link_rate, 6),
                "n_engaged_visits": n_engaged_visits,
                "n_decided_visits": n_decided_visits,
                "engagement_rate": round(engagement_rate, 4),
                "mean_belief_e": mean_belief_e,
                "mean_conflict": mean_conflict,
                "m3_observations": m3_summary["n_observations"],
                "m3_agreement_rate": m3_summary["agreement_rate"],
                "m3_indeterminacy_rate": m3_summary["indeterminacy_rate"],
                "m3_high_uncertainty": m3_summary["n_high_uncertainty"],
            },
            "artifacts": {
                "tracks": "tracks.parquet",
                "segments": "segments.parquet",
                "track_metrics": "track_metrics.parquet",
                "zone_metrics_parquet": "zone_metrics.parquet",
                "zone_metrics_csv": "zone_metrics.csv",
                "transitions": "transitions.csv",
                "flow_matrix": "flow_matrix.parquet",
                "events": "events.parquet",
                "reid": "reid.parquet",
                "links": "links.parquet",
                "visits": "visits.parquet",
                "engagement": "engagement.parquet",
                "observations": "observations.parquet",
                "zone_engagement": "zone_engagement.csv",
                "shelf_distance": SHELF_ARTIFACT if shelf_measured else None,
                "heatmap_raw": Path(heatmap_paths["raw"]).name,
                "heatmap_render": Path(heatmap_paths["render"]).name,
                "overlay": "overlay.mp4" if (run_dir / "overlay.mp4").is_file() else None,
                "log": "run.log",
            },
            "environment": environment_block(),
            "versions": package_versions(),
            "evaluation_scope": "same_clip",
            "limitations": LIMITATIONS,
        }
        write_json(manifest, run_dir / "manifest.json")

        log.info(
            "run termine",
            extra={
                "event": "run_end",
                "run_id": resolved_run_id,
                "wall_time_s": round(wall_time, 3),
                "n_tracks": manifest["summary"]["n_tracks"],
            },
        )
        return manifest

    finally:
        if log_handle is not None:
            log_handle.close()


def _aggregate_engagement(
    engagement_df: pd.DataFrame,
    zone_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Agrege la fusion par (couche, zone) et rattache les volumes d'occupation."""
    if engagement_df.empty:
        return pd.DataFrame(
            columns=[
                "layer", "zone_id", "zone_name", "n_tracks", "mean_weighted_score",
                "mean_belief_e", "mean_plausibility_e", "mean_uncertainty",
                "mean_conflict", "n_engaged", "n_not_engaged", "n_undecided",
                "engagement_rate", "decision",
            ]
        )

    rows: list[dict[str, Any]] = []
    for (layer, zone_id), group in engagement_df.groupby(["layer", "zone_id"], sort=True):
        metrics = zone_metrics_df[
            (zone_metrics_df["layer"] == layer) & (zone_metrics_df["zone_id"] == zone_id)
        ]
        zone_name = str(group["zone_name"].iloc[0])
        n_engaged = int((group["decision"] == "engaged").sum())
        n_not_engaged = int((group["decision"] == "not_engaged").sum())
        n_undecided = int((group["decision"] == "undecided").sum())
        decided = n_engaged + n_not_engaged
        engagement_rate = n_engaged / decided if decided else 0.0
        decision = "undecided"
        if n_engaged > n_not_engaged:
            decision = "engaged"
        elif n_not_engaged > n_engaged:
            decision = "not_engaged"

        rows.append(
            {
                "layer": layer,
                "zone_id": int(zone_id),
                "zone_name": zone_name,
                "category": str(metrics["category"].iloc[0]) if not metrics.empty else "",
                "n_tracks": int(group["track_id"].nunique()),
                "total_dwell_s": float(metrics["total_dwell_s"].iloc[0]) if not metrics.empty else 0.0,
                "presence_rate": float(metrics["presence_rate"].iloc[0]) if not metrics.empty else 0.0,
                "mean_weighted_score": float(group["weighted_score"].mean()),
                "mean_belief_e": float(group["belief_e"].mean()),
                "mean_plausibility_e": float(group["plausibility_e"].mean()),
                "mean_uncertainty": float(group["uncertainty"].mean()),
                "mean_conflict": float(group["conflict"].mean()),
                "n_engaged": n_engaged,
                "n_not_engaged": n_not_engaged,
                "n_undecided": n_undecided,
                "engagement_rate": float(engagement_rate),
                "decision": decision,
            }
        )

    result = pd.DataFrame(rows)
    result = result.sort_values(["layer", "zone_id"]).reset_index(drop=True)
    return result


def summarize_manifest(manifest: dict[str, Any]) -> str:
    """Resume lisible d'un manifeste, utilise par la CLI."""
    processing = manifest["processing"]
    summary = manifest["summary"]
    return (
        f"run {manifest['run_id']} | frames={processing['n_frames_processed']} "
        f"| tracks={summary['n_tracks']} | {processing['fps_throughput']} fps "
        f"| wall={processing['wall_time_s']} s"
    )
