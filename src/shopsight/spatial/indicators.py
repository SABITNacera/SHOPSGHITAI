"""Segments de visite, indicateurs par zone, evenements et matrice de flux.

Toutes les durees sont derivees du **temps video** (``frame_idx / fps``), jamais
de l'horloge murale : les runs sont donc reproductibles. Aucune distance n'est
convertie en metres : le produit ne dispose pas de calibration metrique.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace

import numpy as np

from shopsight.spatial.zones import Observation
from shopsight.zones import Layer, ZoneSet

#: Types d'evenements de zone, dans l'ordre de tri a frame egale.
#: ``end_of_clip`` signale un track encore present dans la zone a sa derniere
#: observation : ce n'est **pas** une sortie observee.
EVENT_TYPES: tuple[str, ...] = ("enter", "gap", "exit", "end_of_clip")


@dataclass(frozen=True)
class Segment:
    """Portion continue de presence d'un track dans une zone."""

    layer: str
    zone_id: int
    track_id: int
    start_frame: int
    end_frame: int
    start_ts: float
    end_ts: float
    n_frames: int
    dwell_s: float
    mean_dist_norm: float
    revisit: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_segments(
    observations: list[Observation],
    zone_set: ZoneSet,
    layer: Layer,
    fps_effective: float,
    max_gap_frames: int = 0,
    min_revisit_absence_s: float = 0.0,
) -> list[Segment]:
    """Decoupe les observations en segments de visite continus par (track, zone).

    Un segment est marque ``revisit`` quand le meme track etait deja present
    dans cette zone et que l'absence entre les deux visites atteint
    ``min_revisit_absence_s``. Une oscillation courte n'est donc pas une
    revisite.
    """
    if fps_effective <= 0:
        raise ValueError(f"fps_effective invalide : {fps_effective}")
    if max_gap_frames < 0:
        raise ValueError(f"max_gap_frames invalide : {max_gap_frames}")
    if min_revisit_absence_s < 0.0:
        raise ValueError(f"min_revisit_absence_s invalide : {min_revisit_absence_s}")

    per_track: dict[int, list[Observation]] = defaultdict(list)
    for obs in observations:
        if obs.zone_for(layer) is not None:
            per_track[obs.track_id].append(obs)

    segments: list[Segment] = []
    for track_id, items in per_track.items():
        items.sort(key=lambda item: item.frame_idx)
        current: list[Observation] = []
        for obs in items:
            if current:
                same_zone = obs.zone_for(layer) == current[-1].zone_for(layer)
                contiguous = (obs.frame_idx - current[-1].frame_idx) <= (max_gap_frames + 1)
                if same_zone and contiguous:
                    current.append(obs)
                    continue
                segment = _make_segment(current, layer, zone_set, track_id, fps_effective)
                if segment is not None:
                    segments.append(segment)
                current = []
            current.append(obs)
        segment = _make_segment(current, layer, zone_set, track_id, fps_effective)
        if segment is not None:
            segments.append(segment)

    segments.sort(key=lambda seg: (seg.track_id, seg.start_frame))
    _mark_revisits(segments, fps_effective, min_revisit_absence_s)
    return segments


def _mark_revisits(
    segments: list[Segment],
    fps_effective: float,
    min_revisit_absence_s: float,
) -> None:
    """Marque les retours dans une zone apres une absence suffisante.

    Les segments sont deja tries par ``(track_id, start_frame)``. L'absence
    entre deux visites est mesuree en temps video, en retirant la frame de fin
    de la visite precedente : deux visites consecutives sans frame intermediaire
    ont une absence nulle.
    """
    last_end_ts: dict[tuple[int, int], float] = {}
    for index, segment in enumerate(segments):
        key = (segment.track_id, segment.zone_id)
        previous_end = last_end_ts.get(key)
        if previous_end is not None:
            absence_s = segment.start_ts - previous_end - 1.0 / fps_effective
            if absence_s >= min_revisit_absence_s:
                segments[index] = replace(segment, revisit=True)
        last_end_ts[key] = segment.end_ts


def _make_segment(
    current: list[Observation],
    layer: Layer,
    zone_set: ZoneSet,
    track_id: int,
    fps_effective: float,
) -> Segment | None:
    """Convertit une suite continue d'observations en segment, si non vide."""
    if not current:
        return None
    zone_id = current[0].zone_for(layer)
    assert zone_id is not None
    zone = zone_set.get(layer, zone_id)
    dists = [zone.distance_to_centroid(o.x, o.y) / zone.radius for o in current]
    return Segment(
        layer=layer,
        zone_id=zone_id,
        track_id=track_id,
        start_frame=current[0].frame_idx,
        end_frame=current[-1].frame_idx,
        start_ts=current[0].ts,
        end_ts=current[-1].ts,
        n_frames=len(current),
        dwell_s=len(current) / fps_effective,
        mean_dist_norm=float(np.mean(dists)),
    )


def zone_metrics(
    observations: list[Observation],
    segments: list[Segment],
    zone_set: ZoneSet,
    layer: Layer,
    n_frames_processed: int,
) -> list[dict[str, object]]:
    """Indicateurs par zone pour une couche donnee."""
    if n_frames_processed <= 0:
        raise ValueError("n_frames_processed doit etre positif")

    seg_by_zone: dict[int, list[Segment]] = defaultdict(list)
    for segment in segments:
        seg_by_zone[segment.zone_id].append(segment)

    frames_by_zone: dict[int, set[int]] = defaultdict(set)
    tracks_by_zone: dict[int, set[int]] = defaultdict(set)
    for obs in observations:
        zone_id = obs.zone_for(layer)
        if zone_id is None:
            continue
        frames_by_zone[zone_id].add(obs.frame_idx)
        tracks_by_zone[zone_id].add(obs.track_id)

    rows: list[dict[str, object]] = []
    for zone in sorted(zone_set.by_layer(layer), key=lambda z: z.zone_id):
        zone_segments = seg_by_zone.get(zone.zone_id, [])
        dwells = np.array([s.dwell_s for s in zone_segments], dtype=float)
        revisits = sum(1 for segment in zone_segments if segment.revisit)
        rows.append(
            {
                "layer": layer,
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "category": zone.category,
                "n_tracks": len(tracks_by_zone.get(zone.zone_id, set())),
                "n_visits": len(zone_segments),
                "total_dwell_s": float(dwells.sum()) if dwells.size else 0.0,
                "mean_dwell_s": float(dwells.mean()) if dwells.size else 0.0,
                "median_dwell_s": float(np.median(dwells)) if dwells.size else 0.0,
                "p90_dwell_s": float(np.percentile(dwells, 90)) if dwells.size else 0.0,
                "max_dwell_s": float(dwells.max()) if dwells.size else 0.0,
                "presence_rate": len(frames_by_zone.get(zone.zone_id, set())) / n_frames_processed,
                "revisits": revisits,
                "area_px": zone.area,
            }
        )
    return rows


def zone_transitions(segments: list[Segment], layer: Layer) -> list[dict[str, object]]:
    """Compte les transitions entre zones consecutives d'un meme track."""
    per_track: dict[int, list[Segment]] = defaultdict(list)
    for segment in segments:
        if segment.layer == layer:
            per_track[segment.track_id].append(segment)

    counts: dict[tuple[int | None, int], int] = defaultdict(int)
    for items in per_track.values():
        items.sort(key=lambda seg: seg.start_frame)
        previous: int | None = None
        for index, segment in enumerate(items):
            if index == 0:
                previous = None
            counts[(previous, segment.zone_id)] += 1
            previous = segment.zone_id

    rows = [
        {"layer": layer, "from_zone": src, "to_zone": dst, "count": count}
        for (src, dst), count in counts.items()
    ]
    rows.sort(key=lambda row: (-int(row["count"]), str(row["from_zone"]), int(row["to_zone"])))
    return rows


def flow_matrix(
    segments: list[Segment],
    layer: Layer,
    zone_set: ZoneSet,
) -> list[dict[str, object]]:
    """Matrice de flux zone -> zone, en format long et nomme.

    Chaque ligne est une arete observee : ``from_zone`` vaut ``None`` pour une
    entree depuis l'exterieur. ``share_from_origin`` est la part de cette arete
    dans les sorties de la zone d'origine (0 quand l'origine n'a aucune sortie).
    Le format long est prefere a une matrice large parce qu'il reste lisible et
    testable quand une zone n'a aucun flux.
    """
    rows: list[dict[str, object]] = []
    for transition in zone_transitions(segments, layer):
        source = transition["from_zone"]
        destination = transition["to_zone"]
        rows.append(
            {
                "layer": layer,
                "from_zone": source,
                "from_zone_name": (
                    "OUTSIDE" if source is None else zone_set.get(layer, int(source)).name
                ),
                "to_zone": destination,
                "to_zone_name": zone_set.get(layer, int(destination)).name,
                "count": int(transition["count"]),
            }
        )

    totals: dict[int | None, int] = defaultdict(int)
    for row in rows:
        totals[row["from_zone"]] += int(row["count"])
    for row in rows:
        origin_total = totals[row["from_zone"]]
        row["share_from_origin"] = (
            round(int(row["count"]) / origin_total, 6) if origin_total else 0.0
        )
    return rows


def zone_events(
    observations: list[Observation],
    segments: list[Segment],
    zone_set: ZoneSet,
    layer: Layer,
) -> list[dict[str, object]]:
    """Evenements de zone deduits des segments, sans inventer de sortie.

    - ``enter`` a la premiere frame du segment ;
    - ``exit`` a la derniere frame du segment quand le track est encore observe
      ensuite et a change d'etat pour cette couche ;
    - ``gap`` quand le track reapparait dans la **meme** zone apres une
      interruption : ce n'est pas une sortie observee ;
    - ``end_of_clip`` quand le track n'est plus observe apres le segment : la
      visite reste ouverte, aucune sortie n'est affirmee.

    La frame de ``exit`` est la derniere frame observee dans la zone. Le dwell
    d'un segment vaut donc ``(exit_frame - enter_frame + 1) / fps``.
    """
    by_track: dict[int, list[Observation]] = defaultdict(list)
    for observation in observations:
        by_track[observation.track_id].append(observation)
    for items in by_track.values():
        items.sort(key=lambda item: item.frame_idx)

    rows: list[dict[str, object]] = []
    for segment in sorted(
        (item for item in segments if item.layer == layer),
        key=lambda item: (item.track_id, item.start_frame),
    ):
        zone_name = zone_set.get(layer, segment.zone_id).name
        rows.append(
            {
                "layer": layer,
                "track_id": segment.track_id,
                "zone_id": segment.zone_id,
                "zone_name": zone_name,
                "event": "enter",
                "frame_idx": segment.start_frame,
                "ts": segment.start_ts,
            }
        )

        later = next(
            (
                observation
                for observation in by_track[segment.track_id]
                if observation.frame_idx > segment.end_frame
            ),
            None,
        )
        if later is None:
            event = "end_of_clip"
        elif later.zone_for(layer) == segment.zone_id:
            event = "gap"
        else:
            event = "exit"
        rows.append(
            {
                "layer": layer,
                "track_id": segment.track_id,
                "zone_id": segment.zone_id,
                "zone_name": zone_name,
                "event": event,
                "frame_idx": segment.end_frame,
                "ts": segment.end_ts,
            }
        )

    order = {name: index for index, name in enumerate(EVENT_TYPES)}
    rows.sort(
        key=lambda row: (
            str(row["layer"]),
            int(row["track_id"]),
            int(row["frame_idx"]),
            order[str(row["event"])],
        )
    )
    return rows


def segment_evidence(
    segments: list[Segment],
    zone_set: ZoneSet,
    layer: Layer,
    tau_dwell_s: float,
    reach_k: float,
) -> list[dict[str, object]]:
    """Agrege les segments par (track, zone) et calcule les evidences brutes.

    - ``v_T`` : saturation temporelle ``t / (t + tau)`` ;
    - ``v_D`` : proximite au centre, ``exp(-k * d_norm)`` ;
    - ``v_V`` : effet des revisites, ``1 - exp(-revisits)``.
    """
    grouped: dict[tuple[int, int], list[Segment]] = defaultdict(list)
    for segment in segments:
        if segment.layer == layer:
            grouped[(segment.track_id, segment.zone_id)].append(segment)

    rows: list[dict[str, object]] = []
    for (track_id, zone_id), items in sorted(grouped.items()):
        zone = zone_set.get(layer, zone_id)
        dwell = float(sum(item.dwell_s for item in items))
        visits = len(items)
        revisits = sum(1 for item in items if item.revisit)
        mean_dist = float(np.mean([item.mean_dist_norm for item in items]))
        rows.append(
            {
                "layer": layer,
                "zone_id": zone_id,
                "zone_name": zone.name,
                "track_id": track_id,
                "dwell_s": dwell,
                "n_visits": visits,
                "revisits": revisits,
                "mean_dist_norm": mean_dist,
                "v_T": dwell / (dwell + tau_dwell_s) if dwell > 0 else 0.0,
                "v_D": float(np.exp(-reach_k * mean_dist)),
                "v_V": 1.0 - float(np.exp(-float(revisits))),
            }
        )
    return rows


def total_tracks(observations: list[Observation]) -> int:
    return len({obs.track_id for obs in observations})
