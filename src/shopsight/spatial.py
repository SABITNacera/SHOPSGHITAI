"""Construction des observations, segments de visite et indicateurs par zone.

Toutes les durees sont derivees du **temps video** (``frame_idx / fps``), jamais
de l'horloge murale : les runs sont donc reproductibles.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np

from shopsight.zones import LAYERS, Layer, ZoneSet

#: Tolerance de continuite : un track peut manquer quelques frames sans que le
#: segment de visite soit coupe (occlusion courte, detection intermittente).


@dataclass(frozen=True)
class Observation:
    """Position d'un track dans une frame, avec sa zone par couche."""

    frame_idx: int
    ts: float
    track_id: int
    x: float
    y: float
    functional_zone_id: int | None
    commercial_zone_id: int | None

    def zone_for(self, layer: Layer) -> int | None:
        return self.functional_zone_id if layer == "functional" else self.commercial_zone_id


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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assign_zones(
    frames: Iterable[tuple[int, float, list[tuple[int, float, float]]]],
    zone_set: ZoneSet,
    hysteresis_px: float = 0.0,
) -> list[Observation]:
    """Associe une zone (par couche) a chaque point de pied.

    ``frames`` fournit ``(frame_idx, ts, [(track_id, x, y), ...])`` dans l'ordre
    chronologique. L'hysteresis conserve la zone precedente tant que le point
    reste dans le polygone dilate.
    """
    previous: dict[int, dict[str, int | None]] = defaultdict(
        lambda: {"functional": None, "commercial": None}
    )
    observations: list[Observation] = []

    for frame_idx, ts, points in frames:
        for track_id, x, y in points:
            resolved: dict[str, int | None] = {}
            for layer in LAYERS:
                resolved[layer] = zone_set.resolve(
                    x,
                    y,
                    layer,
                    previous_id=previous[track_id][layer],
                    hysteresis_px=hysteresis_px,
                )
            previous[track_id] = resolved
            observations.append(
                Observation(
                    frame_idx=frame_idx,
                    ts=ts,
                    track_id=track_id,
                    x=x,
                    y=y,
                    functional_zone_id=resolved["functional"],
                    commercial_zone_id=resolved["commercial"],
                )
            )
    return observations


def build_segments(
    observations: list[Observation],
    zone_set: ZoneSet,
    layer: Layer,
    fps_effective: float,
    max_gap_frames: int = 0,
) -> list[Segment]:
    """Decoupe les observations en segments de visite continus par (track, zone)."""
    if fps_effective <= 0:
        raise ValueError(f"fps_effective invalide : {fps_effective}")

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
    return segments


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
        visits_per_track: dict[int, int] = defaultdict(int)
        for segment in zone_segments:
            visits_per_track[segment.track_id] += 1
        revisits = sum(max(0, count - 1) for count in visits_per_track.values())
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
        revisits = max(0, visits - 1)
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
