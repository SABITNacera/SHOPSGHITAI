"""Linkage post-hoc same-camera de tracklets fragmentes (MS5).

Le linkage ne relie que des tracklets **temporellement disjoints** d'une meme
camera. Chaque arete acceptee est une liaison auditable : similarite
d'apparence, gap temporel, distance de reapparition, zones de depart et
d'arrivee, score final. Aucune identite de personne n'est revendiquee.

Invariants garantis par construction et verifies a l'execution :

- une arete va toujours d'un tracklet anterieur vers un tracklet posterieur,
  donc **aucun cycle** n'est possible ;
- les intervalles ``[start_frame, end_frame]`` de deux tracklets lies ne se
  chevauchent jamais ;
- chaque tracklet a **au plus un successeur** et **au plus un predecesseur** ;
- toutes les entrees de ``tracklets`` apparaissent dans exactement une visite.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from shopsight.perception.reid import cosine_similarity
from shopsight.spatial import Observation, Segment

LINK_METHOD_RAW = "raw"
LINK_METHOD_REID = "reid_gates"
OUTSIDE_NAME = "OUTSIDE"


@dataclass(frozen=True)
class Tracklet:
    """Resume temporel et spatial d'un track brut."""

    track_id: int
    camera_id: str
    start_frame: int
    end_frame: int
    start_ts: float
    end_ts: float
    n_observations: int
    first_x: float
    first_y: float
    last_x: float
    last_y: float
    zone_start: int | None
    zone_end: int | None
    descriptor: np.ndarray | None
    n_descriptor_crops: int

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame + 1


def build_tracklets(
    observations: list[Observation],
    descriptors: dict[int, Any],
    *,
    camera_id: str = "cam0",
) -> list[Tracklet]:
    """Construit un tracklet par identifiant de track, dans l'ordre temporel."""
    grouped: dict[int, list[Observation]] = defaultdict(list)
    for observation in observations:
        grouped[observation.track_id].append(observation)

    tracklets: list[Tracklet] = []
    for track_id in sorted(grouped):
        items = sorted(grouped[track_id], key=lambda item: item.frame_idx)
        first, last = items[0], items[-1]
        descriptor = descriptors.get(track_id)
        vector = (
            np.asarray(descriptor.vector, dtype=np.float64)
            if descriptor is not None and getattr(descriptor, "n_crops", 0) > 0
            else None
        )
        tracklets.append(
            Tracklet(
                track_id=track_id,
                camera_id=camera_id,
                start_frame=first.frame_idx,
                end_frame=last.frame_idx,
                start_ts=first.ts,
                end_ts=last.ts,
                n_observations=len(items),
                first_x=first.x,
                first_y=first.y,
                last_x=last.x,
                last_y=last.y,
                zone_start=first.functional_zone_id,
                zone_end=last.functional_zone_id,
                descriptor=vector,
                n_descriptor_crops=int(getattr(descriptor, "n_crops", 0)) if vector is not None else 0,
            )
        )
    return tracklets


def candidate_links(
    tracklets: list[Tracklet],
    fps_effective: float,
    diag_px: float,
    *,
    similarity_threshold: float = 0.75,
    min_gap_s: float = 0.5,
    max_gap_s: float = 600.0,
    max_distance_norm: float = 0.5,
    time_tau_s: float = 60.0,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Liste les aretes candidates qui passent toutes les portes.

    Une arete ``a -> b`` exige ``a.end_frame < b.start_frame``, un gap dans
    ``[min_gap_s, max_gap_s]``, une distance de reapparition normalisee
    inferieure a ``max_distance_norm`` et une similarite cosinus au moins
    egale a ``similarity_threshold``. Le score agrege est pondere, puis
    normalise par la somme des poids.
    """
    if fps_effective <= 0.0:
        raise ValueError(f"fps_effective invalide : {fps_effective}")
    if diag_px <= 0.0:
        raise ValueError(f"diagonale d'image invalide : {diag_px}")
    if min_gap_s < 0.0 or max_gap_s <= min_gap_s:
        raise ValueError("fenetre de gap invalide")

    normalized = _normalized_weights(weights)
    candidates: list[dict[str, Any]] = []
    ordered = sorted(tracklets, key=lambda item: (item.start_frame, item.end_frame, item.track_id))
    for source in ordered:
        if source.descriptor is None:
            continue
        for target in ordered:
            if target.track_id == source.track_id:
                continue
            if source.end_frame >= target.start_frame:
                continue
            if target.descriptor is None:
                continue
            gap_frames = target.start_frame - source.end_frame - 1
            gap_s = gap_frames / fps_effective
            if gap_s < min_gap_s or gap_s > max_gap_s:
                continue
            distance_px = math.hypot(
                target.first_x - source.last_x,
                target.first_y - source.last_y,
            )
            distance_norm = distance_px / diag_px
            if distance_norm > max_distance_norm:
                continue
            similarity = cosine_similarity(source.descriptor, target.descriptor)
            if similarity < similarity_threshold:
                continue
            time_score = math.exp(-gap_s / time_tau_s)
            space_score = max(0.0, 1.0 - distance_norm)
            score = (
                normalized["similarity"] * similarity
                + normalized["time"] * time_score
                + normalized["distance"] * space_score
            )
            candidates.append(
                {
                    "camera_id": source.camera_id,
                    "from_track": source.track_id,
                    "to_track": target.track_id,
                    "from_start_frame": source.start_frame,
                    "from_end_frame": source.end_frame,
                    "to_start_frame": target.start_frame,
                    "to_end_frame": target.end_frame,
                    "similarity": round(float(similarity), 6),
                    "gap_frames": int(gap_frames),
                    "gap_s": round(float(gap_s), 6),
                    "distance_px": round(float(distance_px), 3),
                    "distance_norm": round(float(distance_norm), 6),
                    "time_score": round(float(time_score), 6),
                    "space_score": round(float(space_score), 6),
                    "score": round(float(score), 6),
                    "from_zone_id": source.zone_end,
                    "to_zone_id": target.zone_start,
                    "method": LINK_METHOD_REID,
                }
            )
    candidates.sort(
        key=lambda row: (
            -row["score"],
            row["from_start_frame"],
            row["to_start_frame"],
            row["from_track"],
            row["to_track"],
        )
    )
    return candidates


def select_links(
    candidates: list[dict[str, Any]],
    *,
    zone_names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Selectionne un matching glouton : un successeur et un predecesseur max.

    Les candidats sont deja tries par score decroissant. Une arete est acceptee
    seulement si ses deux extremites sont encore libres. L'ordre temporel strict
    rend tout cycle impossible ; l'invariant est verifie avant retour.
    """
    names = zone_names or {}
    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    accepted: list[dict[str, Any]] = []
    for candidate in candidates:
        source = int(candidate["from_track"])
        target = int(candidate["to_track"])
        if source in successor or target in predecessor:
            continue
        successor[source] = target
        predecessor[target] = source
        row = dict(candidate)
        row["from_zone_name"] = _zone_name(candidate["from_zone_id"], names)
        row["to_zone_name"] = _zone_name(candidate["to_zone_id"], names)
        _assert_forward(row)
        accepted.append(row)

    accepted.sort(
        key=lambda row: (
            row["from_start_frame"],
            row["from_track"],
            row["to_start_frame"],
            row["to_track"],
        )
    )
    for index, row in enumerate(accepted, start=1):
        row["link_id"] = f"L{index:04d}"
    _assert_acyclic(accepted)
    return accepted


def build_visits(
    tracklets: list[Tracklet],
    links: list[dict[str, Any]],
    segments: list[Segment],
    *,
    camera_id: str = "cam0",
    zone_names: dict[int, str] | None = None,
    layer: str = "functional",
) -> list[dict[str, Any]]:
    """Chaine les tracklets lies et produit une visite par composante connexe."""
    names = zone_names or {}
    by_id = {tracklet.track_id: tracklet for tracklet in tracklets}
    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    score_by_source: dict[int, float] = {}
    for link in links:
        source = int(link["from_track"])
        target = int(link["to_track"])
        if source in successor or target in predecessor:
            raise ValueError(f"liaison invalide : plusieurs aretes pour {source} -> {target}")
        if by_id[source].end_frame >= by_id[target].start_frame:
            raise ValueError(f"chevauchement temporel interdit : {source} -> {target}")
        successor[source] = target
        predecessor[target] = source
        score_by_source[source] = float(link["score"])

    segments_by_track: dict[int, list[Segment]] = defaultdict(list)
    for segment in segments:
        if segment.layer == layer:
            segments_by_track[segment.track_id].append(segment)

    starts = sorted(
        (tracklet for tracklet in tracklets if tracklet.track_id not in predecessor),
        key=lambda item: (item.start_frame, item.track_id),
    )
    visits: list[dict[str, Any]] = []
    covered: set[int] = set()
    for index, first in enumerate(starts, start=1):
        chain = [first]
        covered.add(first.track_id)
        current = first
        while current.track_id in successor:
            next_id = successor[current.track_id]
            if next_id in covered:
                raise RuntimeError(f"cycle detecte autour du track {next_id}")
            current = by_id[next_id]
            chain.append(current)
            covered.add(current.track_id)

        track_ids = [tracklet.track_id for tracklet in chain]
        chain_segments = sorted(
            (
                segment
                for track_id in track_ids
                for segment in segments_by_track.get(track_id, [])
            ),
            key=lambda segment: (segment.start_frame, segment.zone_id),
        )
        zone_sequence = [names.get(segment.zone_id, str(segment.zone_id)) for segment in chain_segments]
        revisit_count = len(zone_sequence) - len(set(zone_sequence))
        visit_scores = [score_by_source[tracklet.track_id] for tracklet in chain[:-1]]
        visits.append(
            {
                "visit_id": f"V{index:04d}",
                "camera_id": camera_id,
                "track_uids": track_ids,
                "n_tracklets": len(chain),
                "n_observations": sum(tracklet.n_observations for tracklet in chain),
                "start_frame": first.start_frame,
                "end_frame": chain[-1].end_frame,
                "start_ts": first.start_ts,
                "end_ts": chain[-1].end_ts,
                "start_ts_ms": int(round(first.start_ts * 1000.0)),
                "end_ts_ms": int(round(chain[-1].end_ts * 1000.0)),
                "zone_sequence": zone_sequence,
                "revisit_count": revisit_count,
                "link_confidence": round(min(visit_scores), 6) if visit_scores else None,
                "link_method": LINK_METHOD_RAW if len(chain) == 1 else LINK_METHOD_REID,
            }
        )

    if covered != set(by_id):
        missing = sorted(set(by_id) - covered)
        raise RuntimeError(f"tracklets non couverts par les visites : {missing}")
    _assert_visits(visits, tracklets, links)
    return visits


def _normalized_weights(weights: dict[str, float] | None) -> dict[str, float]:
    raw = weights or {"similarity": 0.70, "time": 0.20, "distance": 0.10}
    missing = {"similarity", "time", "distance"} - set(raw)
    if missing:
        raise ValueError(f"poids de liaison manquants : {sorted(missing)}")
    total = float(raw["similarity"] + raw["time"] + raw["distance"])
    if total <= 0.0:
        raise ValueError("la somme des poids de liaison doit etre strictement positive")
    if any(float(value) < 0.0 for value in raw.values()):
        raise ValueError("un poids de liaison est negatif")
    return {key: float(value) / total for key, value in raw.items()}


def _zone_name(zone_id: Any, names: dict[int, str]) -> str:
    if zone_id is None:
        return OUTSIDE_NAME
    return names.get(int(zone_id), str(zone_id))


def _assert_forward(link: dict[str, Any]) -> None:
    if int(link["from_end_frame"]) >= int(link["to_start_frame"]):
        raise ValueError(
            f"liaison non temporelle : {link['from_track']} -> {link['to_track']}"
        )


def _assert_acyclic(links: list[dict[str, Any]]) -> None:
    successor: dict[int, int] = {}
    for link in links:
        source = int(link["from_track"])
        if source in successor:
            raise ValueError(f"plusieurs successeurs pour le track {source}")
        successor[source] = int(link["to_track"])
    for start in successor:
        seen = {start}
        current = start
        while current in successor:
            current = successor[current]
            if current in seen:
                raise RuntimeError(f"cycle de liaison detecte depuis {start}")
            seen.add(current)


def _assert_visits(
    visits: list[dict[str, Any]],
    tracklets: list[Tracklet],
    links: list[dict[str, Any]],
) -> None:
    by_id = {tracklet.track_id: tracklet for tracklet in tracklets}
    seen_tracklets: set[int] = set()
    for visit in visits:
        ids = [int(value) for value in visit["track_uids"]]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"tracklet duplique dans la visite {visit['visit_id']}")
        seen_tracklets.update(ids)
        ordered = [by_id[track_id] for track_id in ids]
        for previous, current in zip(ordered, ordered[1:], strict=False):
            if previous.end_frame >= current.start_frame:
                raise RuntimeError(
                    f"chevauchement temporel dans {visit['visit_id']} : "
                    f"{previous.track_id} / {current.track_id}"
                )
    if seen_tracklets != set(by_id):
        raise RuntimeError("toutes les tracklets ne sont pas couvertes par une visite")
    if len(links) > len(tracklets):
        raise RuntimeError("plus de liaisons que de tracklets")
