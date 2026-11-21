"""Chargement et filtrage des artefacts du dashboard (sans Streamlit).

Le dashboard ne recalcule jamais le pipeline : il lit des artefacts deja
valides. Ce module isole la partie testable sans interface :

- chargement tolerant aux artefacts absents ou illisibles ;
- filtres ``video_id``, couche, categorie, zone, decision, accord ;
- normalisation M3 (``observations.parquet`` prioritaire, repli
  ``engagement.parquet``) ;
- lecture de la heatmap brute (points de pied).

Aucune image de personne, aucun crop et aucun champ biometrique n'est lu ou
expose : seules des tables agregees et une matrice de densite sont manipulees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shopsight.artifacts import read_json, read_table
from shopsight.fusion import agreement as decision_agreement
from shopsight.fusion import short_decision, weighted_decision
from shopsight.heatmap import load_heatmap as read_heatmap_npz

MANIFEST = "manifest.json"

#: Artefacts requis par au moins une vue. Les absences sont signalees, jamais
#: remplacees par une valeur inventee.
ARTIFACTS: dict[str, str] = {
    "tracks": "tracks.parquet",
    "segments": "segments.parquet",
    "zone_metrics": "zone_metrics.parquet",
    "flow_matrix": "flow_matrix.parquet",
    "events": "events.parquet",
    "engagement": "engagement.parquet",
    "observations": "observations.parquet",
    "visits": "visits.parquet",
    "zone_engagement": "zone_engagement.csv",
    "transitions": "transitions.csv",
}

#: Artefacts optionnels : leur absence degrade une vue sans bloquer les autres.
OPTIONAL_ARTIFACTS: dict[str, str] = {
    "heatmap_raw": "heatmap.npz",
    "heatmap_render": "heatmap.png",
}

#: Tables optionnelles produites par le decoupage personnel. Leur absence est
#: silencieuse : un run anterieur au flag ``employee_zone`` reste lisible.
OPTIONAL_TABLES: dict[str, str] = {
    "zone_metrics_customer": "zone_metrics_customer.parquet",
    "employee_tracks": "employee_tracks.parquet",
}

#: Fragments interdits dans les noms de colonnes : aucune PII brute n'est admise.
FORBIDDEN_COLUMN_PARTS: tuple[str, ...] = (
    "face",
    "crop",
    "image",
    "biometric",
    "embedding",
    "person_patch",
)

M3_COLUMNS = [
    "observation_id",
    "layer",
    "zone_id",
    "zone_name",
    "category",
    "track_uid",
    "visit_id",
    "weighted_score",
    "weighted_decision",
    "dst_belief",
    "dst_plausibility",
    "dst_uncertainty",
    "dst_conflict",
    "decision",
    "agreement",
]

ZONE_COLUMNS = [
    "zone_name",
    "category",
    "n_tracks",
    "n_visits",
    "total_dwell_s",
    "mean_dwell_s",
    "median_dwell_s",
    "presence_rate",
    "revisits",
]

#: Libelle affiche de ``n_tracks`` : un track peut apparaitre dans plusieurs
#: zones, ces compteurs ne sont donc pas additifs.
ZONE_N_TRACKS_LABEL = "Tracks par zone"

#: Libelle du KPI de reconciliation avec le total du run (D-31, inchange).
TRACKS_IN_ZONES_LABEL = "Tracks detected in the areas"

#: Libelle du nouveau KPI de reconciliation, au calcul dedie (D-32).
TRACKS_OBSERVED_IN_ZONE_LABEL = "Tracks observés dans au moins une zone"


@dataclass(frozen=True)
class RunData:
    """Contenu d'un run, charge sans lever d'exception pour un artefact absent."""

    root: Path
    manifest: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    missing: tuple[str, ...] = ()

    def table(self, name: str) -> pd.DataFrame:
        frame = self.tables.get(name)
        return frame if frame is not None else pd.DataFrame()

    def artifact_path(self, name: str) -> Path:
        filename = (
            ARTIFACTS.get(name)
            or OPTIONAL_ARTIFACTS.get(name)
            or OPTIONAL_TABLES.get(name)
        )
        if filename is None:
            raise KeyError(f"artefact inconnu : {name}")
        return self.root / filename

    def has(self, name: str) -> bool:
        frame = self.table(name)
        return not frame.empty


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / MANIFEST
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def load_run(run_dir: str | Path) -> RunData:
    """Charge un run ; les fichiers absents ou illisibles sont listes dans ``missing``."""
    root = Path(run_dir)
    manifest = _load_manifest(root)
    missing: list[str] = []
    if not manifest:
        missing.append("manifest")

    tables: dict[str, pd.DataFrame] = {}
    for name, filename in ARTIFACTS.items():
        path = root / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
            tables[name] = pd.DataFrame()
            continue
        try:
            tables[name] = read_table(path)
        except Exception:  # frontiere de lecture : on isole l'artefact fautif
            missing.append(f"{name} (illisible)")
            tables[name] = pd.DataFrame()

    for name, filename in OPTIONAL_TABLES.items():
        path = root / filename
        if not path.is_file() or path.stat().st_size == 0:
            tables[name] = pd.DataFrame()
            continue
        try:
            tables[name] = read_table(path)
        except Exception:
            tables[name] = pd.DataFrame()

    return RunData(root=root, manifest=manifest, tables=tables, missing=tuple(missing))


def available_runs(runs_root: str | Path) -> list[str]:
    root = Path(runs_root)
    if not root.is_dir():
        return []
    return sorted(
        [str(path) for path in root.iterdir() if (path / MANIFEST).is_file()],
        reverse=True,
    )


def default_index(runs: list[str], default_run: str | None) -> int:
    """Index du run demande, sinon 0 (liste triee du plus recent au plus ancien)."""
    return runs.index(default_run) if default_run in runs else 0


def m3_thresholds(manifest: dict[str, Any]) -> tuple[float, float]:
    """Seuils ``(engaged_belief, decision_margin)`` utilises par le run.

    Priorite au bloc ``m3`` (valeurs effectivement appliquees), puis a
    ``config.fusion``, puis aux valeurs par defaut du produit. Aucun seuil
    n'est devine : les valeurs par defaut sont celles de ``FusionConfig``.
    """
    m3 = manifest.get("m3")
    config = manifest.get("config")
    fusion = config.get("fusion") if isinstance(config, dict) else None
    for source in (m3, fusion):
        if not isinstance(source, dict):
            continue
        threshold = source.get("engaged_belief")
        margin = source.get("decision_margin")
        if threshold is not None and margin is not None:
            return float(threshold), float(margin)
    threshold = m3.get("engaged_belief") if isinstance(m3, dict) else None
    margin = m3.get("decision_margin") if isinstance(m3, dict) else None
    return float(threshold if threshold is not None else 0.50), float(
        margin if margin is not None else 0.10
    )


def video_id(manifest: dict[str, Any]) -> str:
    """Identifiant lisible et stable de la video source d'un run."""
    video = manifest.get("video")
    payload = video if isinstance(video, dict) else {}
    path = payload.get("path")
    name = Path(str(path)).name if path else "video_inconnue"
    sha = payload.get("sha256")
    return f"{name} ({str(sha)[:8]})" if sha else name


def video_options(run_dirs: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    """Groupe les runs par ``video_id`` pour le filtre video de la barre laterale."""
    options: dict[str, list[str]] = {}
    for run_dir in run_dirs:
        manifest = _load_manifest(Path(run_dir))
        options.setdefault(video_id(manifest), []).append(str(run_dir))
    return {key: sorted(values) for key, values in sorted(options.items())}


def choices(frame: pd.DataFrame, column: str) -> list[str]:
    if frame.empty or column not in frame.columns:
        return []
    return sorted(str(value) for value in frame[column].dropna().unique())


def select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Sous-ensemble de colonnes presentes, sans erreur si une colonne manque."""
    present = [column for column in columns if column in frame.columns]
    return frame[present].copy()


def display_zone_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Colonnes de la vue Zones, avec ``n_tracks`` renomme pour l'affichage."""
    return select_columns(frame, ZONE_COLUMNS).rename(
        columns={"n_tracks": ZONE_N_TRACKS_LABEL}
    )


def tracks_in_zones(observations: pd.DataFrame) -> int | None:
    """Tracks distincts vus dans au moins une zone, toutes couches confondues.

    Lit ``observations.parquet`` (une ligne par couche, zone et track). Les
    tracks jamais rattaches a une zone n'y figurent pas : l'ecart avec le total
    du run est donc normal. Retourne ``None`` si l'artefact est absent, vide ou
    sans identifiant exploitable ; aucun chiffre n'est invente.
    """
    if observations.empty or "track_uid" not in observations.columns:
        return None
    frame = observations
    if "is_employee" in frame.columns:
        frame = frame[~frame["is_employee"].astype(bool)]
    track_uids = frame["track_uid"].dropna()
    if track_uids.empty:
        return None
    return int(track_uids.nunique())


def tracks_observed_in_zone(observations: pd.DataFrame) -> int | None:
    """Tracks distincts avec au moins une observation en zone valide.

    Une zone est valide si ``layer`` et ``zone_id`` sont renseignes ; les runs
    anciens sans ``zone_id`` utilisent ``zone_name`` en repli. Le comptage est
    distinct par ``track_uid`` et exclut le personnel. Un artefact vide ou sans
    observation zonee donne ``0`` ; ``None`` est reserve a une donnee sans
    identifiant de piste exploitable, pour ne pas inventer de chiffre.

    Un track n'est pas une identite de personne : ce KPI n'est ni un nombre de
    clients uniques, ni une mesure de la precision du Re-ID.
    """
    if "track_uid" not in observations.columns:
        return None
    if observations.empty:
        return 0
    frame = observations
    if "is_employee" in frame.columns:
        frame = frame[~frame["is_employee"].astype(bool)]
    if frame.empty:
        return 0
    if frame["track_uid"].dropna().empty:
        return None
    zone_column = "zone_id" if "zone_id" in frame.columns else "zone_name"
    if "layer" not in frame.columns or zone_column not in frame.columns:
        return 0
    valid_zone = frame["layer"].notna() & frame[zone_column].notna()
    return int(frame.loc[valid_zone, "track_uid"].nunique())


def employee_track_ids(data: RunData) -> set[int]:
    """Identifiants employes, d'abord depuis l'artefact dédié."""
    frame = data.table("employee_tracks")
    if not frame.empty and "track_uid" in frame.columns:
        return {
            int(value) for value in frame["track_uid"].dropna().unique()
        }
    observations = data.table("observations")
    if observations.empty or "is_employee" not in observations.columns:
        return set()
    return {
        int(value)
        for value in observations.loc[
            observations["is_employee"].astype(bool), "track_uid"
        ].dropna().unique()
    }


def customer_observations(data: RunData) -> pd.DataFrame:
    """Observations clients : les pistes employes sont retirees de la vue."""
    frame = data.table("observations")
    if frame.empty:
        return frame.copy()
    if "is_employee" in frame.columns:
        return frame[~frame["is_employee"].astype(bool)].copy()
    identifiers = employee_track_ids(data)
    if not identifiers or "track_uid" not in frame.columns:
        return frame.copy()
    return frame[~frame["track_uid"].isin(identifiers)].copy()


def customer_zone_metrics(data: RunData) -> tuple[pd.DataFrame, str]:
    """Table des zones clients et sa provenance (``artifact`` ou ``all``)."""
    customer = data.table("zone_metrics_customer")
    if not customer.empty:
        return customer, "artifact"
    return data.table("zone_metrics"), "all"


def employee_summary(data: RunData) -> dict[str, Any]:
    """Compteur employe et score d'engagement moyen par zone designee."""
    summary: dict[str, Any] = {"n_tracks": 0, "mean_score": None, "zones": []}
    frame = data.table("employee_tracks")
    if frame.empty:
        observations = data.table("observations")
        if observations.empty or "is_employee" not in observations.columns:
            return summary
        frame = observations[observations["is_employee"].astype(bool)].copy()
        if frame.empty:
            return summary
        frame["employee_zone_name"] = frame.get("zone_name", "zone")
        frame["mean_weighted_score"] = frame.get("weighted_score", np.nan)

    if "track_uid" not in frame.columns:
        return summary
    summary["n_tracks"] = int(frame["track_uid"].nunique())
    if "mean_weighted_score" in frame.columns:
        scores = pd.to_numeric(frame["mean_weighted_score"], errors="coerce").dropna()
        summary["mean_score"] = round(float(scores.mean()), 6) if not scores.empty else None

    group_columns = [
        column for column in ("employee_zone_name", "layer", "zone_id")
        if column in frame.columns
    ]
    if not group_columns:
        return summary
    zones: list[dict[str, Any]] = []
    for key, group in frame.groupby(group_columns, sort=True):
        label = key[0] if isinstance(key, tuple) else key
        scores = pd.to_numeric(group["mean_weighted_score"], errors="coerce").dropna() \
            if "mean_weighted_score" in group.columns else pd.Series(dtype=float)
        zones.append(
            {
                "zone_name": str(label),
                "n_tracks": int(group["track_uid"].nunique()),
                "mean_score": round(float(scores.mean()), 6) if not scores.empty else None,
            }
        )
    summary["zones"] = zones
    return summary


def customer_engagement_rate(data: RunData) -> float | None:
    """Taux d'engagement calcule sur les clients, jamais sur le personnel."""
    frame = customer_observations(data)
    if frame.empty or "decision" not in frame.columns:
        return None
    decided = frame[frame["decision"].isin(("E", "not_E"))]
    if decided.empty:
        return 0.0
    return float((decided["decision"] == "E").mean())


def filter_metrics(
    metrics: pd.DataFrame,
    *,
    layer: str | None = None,
    category: str | None = None,
    zone: str | int | None = None,
) -> pd.DataFrame:
    if metrics.empty:
        return metrics.copy()
    frame = metrics
    if layer and "layer" in frame.columns:
        frame = frame[frame["layer"] == layer]
    if category and "category" in frame.columns:
        frame = frame[frame["category"] == category]
    if zone is not None and zone != "Toutes":
        if isinstance(zone, int) and "zone_id" in frame.columns:
            frame = frame[frame["zone_id"] == zone]
        elif "zone_name" in frame.columns:
            frame = frame[frame["zone_name"] == zone]
    return frame.reset_index(drop=True)


def zone_names(metrics: pd.DataFrame, layer: str | None = None) -> list[str]:
    return choices(filter_metrics(metrics, layer=layer), "zone_name")


def attach_categories(frame: pd.DataFrame, zone_metrics: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ``category`` depuis ``zone_metrics`` si elle n'existe pas deja."""
    if frame.empty or "category" in frame.columns:
        return frame
    if zone_metrics.empty or not {"layer", "zone_id", "category"} <= set(zone_metrics.columns):
        return frame
    mapping = zone_metrics[["layer", "zone_id", "category"]].drop_duplicates()
    return frame.merge(mapping, on=["layer", "zone_id"], how="left")


def normalize_m3(
    observations: pd.DataFrame,
    engagement: pd.DataFrame,
    *,
    threshold: float = 0.50,
    margin: float = 0.10,
) -> tuple[pd.DataFrame, str]:
    """Retourne une table M3 normalisee et sa provenance.

    ``observations.parquet`` est le contrat canonique. En son absence, le repli
    ``engagement.parquet`` recalcule les codes compacts et l'accord avec les
    memes fonctions que le pipeline : aucune decision n'est reinventee.
    """
    if not observations.empty and {"weighted_decision", "decision"} <= set(observations.columns):
        return observations.copy(), "observations"
    if engagement.empty:
        return pd.DataFrame(), "absent"

    required = {
        "track_id",
        "weighted_score",
        "decision",
        "belief_e",
        "plausibility_e",
        "uncertainty",
        "conflict",
    }
    if not required <= set(engagement.columns):
        return pd.DataFrame(), "absent"

    frame = engagement.rename(
        columns={
            "track_id": "track_uid",
            "belief_e": "dst_belief",
            "plausibility_e": "dst_plausibility",
            "uncertainty": "dst_uncertainty",
            "conflict": "dst_conflict",
        }
    ).copy()
    dst_long = frame["decision"].astype(str)
    weighted_long = [
        weighted_decision(float(score), threshold, margin)
        for score in frame["weighted_score"].astype(float)
    ]
    frame["weighted_decision"] = [short_decision(value) for value in weighted_long]
    frame["decision"] = dst_long.map(short_decision)
    frame["agreement"] = [
        decision_agreement(weighted, dst)
        for weighted, dst in zip(weighted_long, dst_long, strict=True)
    ]
    return frame, "engagement"


def filter_m3(
    frame: pd.DataFrame,
    zone_metrics: pd.DataFrame | None = None,
    *,
    layer: str | None = None,
    category: str | None = None,
    zone: str | int | None = None,
    decision: str | None = None,
    agreement: str | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    filtered = attach_categories(frame, zone_metrics if zone_metrics is not None else pd.DataFrame())
    if layer and "layer" in filtered.columns:
        filtered = filtered[filtered["layer"] == layer]
    if category and category != "Toutes":
        if "category" not in filtered.columns:
            return filtered.iloc[0:0].copy()
        filtered = filtered[filtered["category"] == category]
    if zone is not None and zone != "Toutes":
        if isinstance(zone, int) and "zone_id" in filtered.columns:
            filtered = filtered[filtered["zone_id"] == zone]
        elif "zone_name" in filtered.columns:
            filtered = filtered[filtered["zone_name"] == zone]
    if decision and decision != "Toutes" and "decision" in filtered.columns:
        filtered = filtered[filtered["decision"] == decision]
    if agreement and agreement != "Toutes" and "agreement" in filtered.columns:
        filtered = filtered[filtered["agreement"] == agreement]
    return filtered.reset_index(drop=True)


def agreement_counts(frame: pd.DataFrame) -> dict[str, float | int]:
    """Compteurs d'accord et d'indecision, a partir d'une table M3 normalisee."""
    counts: dict[str, float | int] = {
        "n": int(len(frame)),
        "agree": 0,
        "partial": 0,
        "disagree": 0,
        "agreement_rate": 0.0,
        "dst_engaged": 0,
        "dst_not_engaged": 0,
        "dst_undecided": 0,
        "weighted_engaged": 0,
        "weighted_not_engaged": 0,
        "weighted_undecided": 0,
        "mean_uncertainty": 0.0,
    }
    if frame.empty:
        return counts

    if "agreement" in frame.columns:
        agreement = frame["agreement"].value_counts()
        counts["agree"] = int(agreement.get("agree", 0))
        counts["partial"] = int(agreement.get("partial", 0))
        counts["disagree"] = int(agreement.get("disagree", 0))
    counts["agreement_rate"] = round(counts["agree"] / counts["n"], 6) if counts["n"] else 0.0

    if "decision" in frame.columns:
        decision = frame["decision"].value_counts()
        counts["dst_engaged"] = int(decision.get("E", 0))
        counts["dst_not_engaged"] = int(decision.get("not_E", 0))
        counts["dst_undecided"] = int(decision.get("undecided", 0))
    if "weighted_decision" in frame.columns:
        weighted = frame["weighted_decision"].value_counts()
        counts["weighted_engaged"] = int(weighted.get("E", 0))
        counts["weighted_not_engaged"] = int(weighted.get("not_E", 0))
        counts["weighted_undecided"] = int(weighted.get("undecided", 0))
    if "dst_uncertainty" in frame.columns:
        counts["mean_uncertainty"] = round(float(frame["dst_uncertainty"].mean()), 6)
    return counts


def heatmap_snapshot(run_dir: str | Path) -> dict[str, Any] | None:
    """Charge la matrice brute de points de pied ; ``None`` si absente/illisible."""
    path = Path(run_dir) / OPTIONAL_ARTIFACTS["heatmap_raw"]
    if not path.is_file():
        return None
    try:
        raw, n_points = read_heatmap_npz(path)
    except Exception:  # artefact corrompu : la vue affichera un message explicite
        return None
    return {
        "raw": raw,
        "n_points": n_points,
        "width": int(raw.shape[1]) if raw.ndim == 2 else 0,
        "height": int(raw.shape[0]) if raw.ndim == 2 else 0,
        "max_count": float(raw.max()) if raw.size else 0.0,
        "nonzero_cells": int(np.count_nonzero(raw)),
    }


#: Colonnes minimales pour reconstruire une vue vectorielle des detections.
TRACK_BOX_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
)


def tracking_frames(tracks: pd.DataFrame) -> list[int]:
    """Frames exploitables, triees ; aucune valeur inventee si la colonne manque."""
    if tracks.empty or "frame_idx" not in tracks.columns:
        return []
    values = pd.to_numeric(tracks["frame_idx"], errors="coerce").dropna()
    return sorted({int(value) for value in values if np.isfinite(value)})


def tracking_boxes(
    tracks: pd.DataFrame,
    frame_idx: int,
    *,
    include_employees: bool = True,
) -> list[dict[str, Any]]:
    """Boites d'une frame, reconstruites depuis ``tracks.parquet`` uniquement.

    Aucune image, aucun crop et aucun descripteur n'est lu. Les colonnes
    interdites par la garde PII font echouer la reconstruction plutot que
    d'exposer la donnee brute.
    """
    needed = set(TRACK_BOX_COLUMNS)
    if tracks.empty or not needed <= set(tracks.columns):
        return []
    if any(
        any(part in str(column).lower() for part in FORBIDDEN_COLUMN_PARTS)
        for column in tracks.columns
    ):
        return []

    frames = pd.to_numeric(tracks["frame_idx"], errors="coerce")
    selected = tracks[frames == int(frame_idx)]
    if not include_employees and "is_employee" in selected.columns:
        selected = selected[~selected["is_employee"].astype(bool)]

    boxes: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        try:
            x1, y1, x2, y2 = (float(getattr(row, name)) for name in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(value) for value in (x1, y1, x2, y2)):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        try:
            conf = float(row.conf) if "conf" in tracks.columns else None
        except (TypeError, ValueError):
            conf = None
        if conf is not None and not np.isfinite(conf):
            conf = None
        boxes.append(
            {
                "track_id": row.track_id,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "conf": conf,
                "is_employee": bool(row.is_employee)
                if "is_employee" in tracks.columns
                else False,
            }
        )
    return sorted(boxes, key=lambda box: (str(box["track_id"]), box["x1"]))


def tracking_zones(
    manifest: dict[str, Any],
    run_dir: str | Path,
    layer: str,
) -> list[dict[str, Any]]:
    """Polygones d'une couche, lus depuis le ``zones.json`` declare au run.

    Le fichier est resolu en absolu, puis depuis le dossier du run et son
    parent (racine du projet). Absent ou illisible : liste vide, jamais une
    geometrie reinventee.
    """
    declared = (manifest.get("zones") or {}).get("path")
    if not declared:
        return []
    declared_path = str(declared)
    root = Path(run_dir)
    payload: Any = None
    for candidate in (Path(declared_path), root / declared_path, root.parent / declared_path):
        if not candidate.is_file():
            continue
        try:
            loaded = read_json(candidate)
        except (OSError, ValueError):
            continue
        if isinstance(loaded, dict):
            payload = loaded
            break
    if not isinstance(payload, dict):
        return []

    zones: list[dict[str, Any]] = []
    for entry in payload.get("zones", []):
        if not isinstance(entry, dict) or entry.get("layer") != layer:
            continue
        raw_polygon = entry.get("polygon")
        if not isinstance(raw_polygon, list):
            continue
        polygon: list[tuple[float, float]] = []
        for point in raw_polygon:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                polygon.append((float(point[0]), float(point[1])))
            except (TypeError, ValueError):
                continue
        if len(polygon) < 3:
            continue
        zones.append(
            {
                "zone_id": entry.get("zone_id"),
                "name": str(entry.get("name", "")),
                "polygon": polygon,
                "employee_zone": bool(entry.get("employee_zone", False)),
            }
        )
    return zones


def column_policy_violations(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Colonnes qui trahiraient une donnee brute de personne (aucune attendue)."""
    violations: list[str] = []
    for name, frame in tables.items():
        for column in frame.columns:
            lowered = str(column).lower()
            if any(part in lowered for part in FORBIDDEN_COLUMN_PARTS):
                violations.append(f"{name}.{column}")
    return sorted(violations)
