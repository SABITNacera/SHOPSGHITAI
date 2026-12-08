"""Sensibilité hors ligne de M3 à la distance d'étagère (M0 / M1 / M2).

Le script ne relance pas le pipeline : il relit les artefacts existants
(``tracks.parquet``, ``segments.parquet``, ``engagement.parquet``), recalcule
la distance au segment d'étagère de la zone commerciale, puis évalue trois
lectures de fusion sur les **mêmes** observations :

- ``M0`` : ``T``, ``D`` au centroïde, ``V`` (référence livrée) ;
- ``M1`` : ``D`` remplacé par la proximité à l'étagère, sur la couche
  commerciale uniquement (la couche fonctionnelle conserve ``D``) ;
- ``M2`` : ``D`` conservé, ajout d'une quatrième source ``S`` (étagère), avec
  ``r_S = 0`` quand la distance n'est pas définie.

Deux conventions sont exposées pour ``M1`` : normalisation par le rayon de
zone avec le ``reach_k`` courant, ou normalisation par la diagonale avec un
``d_ref`` explicite. Le ``d_ref`` est estimé sur un run de calibration distinct
du run évalué lorsque c'est possible ; les quantiles sont reportés, jamais
choisis sur le résultat.

Aucune métrique d'exactitude n'est inventée : sans étiquettes, le script
mesure la stabilité (décisions changées, conflit, ignorance) et la couverture.
Il ne certifie pas que la distance d'étagère améliore l'engagement.

Usage :
    python scripts/evaluate_m3_variants.py --run runs/<id> --calibration-run runs/<id>
    python scripts/evaluate_m3_variants.py --run runs/<a> runs/<b> --calibration-run runs/<a>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsight.fusion.m3 import fuse, weighted_decision  # noqa: E402
from shopsight.geometry.distance import (  # noqa: E402
    compute_zone_shelf_distance_from_point,
)
from shopsight.shelf_distance import load_shelf_segments  # noqa: E402

DEFAULT_SEGMENTS = ROOT / "config" / "shelf_segments_reel.json"
DEFAULT_ZONES = ROOT / "config" / "zones.json"
BASE_RELIABILITY = {"T": 0.85, "D": 0.75, "V": 0.70}
BASE_WEIGHTS = {"T": 0.50, "D": 0.30, "V": 0.20}
ENGAGED_BELIEF = 0.50
DECISION_MARGIN = 0.10
U_MAX = 0.50


def _read_manifest(run_dir: Path) -> dict:
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"manifeste introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _zone_radii(zones_path: Path) -> dict[int, float]:
    payload = json.loads(zones_path.read_text(encoding="utf-8"))
    radii: dict[int, float] = {}

    def area(polygon: list[list[float]]) -> float:
        total = 0.0
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=False):
            total += x1 * y2 - x2 * y1
        return abs(total) / 2.0

    for zone in payload.get("zones", []):
        if zone.get("layer") != "commercial":
            continue
        radii[int(zone["zone_id"])] = math.sqrt(area(zone["polygon"]) / math.pi)
    if not radii:
        raise ValueError(f"aucune zone commerciale dans {zones_path}")
    return radii


def _shelf_aggregates(
    run_dir: Path,
    segments_path: Path,
    *,
    width: int,
    height: int,
) -> pd.DataFrame:
    """Distance moyenne au segment de la zone, par couple (track, zone).

    Un point n'est compté qu'une fois par (track, zone, frame). Les segments
    non validés ou sans géométrie sont ignorés par le module de géométrie.
    """
    segment_set = load_shelf_segments(segments_path, width=width, height=height)
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    segments = pd.read_parquet(run_dir / "segments.parquet")
    required = {"frame_idx", "track_id", "x", "y"}
    missing = required - set(tracks.columns)
    if missing:
        raise ValueError(f"colonnes manquantes dans tracks.parquet : {sorted(missing)}")
    for column in ("layer", "zone_id", "track_id", "start_frame", "end_frame"):
        if column not in segments.columns:
            raise ValueError(f"colonne manquante dans segments.parquet : {column}")

    points = tracks[["frame_idx", "track_id", "x", "y"]].copy()
    points["frame_idx"] = points["frame_idx"].astype(int)
    points["track_id"] = points["track_id"].astype(int)

    rows: list[dict[str, object]] = []
    for segment in segments[segments["layer"] == "commercial"].itertuples():
        subset = points[
            (points["track_id"] == int(segment.track_id))
            & (points["frame_idx"] >= int(segment.start_frame))
            & (points["frame_idx"] <= int(segment.end_frame))
        ]
        for point in subset.itertuples():
            result = compute_zone_shelf_distance_from_point(
                float(point.x),
                float(point.y),
                segment_set.segments,
                width=width,
                height=height,
                zone_layer="commercial",
                zone_id=int(segment.zone_id),
                d_ref=None,
            )
            if result.shelf_geometry_valid and result.distance_px is not None:
                rows.append(
                    {
                        "track_id": int(segment.track_id),
                        "zone_id": int(segment.zone_id),
                        "frame_idx": int(point.frame_idx),
                        "distance_px": float(result.distance_px),
                        "distance_norm": float(result.shelf_distance_norm),
                    }
                )

    columns = [
        "track_id",
        "zone_id",
        "n_shelf",
        "mean_shelf_px",
        "mean_shelf_norm",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows).drop_duplicates(
        ["track_id", "zone_id", "frame_idx"]
    )
    return (
        frame.groupby(["track_id", "zone_id"], as_index=False)
        .agg(
            n_shelf=("distance_px", "size"),
            mean_shelf_px=("distance_px", "mean"),
            mean_shelf_norm=("distance_norm", "mean"),
        )
        .loc[:, columns]
    )


def _engagement(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "engagement.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"engagement.parquet introuvable : {path}")
    frame = pd.read_parquet(path)
    required = {"layer", "zone_id", "track_id", "v_T", "v_D", "v_V", "decision"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"colonnes manquantes dans engagement.parquet : {sorted(missing)}")
    frame = frame.copy()
    frame["track_id"] = frame["track_id"].astype(int)
    frame["zone_id"] = frame["zone_id"].astype(int)
    frame["revisits"] = frame.get("revisits", 0)
    return frame


def _with_shelf(
    engagement: pd.DataFrame,
    shelf: pd.DataFrame,
    radii: dict[int, float],
) -> pd.DataFrame:
    frame = engagement.merge(shelf, on=["track_id", "zone_id"], how="left")
    frame["radius"] = frame["zone_id"].map(radii)
    return frame


def _decide(
    row: pd.Series,
    model: str,
    *,
    d_ref: float | None = None,
    k_shelf: float = 1.5,
    r_shelf: float = 0.65,
    w_shelf: float = 0.15,
) -> tuple[str, str, float, float]:
    has_shelf = (
        row["layer"] == "commercial"
        and pd.notna(row.get("mean_shelf_norm"))
        and pd.notna(row.get("radius"))
    )
    evidence = {
        "T": float(row["v_T"]),
        "D": float(row["v_D"]),
        "V": float(row["v_V"]),
    }
    reliability = dict(BASE_RELIABILITY)
    weights = dict(BASE_WEIGHTS)
    if not row.get("revisits", 0):
        reliability["V"] = 0.0

    if model == "M0":
        pass
    elif model == "M1_radius":
        if has_shelf and row["radius"] > 0:
            evidence["D"] = float(
                np.exp(-k_shelf * float(row["mean_shelf_px"]) / float(row["radius"]))
            )
    elif model == "M1_dref":
        if has_shelf and d_ref is not None and d_ref > 0:
            evidence["D"] = float(np.exp(-float(row["mean_shelf_norm"]) / d_ref))
    elif model == "M2":
        if d_ref is None or d_ref <= 0:
            raise ValueError("M2 exige un d_ref strictement positif")
        evidence["S"] = (
            float(np.exp(-float(row["mean_shelf_norm"]) / d_ref))
            if has_shelf
            else 0.0
        )
        reliability["S"] = r_shelf if has_shelf else 0.0
        weights["S"] = w_shelf
    else:
        raise ValueError(f"modèle inconnu : {model}")

    result = fuse(
        evidence,
        reliability,
        weights,
        engaged_threshold=ENGAGED_BELIEF,
        margin=DECISION_MARGIN,
        u_max=U_MAX,
    )
    weighted = weighted_decision(
        result.weighted_score,
        threshold=ENGAGED_BELIEF,
        margin=DECISION_MARGIN,
    )
    return result.decision, weighted, result.conflict, result.uncertainty


def _summarize(
    frame: pd.DataFrame,
    *,
    run_id: str,
    model: str,
    params: dict,
    dref_source: str,
) -> dict[str, object]:
    decisions: list[str] = []
    weighted: list[str] = []
    conflicts: list[float] = []
    uncertainties: list[float] = []
    for _, row in frame.iterrows():
        decision, weighted_decision_value, conflict, uncertainty = _decide(
            row, model, **params
        )
        decisions.append(decision)
        weighted.append(weighted_decision_value)
        conflicts.append(conflict)
        uncertainties.append(uncertainty)
    series = pd.Series(decisions)
    stored = frame["decision"].astype(str)
    mapping = {
        "E": "engaged",
        "not_E": "not_engaged",
        "undecided": "undecided",
    }
    stored = stored.map(lambda value: mapping.get(value, value))
    changed = int((series.to_numpy() != stored.to_numpy()).sum())
    return {
        "run": run_id,
        "model": model,
        "params": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "dref_source": dref_source,
        "n": len(frame),
        "n_commercial": int((frame["layer"] == "commercial").sum()),
        "n_shelf_covered": int(
            frame.loc[frame["layer"] == "commercial", "mean_shelf_norm"].notna().sum()
        ),
        "E": int((series == "engaged").sum()),
        "N": int((series == "not_engaged").sum()),
        "U": int((series == "undecided").sum()),
        "changed_vs_stored": changed,
        "agreement_weighted_dst": round(
            float((series.to_numpy() == pd.Series(weighted).to_numpy()).mean()), 4
        ),
        "conflict_mean": round(float(np.mean(conflicts)), 4),
        "uncertainty_mean": round(float(np.mean(uncertainties)), 4),
    }


def _homogeneity(frame: pd.DataFrame, d_ref: float) -> pd.DataFrame:
    commercial = frame[frame["layer"] == "commercial"].dropna(
        subset=["v_D", "mean_shelf_norm"]
    )
    rows: list[dict[str, object]] = []
    for zone_id, group in commercial.groupby("zone_id"):
        if len(group) < 3:
            spearman = np.nan
        else:
            v_shelf = np.exp(-group["mean_shelf_norm"] / d_ref)
            spearman = float(
                pd.concat([group["v_D"].reset_index(drop=True), v_shelf.reset_index(drop=True)], axis=1)
                .corr(method="spearman")
                .iloc[0, 1]
            )
        rows.append(
            {
                "zone_id": int(zone_id),
                "n": len(group),
                "spearman_vD_vs_vS": round(spearman, 4) if np.isfinite(spearman) else None,
            }
        )
    return pd.DataFrame(rows, columns=["zone_id", "n", "spearman_vD_vs_vS"])


def _variants(
    frame: pd.DataFrame,
    *,
    run_id: str,
    dref: dict[str, float],
) -> list[dict[str, object]]:
    variants: list[dict[str, object]] = [
        _summarize(
            frame,
            run_id=run_id,
            model="M0",
            params={},
            dref_source="reference",
        )
    ]
    for k_shelf in (1.0, 1.5, 2.0):
        variants.append(
            _summarize(
                frame,
                run_id=run_id,
                model="M1_radius",
                params={"k_shelf": k_shelf},
                dref_source="radius",
            )
        )
    for label, value in dref.items():
        variants.append(
            _summarize(
                frame,
                run_id=run_id,
                model="M1_dref",
                params={"d_ref": value},
                dref_source=label,
            )
        )
    for label, value in dref.items():
        for r_shelf in (0.50, 0.65, 0.75):
            for w_shelf in (0.10, 0.15, 0.20):
                variants.append(
                    _summarize(
                        frame,
                        run_id=run_id,
                        model="M2",
                        params={
                            "d_ref": value,
                            "r_shelf": r_shelf,
                            "w_shelf": w_shelf,
                        },
                        dref_source=label,
                    )
                )
    return variants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sensibilité hors ligne de M3 à la distance d'étagère."
    )
    parser.add_argument(
        "--run",
        nargs="+",
        type=Path,
        required=True,
        help="run(s) à évaluer (artefacts existants)",
    )
    parser.add_argument(
        "--calibration-run",
        type=Path,
        default=None,
        help="run servant à estimer d_ref (par défaut : le premier --run)",
    )
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "_m3_variants.csv",
        help="CSV de sortie",
    )
    args = parser.parse_args(argv)

    runs = [path.resolve() for path in args.run]
    calibration = (args.calibration_run or runs[0]).resolve()
    runs_with_calibration = (
        [calibration, *runs] if calibration not in runs else runs
    )

    radii = _zone_radii(args.zones)
    shelf_by_run: dict[Path, pd.DataFrame] = {}
    for run in runs_with_calibration:
        manifest = _read_manifest(run)
        shelf_by_run[run] = _shelf_aggregates(
            run,
            args.segments,
            width=int(manifest["video"]["width"]),
            height=int(manifest["video"]["height"]),
        )

    calibration_shelf = shelf_by_run[calibration]
    if calibration_shelf.empty:
        print(
            f"aucune distance d'étagère sur le run de calibration {calibration.name}",
            file=sys.stderr,
        )
        return 2
    dref = {
        "q25": float(calibration_shelf["mean_shelf_norm"].quantile(0.25)),
        "median": float(calibration_shelf["mean_shelf_norm"].median()),
        "q75": float(calibration_shelf["mean_shelf_norm"].quantile(0.75)),
    }
    print(
        "d_ref (run de calibration {name}, n={n}): q25={q25:.6f} median={median:.6f} q75={q75:.6f}".format(
            name=calibration.name,
            n=len(calibration_shelf),
            **dref,
        )
    )

    rows: list[dict[str, object]] = []
    homogeneity_rows: list[pd.DataFrame] = []
    for run in runs:
        engagement = _engagement(run)
        frame = _with_shelf(engagement, shelf_by_run[run], radii)
        commercial = frame[frame["layer"] == "commercial"]
        covered = int(commercial["mean_shelf_norm"].notna().sum())
        print(
            f"\n{run.name}: n={len(frame)} commercial={len(commercial)} "
            f"shelf_couvert={covered}/{len(commercial)}"
        )
        rows.extend(_variants(frame, run_id=run.name, dref=dref))
        homogeneity = _homogeneity(frame, dref["median"])
        homogeneity.insert(0, "run", run.name)
        homogeneity_rows.append(homogeneity)
        print(homogeneity.to_string(index=False))

    results = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False, encoding="utf-8")
    homogeneity_path = args.out.with_name(args.out.stem + "_homogeneity.csv")
    pd.concat(homogeneity_rows, ignore_index=True).to_csv(
        homogeneity_path, index=False, encoding="utf-8"
    )
    print(f"\nécrit : {args.out}")
    print(f"écrit : {homogeneity_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
