"""Audit des artefacts spatiaux MS4 et controle manuel des entrees.

Deux niveaux, separes pour ne jamais confondre une coherence interne avec une
verite terrain :

1. **invariants internes**, recalcules depuis les artefacts du run :
   - un evenement ``enter`` par visite, par zone et par couche ;
   - somme des dwell d'un track <= duree du track + 1 frame ;
   - flux total par couche = nombre de segments ;
   - part des flux sortants d'une origine = 1 ;
   - somme brute de la heatmap = nombre d'observations.
2. **controle manuel** des entrees sur un clip de 5 min : sans CSV de comptage
   humain, le rapport est ``PENDING`` et aucun ecart n'est invente.

Usage :
    python scripts/audit_spatial.py --run runs/<id>
    python scripts/audit_spatial.py --run runs/<id> --manual annotations/entries.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shopsight.artifacts import write_json

MANUAL_TOLERANCE = 0.05
MIN_CLIP_SECONDS = 300.0
FPS_TOLERANCE = 1e-9

MANUAL_SPEC: dict[str, Any] = {
    "format": "CSV",
    "columns": ["layer", "zone_id", "entries"],
    "separator": "virgule",
    "protocol": [
        "choisir un clip continu d'au moins 5 minutes (300 s) dans le run evalue ;",
        "compter a la main chaque entree dans chaque zone, par couche independante ;",
        "une entree est le passage observe d'un track de l'exterieur vers la zone ;",
        "les revisites apres une sortie observee comptent comme une nouvelle entree ;",
        "ne pas deduire les entrees du tracking : le comptage manuel est la reference ;",
        "une ligne par (layer, zone_id), y compris les zones a zero entree.",
    ],
    "tolerance_relative": MANUAL_TOLERANCE,
    "minimum_duration_s": MIN_CLIP_SECONDS,
}


def _now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _zones_from_metrics(metrics: pd.DataFrame) -> set[tuple[str, int]]:
    return {(str(row.layer), int(row.zone_id)) for row in metrics.itertuples(index=False)}


def audit_invariants(run_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recalcule les invariants spatiaux depuis les artefacts ecrits."""
    directory = Path(run_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    tracks = pd.read_parquet(directory / "tracks.parquet")
    segments = pd.read_parquet(directory / "segments.parquet")
    events = pd.read_parquet(directory / "events.parquet")
    flow = pd.read_parquet(directory / "flow_matrix.parquet")
    metrics = pd.read_parquet(directory / "zone_metrics.parquet")

    checks: list[dict[str, Any]] = []

    enters = events[events["event"] == "enter"]
    for layer, group in metrics.groupby("layer"):
        expected = int(group["n_visits"].sum())
        observed = int((enters["layer"] == layer).sum())
        checks.append(
            _check(
                f"enters_match_visits[{layer}]",
                expected == observed,
                f"visites={expected}, evenements enter={observed}",
            )
        )
        flow_total = int(flow.loc[flow["layer"] == layer, "count"].sum())
        checks.append(
            _check(
                f"flow_matches_segments[{layer}]",
                observed == flow_total,
                f"segments={observed}, flux total={flow_total}",
            )
        )

    fps = float(manifest.get("processing", {}).get("fps_effective", 0.0))
    if fps <= 0:
        checks.append(_check("dwell_within_track_duration", False, "fps_effective absent"))
    else:
        track_bounds = tracks.groupby("track_id")["frame_idx"].agg(["min", "max"])
        violations: list[str] = []
        dwell_by_track = segments.groupby(["track_id", "layer"])["dwell_s"].sum()
        for (track_id, layer), dwell in dwell_by_track.items():
            if track_id not in track_bounds.index:
                violations.append(f"track {track_id} absent de tracks.parquet")
                continue
            duration = (
                int(track_bounds.loc[track_id, "max"])
                - int(track_bounds.loc[track_id, "min"])
                + 1
            ) / fps
            if float(dwell) > duration + 1 / fps + FPS_TOLERANCE:
                violations.append(
                    f"track {track_id} couche {layer}: dwell={float(dwell):.4f}s "
                    f"> duree={duration:.4f}s + 1 frame"
                )
        checks.append(
            _check(
                "dwell_within_track_duration",
                not violations,
                "; ".join(violations) if violations else "aucune violation",
            )
        )

    with np.load(directory / "heatmap.npz") as payload:
        heat_sum = float(payload["raw"].sum())
        n_points = int(payload["n_points"])
    n_observations = int(manifest["summary"]["n_observations"])
    checks.append(
        _check(
            "heatmap_sum_equals_points",
            abs(heat_sum - n_points) <= 1e-6,
            f"somme brute={heat_sum}, n_points={n_points}",
        )
    )
    checks.append(
        _check(
            "heatmap_points_equal_observations",
            n_points == n_observations,
            f"n_points={n_points}, n_observations={n_observations}",
        )
    )

    share_violations: list[str] = []
    for (layer, origin), group in flow.groupby(["layer", "from_zone"], dropna=False):
        total_share = float(group["share_from_origin"].sum())
        if abs(total_share - 1.0) > 1e-4:
            share_violations.append(f"{layer} depuis {origin}: somme={total_share:.6f}")
    checks.append(
        _check(
            "flow_shares_sum_to_one",
            not share_violations,
            "; ".join(share_violations) if share_violations else "aucune violation",
        )
    )

    context = {
        "manifest": manifest,
        "tracks": tracks,
        "segments": segments,
        "events": events,
        "flow": flow,
        "metrics": metrics,
    }
    return checks, context


def compare_manual_counts(
    run_dir: str | Path,
    manual_path: str | Path,
    *,
    tolerance: float = MANUAL_TOLERANCE,
    min_duration_s: float = MIN_CLIP_SECONDS,
) -> dict[str, Any]:
    """Compare les entrees observees au comptage manuel, zone par zone."""
    directory = Path(run_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    duration_s = float(manifest.get("processing", {}).get("duration_processed_s", 0.0))
    if duration_s + FPS_TOLERANCE < min_duration_s:
        raise ValueError(
            f"clip trop court pour le controle 5 min : {duration_s:.3f}s "
            f"< {min_duration_s:.1f}s"
        )

    manual = pd.read_csv(manual_path)
    required = {"layer", "zone_id", "entries"}
    missing_columns = required - set(manual.columns)
    if missing_columns:
        raise ValueError(f"colonnes manquantes dans le CSV manuel : {sorted(missing_columns)}")

    events = pd.read_parquet(directory / "events.parquet")
    metrics = pd.read_parquet(directory / "zone_metrics.parquet")
    observed = (
        events.loc[events["event"] == "enter"]
        .groupby(["layer", "zone_id"], dropna=False)
        .size()
    )

    rows: list[dict[str, Any]] = []
    manual_keys: set[tuple[str, int]] = set()
    for row in manual.itertuples(index=False):
        layer = str(row.layer)
        zone_id = int(row.zone_id)
        entries = int(row.entries)
        if entries < 0:
            raise ValueError(f"entrees negatives pour {layer}/{zone_id} : {entries}")
        manual_keys.add((layer, zone_id))
        expected = int(observed.get((layer, zone_id), 0))
        if entries == 0:
            gap = 0.0 if expected == 0 else float("inf")
        else:
            gap = abs(expected - entries) / entries
        rows.append(
            {
                "layer": layer,
                "zone_id": zone_id,
                "manual_entries": entries,
                "observed_entries": expected,
                "relative_gap": None if np.isinf(gap) else round(float(gap), 8),
                "ok": gap <= tolerance,
            }
        )

    observed_keys = {(str(layer), int(zone)) for (layer, zone) in observed.index}
    for layer, zone_id in sorted(observed_keys - manual_keys):
        rows.append(
            {
                "layer": layer,
                "zone_id": zone_id,
                "manual_entries": None,
                "observed_entries": int(observed[(layer, zone_id)]),
                "relative_gap": None,
                "ok": False,
                "note": "zone observee absente du comptage manuel",
            }
        )

    known_zones = _zones_from_metrics(metrics)
    for layer, zone_id in sorted(manual_keys - known_zones):
        for row in rows:
            if row["layer"] == layer and row["zone_id"] == zone_id:
                row["ok"] = False
                row["note"] = "zone inconnue dans le run"

    rows.sort(key=lambda item: (item["layer"], item["zone_id"]))
    return {
        "status": "PASS" if all(row["ok"] for row in rows) else "FAIL",
        "manual_csv": str(manual_path),
        "duration_s": round(duration_s, 3),
        "minimum_duration_s": min_duration_s,
        "tolerance": tolerance,
        "rows": rows,
    }


def audit_report(
    run_dir: str | Path,
    manual_path: str | Path | None = None,
    *,
    tolerance: float = MANUAL_TOLERANCE,
    min_duration_s: float = MIN_CLIP_SECONDS,
) -> dict[str, Any]:
    """Construit le rapport complet sans ecrire de fichier."""
    checks, _ = audit_invariants(run_dir)
    internal_ok = all(check["ok"] for check in checks)
    report: dict[str, Any] = {
        "milestone": "MS4",
        "checked_at_utc": _now_utc(),
        "run": str(run_dir),
        "evaluation_scope": "same_clip",
        "internal_checks": checks,
        "internal_invariants": "PASS" if internal_ok else "FAIL",
        "manual_control": None,
        "manual_spec": MANUAL_SPEC,
    }

    if manual_path is None:
        report["manual_control"] = {
            "status": "PENDING",
            "reason": (
                "aucun comptage manuel fourni : le seuil de 5 % sur les entrees "
                "ne peut pas etre evalue sans annotation humaine"
            ),
            "expected_path": "annotations/entries.csv ou chemin --manual",
        }
        report["status"] = "FAIL" if not internal_ok else "PENDING"
        return report

    try:
        manual = compare_manual_counts(
            run_dir,
            manual_path,
            tolerance=tolerance,
            min_duration_s=min_duration_s,
        )
    except (ValueError, FileNotFoundError) as error:
        report["manual_control"] = {"status": "ERROR", "reason": str(error)}
        report["status"] = "ERROR"
        return report

    report["manual_control"] = manual
    if not internal_ok:
        report["status"] = "FAIL"
    elif manual["status"] == "PASS":
        report["status"] = "PASS"
    else:
        report["status"] = "FAIL"
    return report


def default_report_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "evaluation" / "spatial_audit.json"


def _print_report(report: dict[str, Any]) -> None:
    print(f"invariants internes : {report['internal_invariants']}")
    for check in report["internal_checks"]:
        print(f"  [{'ok' if check['ok'] else 'KO'}] {check['name']} : {check['detail']}")
    manual = report["manual_control"]
    if manual is None:
        print("controle manuel : absent")
    elif manual["status"] == "PENDING":
        print(f"controle manuel : PENDING - {manual['reason']}")
    elif manual["status"] == "ERROR":
        print(f"controle manuel : ERREUR - {manual['reason']}")
    else:
        print(f"controle manuel : {manual['status']} (tolerance {manual['tolerance']:.0%})")
        for row in manual["rows"]:
            gap = "n/a" if row["relative_gap"] is None else f"{row['relative_gap']:.2%}"
            print(
                f"  [{'ok' if row['ok'] else 'KO'}] {row['layer']}/{row['zone_id']} : "
                f"manuel={row['manual_entries']}, observe={row['observed_entries']}, ecart={gap}"
            )
    print(f"statut global : {report['status']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit des indicateurs spatiaux MS4 et controle manuel des entrees."
    )
    parser.add_argument("--run", type=Path, required=True, help="dossier d'un run complet")
    parser.add_argument(
        "--manual",
        type=Path,
        help="CSV de comptage manuel : layer,zone_id,entries (clip >= 5 min)",
    )
    parser.add_argument("--out", type=Path, help="rapport JSON a ecrire")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=MANUAL_TOLERANCE,
        help="ecart relatif maximal sur les entrees (defaut: 0,05)",
    )
    parser.add_argument(
        "--min-duration-s",
        type=float,
        default=MIN_CLIP_SECONDS,
        help="duree minimale du clip pour le controle manuel (defaut: 300 s)",
    )
    args = parser.parse_args(argv)

    try:
        report = audit_report(
            args.run,
            args.manual,
            tolerance=args.tolerance,
            min_duration_s=args.min_duration_s,
        )
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 4

    report_path = args.out or default_report_path(args.run)
    write_json(report, report_path)
    _print_report(report)
    print(f"rapport ecrit : {report_path}")
    return {"PASS": 0, "PENDING": 2, "FAIL": 3, "ERROR": 4}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
