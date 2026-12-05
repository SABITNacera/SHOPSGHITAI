"""Banc d'essai du dashboard analytique (MS7).

Objectif : verifier le critere « les 5 vues se chargent en < 2 s sur les
artefacts d'une video de 1 h (machine locale, cache chaud) ».

Methode honnete : a defaut de video de 1 h annotee, les artefacts d'un run reel
court sont tuiles jusqu'a depasser 1 h. Le benchmark execute le script
Streamlit complet via ``streamlit.testing.v1.AppTest`` (les 6 onglets, donnees
et figures Plotly), une fois a froid puis plusieurs fois a chaud. Le temps total
majore donc le temps de chaque vue.

Ce qui n'est **pas** mesure ici et reste ``PENDING`` :

- le rendu navigateur (peinture, latence reseau local) ;
- une vraie video de 1 h et ses artefacts de production.

Sortie : ``runs/dashboard_bench/<horodatage>/benchmark.json`` (ignore par Git).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from shopsight.artifacts import read_json, read_table, write_json, write_table

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "shopsight" / "dashboard" / "app.py"
VIEWS = [
    "Synthèse",
    "Démonstration",
    "Zones",
    "Heatmap",
    "Trajectoires",
    "Preuves M3",
]
GATE_SECONDS = 2.0


def required_factor(duration_s: float, target_s: float = 3600.0) -> int:
    """Nombre de copies entieres pour depasser ``target_s`` secondes."""
    if duration_s <= 0:
        raise ValueError(f"duree invalide : {duration_s}")
    if target_s <= 0:
        raise ValueError(f"cible invalide : {target_s}")
    return max(1, math.ceil(target_s / float(duration_s)))


def tile_table(
    frame: pd.DataFrame,
    copies: int,
    *,
    id_columns: tuple[str, ...] = (),
    frame_columns: tuple[str, ...] = (),
    time_columns: tuple[str, ...] = (),
    ms_columns: tuple[str, ...] = (),
    suffix_columns: tuple[str, ...] = (),
    frame_span: int = 0,
    time_span_s: float = 0.0,
) -> pd.DataFrame:
    """Duplique une table en decalant identifiants, frames et horodatages.

    Les identifiants sont rendus uniques (aucun track ne fusionne entre deux
    copies), les frames et temps sont decales pour rester monotones. Les
    colonnes textuelles listees dans ``suffix_columns`` recoivent ``:t<n>``.
    """
    if copies < 1:
        raise ValueError(f"nombre de copies invalide : {copies}")
    if copies == 1:
        return frame.copy()

    offsets = {
        column: (int(frame[column].max()) + 1) if column in frame.columns else 0
        for column in id_columns
    }
    parts: list[pd.DataFrame] = []
    for tile in range(copies):
        part = frame.copy()
        for column, step in offsets.items():
            if step:
                part[column] = part[column].astype("int64") + tile * step
        for column in frame_columns:
            if column in part.columns:
                part[column] = part[column].astype("int64") + tile * int(frame_span)
        for column in time_columns:
            if column in part.columns:
                part[column] = part[column].astype("float64") + tile * float(time_span_s)
        for column in ms_columns:
            if column in part.columns:
                part[column] = part[column].astype("int64") + int(tile * time_span_s * 1000)
        for column in suffix_columns:
            if column in part.columns:
                part[column] = part[column].astype(str) + f":t{tile}"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def scale_table(frame: pd.DataFrame, factor: int, columns: tuple[str, ...]) -> pd.DataFrame:
    """Multiplie des comptes/totaux par ``factor`` (les moyennes restent justes)."""
    if factor < 1:
        raise ValueError(f"facteur invalide : {factor}")
    scaled = frame.copy()
    for column in columns:
        if column in scaled.columns:
            scaled[column] = scaled[column] * factor
    return scaled


def _scale_manifest(manifest: dict[str, Any], factor: int, duration_s: float) -> dict[str, Any]:
    updated = json.loads(json.dumps(manifest))  # copie profonde sans dependance
    video = updated.setdefault("video", {})
    video["duration_s"] = round(duration_s, 3)
    if "frame_count" in video:
        video["frame_count"] = int(video["frame_count"]) * factor

    processing = updated.setdefault("processing", {})
    for key in ("n_frames_processed", "duration_processed_s", "wall_time_s"):
        if key in processing:
            processing[key] = round(float(processing[key]) * factor, 3)
    stages = processing.get("stage_seconds")
    if isinstance(stages, dict):
        processing["stage_seconds"] = {
            key: round(float(value) * factor, 3) for key, value in stages.items()
        }

    summary = updated.setdefault("summary", {})
    for key in (
        "n_tracks",
        "n_observations",
        "n_tracklets",
        "n_links",
        "n_visits",
        "n_engaged_visits",
        "n_decided_visits",
        "m3_observations",
    ):
        if key in summary:
            summary[key] = int(summary[key]) * factor
    segments = summary.get("n_segments")
    if isinstance(segments, dict):
        summary["n_segments"] = {key: int(value) * factor for key, value in segments.items()}

    updated["run_id"] = f"synthetic_1h_{manifest.get('run_id', 'run')}"
    now = datetime.now(UTC).isoformat()
    updated["created_at_utc"] = now
    updated["finished_at_utc"] = now
    limitations = list(updated.get("limitations", []))
    limitations.append(
        "Artefacts synthetiques pour le benchmark MS7 : run reel court tuile jusqu'a 1 h ; "
        "aucune inference, aucun rendu navigateur, aucune video de 1 h reelle."
    )
    updated["limitations"] = limitations
    return updated


def build_synthetic_run(
    source_run: str | Path,
    destination: str | Path,
    *,
    factor: int,
    target_s: float = 3600.0,
) -> dict[str, Any]:
    """Construit un run synthetique d'echelle 1 h a partir d'un run reel court."""
    source = Path(source_run)
    dest = Path(destination)
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest introuvable : {manifest_path}")
    source_manifest = read_json(manifest_path)
    duration_s = float(source_manifest.get("video", {}).get("duration_s", 0.0))
    if duration_s <= 0:
        raise ValueError("duree source invalide dans le manifeste")
    if factor < 1:
        raise ValueError(f"facteur invalide : {factor}")

    dest.mkdir(parents=True, exist_ok=True)
    tracks = read_table(source / "tracks.parquet")
    frame_span = int(tracks["frame_idx"].max()) + 1 if "frame_idx" in tracks.columns else 0
    rows: dict[str, int] = {}

    if not tracks.empty:
        tiled = tile_table(
            tracks,
            factor,
            id_columns=("track_id",),
            frame_columns=("frame_idx",),
            time_columns=("ts",),
            frame_span=frame_span,
            time_span_s=duration_s,
        )
        write_table(tiled, dest / "tracks.parquet")
        rows["tracks"] = int(len(tiled))

    segments = read_table(source / "segments.parquet")
    if not segments.empty:
        tiled = tile_table(
            segments,
            factor,
            id_columns=("track_id",),
            frame_columns=("start_frame", "end_frame"),
            time_columns=("start_ts", "end_ts"),
            frame_span=frame_span,
            time_span_s=duration_s,
        )
        write_table(tiled, dest / "segments.parquet")
        rows["segments"] = int(len(tiled))

    events = read_table(source / "events.parquet")
    if not events.empty:
        tiled = tile_table(
            events,
            factor,
            id_columns=("track_id",),
            frame_columns=("frame_idx",),
            time_columns=("ts",),
            frame_span=frame_span,
            time_span_s=duration_s,
        )
        write_table(tiled, dest / "events.parquet")
        rows["events"] = int(len(tiled))

    visits = read_table(source / "visits.parquet")
    if not visits.empty:
        tiled = tile_table(
            visits,
            factor,
            frame_columns=("start_frame", "end_frame"),
            time_columns=("start_ts", "end_ts"),
            ms_columns=("start_ts_ms", "end_ts_ms"),
            suffix_columns=("visit_id",),
            frame_span=frame_span,
            time_span_s=duration_s,
        )
        write_table(tiled, dest / "visits.parquet")
        rows["visits"] = int(len(tiled))

    observations = read_table(source / "observations.parquet")
    if not observations.empty:
        tiled = tile_table(
            observations,
            factor,
            id_columns=("track_uid",),
            suffix_columns=("observation_id", "visit_id"),
        )
        write_table(tiled, dest / "observations.parquet")
        rows["observations"] = int(len(tiled))

    engagement = read_table(source / "engagement.parquet")
    if not engagement.empty:
        tiled = tile_table(engagement, factor, id_columns=("track_id",))
        write_table(tiled, dest / "engagement.parquet")
        rows["engagement"] = int(len(tiled))

    zone_metrics = read_table(source / "zone_metrics.parquet")
    if not zone_metrics.empty:
        scaled = scale_table(
            zone_metrics,
            factor,
            ("n_tracks", "n_visits", "total_dwell_s", "revisits"),
        )
        write_table(scaled, dest / "zone_metrics.parquet")
        rows["zone_metrics"] = int(len(scaled))

    flow = read_table(source / "flow_matrix.parquet")
    if not flow.empty:
        scaled = scale_table(flow, factor, ("count",))
        write_table(scaled, dest / "flow_matrix.parquet")
        rows["flow_matrix"] = int(len(scaled))

    transitions = read_table(source / "transitions.csv")
    if not transitions.empty:
        scaled = scale_table(transitions, factor, ("count",))
        write_table(scaled, dest / "transitions.csv")
        rows["transitions"] = int(len(scaled))

    zone_engagement = read_table(source / "zone_engagement.csv")
    if not zone_engagement.empty:
        scaled = scale_table(
            zone_engagement,
            factor,
            ("n_tracks", "total_dwell_s", "n_engaged", "n_not_engaged", "n_undecided"),
        )
        write_table(scaled, dest / "zone_engagement.csv")
        rows["zone_engagement"] = int(len(scaled))

    for name in ("heatmap.npz", "heatmap.png"):
        candidate = source / name
        if candidate.is_file():
            shutil.copyfile(candidate, dest / name)
    (dest / "run.log").write_text("", encoding="utf-8")

    target_duration = duration_s * factor
    if target_duration < target_s:
        raise ValueError(
            f"facteur {factor} insuffisant : {target_duration:.1f} s < {target_s:.1f} s"
        )
    manifest = _scale_manifest(source_manifest, factor, target_duration)
    write_json(manifest, dest / "manifest.json")

    return {
        "source_run": str(source),
        "synthetic_run": str(dest),
        "factor": factor,
        "source_duration_s": round(duration_s, 3),
        "synthetic_duration_s": round(target_duration, 3),
        "rows": rows,
    }


def summarize_timings(times: list[float], gate_seconds: float = GATE_SECONDS) -> dict[str, Any]:
    """Resume des temps a chaud et verdict du critere."""
    if not times:
        raise ValueError("aucune mesure")
    median = statistics.median(times)
    maximum = max(times)
    return {
        "warm_runs_s": [round(value, 4) for value in times],
        "warm_median_s": round(median, 4),
        "warm_max_s": round(maximum, 4),
        "gate_seconds": gate_seconds,
        "status": "PASS" if maximum < gate_seconds else "FAIL",
    }


def benchmark_app(
    run_dir: str | Path,
    *,
    runs_root: str | Path,
    measured_runs: int = 3,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Execute le script Streamlit complet (6 onglets) via ``AppTest``."""
    from streamlit.testing.v1 import AppTest

    if measured_runs < 1:
        raise ValueError(f"mesures invalides : {measured_runs}")
    previous_argv = sys.argv
    sys.argv = [
        "app.py",
        "--run",
        str(run_dir),
        "--runs-root",
        str(runs_root),
    ]
    try:
        app = AppTest.from_file(str(APP_PATH), default_timeout=timeout)

        started = time.perf_counter()
        app.run()
        cold = time.perf_counter() - started
        if app.exception:
            raise RuntimeError(f"exception Streamlit a froid : {list(app.exception)}")

        started = time.perf_counter()
        app.run()
        warmup = time.perf_counter() - started
        if app.exception:
            raise RuntimeError(f"exception Streamlit a chaud : {list(app.exception)}")

        times: list[float] = []
        for _ in range(measured_runs):
            started = time.perf_counter()
            app.run()
            times.append(time.perf_counter() - started)
            if app.exception:
                raise RuntimeError(f"exception Streamlit mesuree : {list(app.exception)}")
        labels = [tab.label for tab in app.tabs]
    finally:
        sys.argv = previous_argv

    summary = summarize_timings(times)
    return {
        "measurement": (
            "streamlit.testing.v1.AppTest : execution headless du script complet "
            "(donnees + figures Plotly), cache chaud"
        ),
        "views_declared": labels,
        "views_expected": VIEWS,
        "views_match": labels == VIEWS,
        "cold_run_s": round(cold, 4),
        "warmup_run_s": round(warmup, 4),
        **summary,
    }


def build_report(
    source_run: str | Path,
    synthetic: dict[str, Any],
    app: dict[str, Any],
) -> dict[str, Any]:
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "synthetic_1h_scale",
        "source_run": str(source_run),
        "source_duration_s": synthetic["source_duration_s"],
        "synthetic_duration_s": synthetic["synthetic_duration_s"],
        "factor": synthetic["factor"],
        "rows": synthetic["rows"],
        "app": app,
        "gate_seconds": GATE_SECONDS,
        "status": app["status"] if app["views_match"] else "FAIL",
        "limits": {
            "real_1h_video": "PENDING",
            "browser_render": "PENDING",
            "per_view_timing": (
                "non mesure separement : le temps total des 6 onglets majore chaque vue"
            ),
            "synthetic_basis": (
                "artefacts d'un run reel court tuiles ; aucune inference ni video de 1 h"
            ),
        },
    }
    return report


def default_output_root() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / "dashboard_bench" / stamp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark MS7 du dashboard")
    parser.add_argument("--run", required=True, help="run reel court servant de base")
    parser.add_argument("--out", default=None, help="dossier de sortie")
    parser.add_argument("--runs-root", default="runs", help="racine des runs")
    parser.add_argument("--target-duration", type=float, default=3600.0)
    parser.add_argument("--factor", type=int, default=None, help="force le facteur de tuilage")
    parser.add_argument("--measured-runs", type=int, default=3)
    args = parser.parse_args(argv)

    source = Path(args.run)
    manifest = read_json(source / "manifest.json")
    duration_s = float(manifest.get("video", {}).get("duration_s", 0.0))
    factor = args.factor or required_factor(duration_s, args.target_duration)

    out = Path(args.out) if args.out else default_output_root()
    synthetic = build_synthetic_run(
        source,
        out / "synthetic_run",
        factor=factor,
        target_s=args.target_duration,
    )
    app = benchmark_app(
        synthetic["synthetic_run"],
        runs_root=args.runs_root,
        measured_runs=args.measured_runs,
    )
    report = build_report(source, synthetic, app)
    write_json(report, out / "benchmark.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
