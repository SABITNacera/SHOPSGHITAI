"""Dashboard analytique ShopSight AI (lecture seule des artefacts d'un run).

Lancement :
    streamlit run src/shopsight/dashboard/app.py -- --run runs/<run_id>

Six vues : Synthèse, Démonstration, Zones, Heatmap, Trajectoires, Preuves M3.

Le dashboard ne recalcule jamais le pipeline : il lit ``manifest.json`` et les
artefacts deja valides. La vue Démonstration lit l'overlay de tracking local
(``overlay.mp4``) ; les autres vues restent des agrégats et n'affichent aucune
image brute de personne en dehors de cette démonstration explicite.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shopsight.dashboard.data import (
    M3_COLUMNS,
    TRACKS_IN_ZONES_LABEL,
    TRACKS_OBSERVED_IN_ZONE_LABEL,
    RunData,
    agreement_counts,
    available_runs,
    choices,
    column_policy_violations,
    default_index,
    display_zone_metrics,
    engagement_by_track,
    engagement_rate,
    filter_m3,
    filter_metrics,
    heatmap_snapshot,
    load_run,
    m3_thresholds,
    normalize_m3,
    select_columns,
    tracking_boxes,
    tracking_frames,
    tracking_zones,
    tracks_in_zones,
    tracks_observed_in_zone,
    video_id,
    video_options,
    zone_names,
)
from shopsight.dashboard.overlay import browser_playable_overlay, is_browser_playable

DECISION_LABELS = {
    "Toutes": "Toutes",
    "E": "E (engage)",
    "not_E": "not_E (non engage)",
    "undecided": "undecided (indecis)",
}
AGREEMENT_LABELS = {
    "Toutes": "Tous",
    "agree": "accord",
    "partial": "partiel",
    "disagree": "desaccord",
}
BROWSE_VIDEO_LABEL = "Parcourir une vidéo…"
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")
OVERLAY_FILENAME = "overlay.mp4"
TRACK_BOX_COLOR = "#2E86DE"
ZONE_FILL_COLOR = "rgba(120, 160, 220, 0.08)"
ZONE_LINE_COLOR = "rgba(120, 160, 220, 0.55)"
MAX_BOX_LABELS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="chemin du dossier de run")
    parser.add_argument("--runs-root", default="runs", help="racine des runs")
    args, _ = parser.parse_known_args()
    return args


@st.cache_data(show_spinner=False)
def cached_run(run_dir: str) -> RunData:
    return load_run(run_dir)


@st.cache_data(show_spinner=False)
def cached_video_options(run_dirs: tuple[str, ...]) -> dict[str, list[str]]:
    return video_options(list(run_dirs))


def _video_path_error(raw: str) -> str | None:
    """Valide un chemin vidéo saisi côté serveur, sans ouvrir le fichier."""
    if not raw.strip():
        return "Saisissez le chemin d'une vidéo."
    path = Path(raw)
    if not path.is_file():
        return "Fichier introuvable."
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        return "Extension attendue : " + ", ".join(VIDEO_SUFFIXES) + "."
    return None


def _sha256_file(path: Path) -> str | None:
    """Empreinte SHA-256 calculée en flux, sans charger la vidéo en mémoire."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@st.cache_data(show_spinner=False)
def cached_video_sha(path: str, size: int, mtime_ns: int) -> str | None:
    """SHA-256 mis en cache ; la taille et le mtime font partie de la clé."""
    return _sha256_file(Path(path))


def cached_run_sha256(run_dirs: tuple[str, ...], sha256: str) -> str | None:
    """Premier run dont la vidéo source porte l'empreinte ``sha256``."""
    for run_dir in run_dirs:
        video = cached_run(run_dir).manifest.get("video") or {}
        if str(video.get("sha256") or "") == sha256:
            return run_dir
    return None


def sidebar(runs_root: str, default_run: str | None) -> str | None:
    st.sidebar.title("ShopSight AI")
    st.sidebar.caption("Analyse offline d'engagement client par zone")

    runs = available_runs(runs_root)
    if default_run and default_run not in runs:
        runs.insert(0, default_run)
    if not runs:
        st.sidebar.error(f"Aucun run dans « {runs_root} ».")
        manual = st.sidebar.text_input("Chemin d'un run", value=default_run or "")
        return manual or None

    options = cached_video_options(tuple(runs))
    labels = [BROWSE_VIDEO_LABEL, "Toutes les vidéos", *sorted(options)]
    default_label = "Toutes les vidéos"
    if default_run:
        for label, paths in options.items():
            if default_run in paths:
                default_label = label
                break
    video_choice = st.sidebar.selectbox(
        "Vidéo (video_id)",
        labels,
        index=labels.index(default_label),
    )

    browse_run: str | None = None
    if video_choice == BROWSE_VIDEO_LABEL:
        raw_path = st.sidebar.text_input(
            "Chemin de la vidéo",
            key="browse_video_path",
            placeholder="C:\\chemin\\vers\\video.mp4",
        )
        error = _video_path_error(raw_path)
        if raw_path and error:
            st.sidebar.warning(error)
        elif raw_path:
            path = Path(raw_path)
            try:
                stat = path.stat()
            except OSError:
                st.sidebar.warning("Fichier devenu illisible.")
            else:
                sha = cached_video_sha(raw_path, stat.st_size, stat.st_mtime_ns)
                browse_run = cached_run_sha256(tuple(runs), sha or "")
                if browse_run:
                    st.sidebar.success(
                        f"Run trouvé pour cette vidéo : `{Path(browse_run).name}`."
                    )
                else:
                    st.sidebar.info(
                        "Aucun run n'a analysé cette vidéo. "
                        "Le dashboard ne relance pas le pipeline. "
                        "Lancez `shopsight run --video … --zones …` hors du dashboard."
                    )

    candidates = (
        runs
        if video_choice in (BROWSE_VIDEO_LABEL, "Toutes les vidéos")
        else options.get(video_choice, runs)
    )
    if not candidates:
        candidates = runs

    index = default_index(candidates, browse_run or default_run)
    selected = st.sidebar.selectbox("Run", candidates, index=index)
    st.sidebar.divider()
    st.sidebar.caption("Le dashboard ne recalcule rien : il lit les artefacts.")
    with st.sidebar.expander("Site vitrine (hors produit)"):
        st.markdown(
            "**Vitrine institutionnelle et commerciale** distincte du produit "
            "technique évalué. Aucune interface d'analyse vidéo. "
            "Aucune métrique nouvelle."
        )
        st.markdown("[Ouvrir la vitrine](http://127.0.0.1:8765/)")
        st.caption("Nécessite : `py -3 -m http.server 8765 --directory web`")
    return selected


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "n/d"


def _field_table(fields: list[tuple[str, Any]]) -> None:
    """Affiche des paires libellé/valeur sans rendre un dictionnaire Python."""
    st.dataframe(
        pd.DataFrame(fields, columns=["Champ", "Valeur"]).astype(str),
        width="stretch",
        hide_index=True,
    )


def render_header(data: RunData) -> None:
    manifest = data.manifest
    st.title("ShopSight AI — Engagement par zone")
    st.caption(
        f"`video_id` : {video_id(manifest)} · run : `{manifest.get('run_id', 'inconnu')}`"
    )

    if data.missing:
        st.warning(
            "Artefacts absents ou illisibles : "
            + ", ".join(f"`{name}`" for name in data.missing)
            + ". Les vues concernees affichent un message explicite ; aucun chiffre "
            "n'est fabrique.",
            icon="⚠️",
        )

    violations = column_policy_violations(data.tables)
    if violations:
        st.error(
            "Colonnes potentiellement PII détectées, affichage interrompu : "
            + ", ".join(violations)
        )


def tab_summary(data: RunData) -> None:
    manifest = data.manifest
    if not manifest:
        st.error(
            "Manifeste absent ou illisible : la Synthèse ne peut pas être affichée. "
            "Relancez le pipeline pour produire un run complet."
        )
        return

    processing = manifest.get("processing") or {}
    summary = manifest.get("summary") or {}
    video = manifest.get("video") or {}

    st.subheader("Volume et traitement")
    volume = st.columns(4)
    volume[0].metric("Tracks", f"{summary.get('n_tracks', 'n/d')}")
    volume[1].metric("Frames", f"{processing.get('n_frames_processed', 'n/d')}")
    volume[2].metric("Débit", _fmt(processing.get("fps_throughput"), 1, " fps"))
    volume[3].metric("Durée", _fmt(processing.get("wall_time_s"), 1, " s"))

    st.subheader("Engagement et réconciliation")
    reconciliation = st.columns(3)
    rate = engagement_rate(data)
    reconciliation[0].metric(
        "Engagement",
        _fmt(rate * 100, 1, " %") if rate is not None else "n/d",
        help="Taux d'engagement : toutes les observations du run sont comptées.",
    )
    in_zones = tracks_in_zones(data.table("observations"))
    reconciliation[1].metric(
        "Tracks en zone (hist.)",
        f"{in_zones}" if in_zones is not None else "n/d",
        help=(
            f"{TRACKS_IN_ZONES_LABEL} (libellé historique) : tracks distincts vus "
            "dans au moins une zone, toutes couches confondues. Cet indicateur "
            "n'est pas additif avec les compteurs par zone."
        ),
    )
    observed_in_zone = tracks_observed_in_zone(data.table("observations"))
    reconciliation[2].metric(
        "Tracks en zone",
        f"{observed_in_zone}" if observed_in_zone is not None else "n/d",
        help=(
            f"{TRACKS_OBSERVED_IN_ZONE_LABEL} : tracks distincts avec au moins "
            "une observation en zone valide (layer et zone_id, repli zone_name) ; "
            "0 si aucune observation n'est zonée. Un track n'est pas une personne : "
            "ce n'est pas un nombre de visiteurs uniques."
        ),
    )

    threshold, margin = m3_thresholds(manifest)
    m3_frame, m3_source = normalize_m3(
        data.table("observations"),
        data.table("engagement"),
        threshold=threshold,
        margin=margin,
    )
    counts = agreement_counts(m3_frame)
    st.divider()
    st.subheader("Preuves M3 — état synthétique")
    m3_columns = st.columns(5)
    m3_columns[0].metric("Observations M3", counts["n"])
    m3_columns[1].metric("Accord", counts["agree"])
    m3_columns[2].metric("Partiel", counts["partial"])
    m3_columns[3].metric("Désaccord", counts["disagree"])
    m3_columns[4].metric("Taux d'accord", _fmt(float(counts["agreement_rate"]) * 100, 1, " %"))
    if m3_source == "engagement":
        st.caption(
            "`observations.parquet` absent : compteurs dérivés de `engagement.parquet` "
            "avec les mêmes fonctions que le pipeline."
        )
    elif m3_source == "absent":
        st.info("Aucune preuve M3 dans ce run.")

    st.divider()
    st.subheader("Engagement par ID")
    per_track = engagement_by_track(m3_frame)
    if per_track.empty:
        st.info("Aucun engagement par identifiant de suivi : preuves M3 absentes.")
    else:
        track_columns = st.columns(4)
        engaged_tracks = int((per_track["engagement_rate"] > 0).sum())
        track_columns[0].metric("Tracks", len(per_track))
        track_columns[1].metric("Tracks engagés", engaged_tracks)
        track_columns[2].metric(
            "Taux moyen (par track)",
            _fmt(float(per_track["engagement_rate"].mean()) * 100, 1, " %"),
        )
        track_columns[3].metric(
            "Taux médian (par track)",
            _fmt(float(per_track["engagement_rate"].median()) * 100, 1, " %"),
        )
        st.dataframe(per_track.round(3), width="stretch", hide_index=True)
        st.caption(
            "Chaque ligne correspond à un identifiant de suivi (`track_id`) : ce n'est pas "
            "une identité de personne. Le taux d'engagement est calculé sur les observations "
            "décidées (E/not_E) du track, avec les mêmes règles que le pipeline."
        )

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Vidéo source")
        _field_table(
            [
                (
                    "Résolution",
                    f"{video['width']}×{video['height']}"
                    if {"width", "height"} <= set(video)
                    else "n/d",
                ),
                ("FPS", round(video["fps"], 3) if "fps" in video else "n/d"),
                ("Frames", video.get("frame_count", "n/d")),
                ("Durée", _fmt(video.get("duration_s"), 1, " s")),
                (
                    "SHA-256",
                    str(video["sha256"])[:16] + "…" if "sha256" in video else "n/d",
                ),
            ]
        )
    with right:
        st.subheader("Traitement")
        _field_table(
            [
                ("Stride", processing.get("sample_stride", "n/d")),
                ("FPS effectif", processing.get("fps_effective", "n/d")),
                ("Modèle", (manifest.get("model") or {}).get("path", "n/d")),
                ("Croyance moyenne (E)", _fmt(summary.get("mean_belief_e"), 3)),
                ("Conflit moyen", _fmt(summary.get("mean_conflict"), 3)),
            ]
        )

    stages = processing.get("stage_seconds") or {}
    if stages:
        st.divider()
        st.subheader("Temps par étape")
        figure = go.Figure(
            go.Bar(
                x=list(stages.keys()),
                y=list(stages.values()),
                marker_color="#3498db",
                hovertemplate="%{x}: %{y:.3f} s<extra></extra>",
            )
        )
        figure.update_layout(
            height=300,
            xaxis_title="étape",
            yaxis_title="secondes",
            showlegend=False,
        )
        st.plotly_chart(figure, width="stretch")

    with st.expander("Qualité, limites et traçabilité"):
        st.markdown("**Limites assumées**")
        for limitation in manifest.get("limitations", []):
            st.write(f"- {limitation}")
        st.markdown("**États d'évaluation**")
        reid = manifest.get("reid") or {}
        m3 = manifest.get("m3") or {}
        _field_table(
            [
                ("evaluation_scope", manifest.get("evaluation_scope", "inconnu")),
                (
                    "tracking",
                    (manifest.get("tracking") or {}).get("metrics_status", "n/d"),
                ),
                ("re-id same-camera", reid.get("metrics_status", "n/d")),
                ("re-id cross-camera", reid.get("cross_camera_status", "n/d")),
                ("calibration M3", m3.get("calibration_status", "n/d")),
            ]
        )
        st.markdown("**Reproductibilité**")
        _field_table(
            [
                ("run_id", manifest.get("run_id", "n/d")),
                ("config_sha256", manifest.get("config_sha256", "n/d")),
                ("zones_sha256", (manifest.get("zones") or {}).get("sha256", "n/d")),
                ("début (UTC)", manifest.get("created_at_utc", "n/d")),
                ("fin (UTC)", manifest.get("finished_at_utc", "n/d")),
            ]
        )
        st.markdown("**Environnement et versions**")
        st.json(
            {
                "environment": manifest.get("environment", {}),
                "versions": manifest.get("versions", {}),
            }
        )
        st.markdown("**Configuration complète**")
        st.json(manifest.get("config", {}))


def tab_zones(data: RunData) -> None:
    metrics = data.table("zone_metrics")
    if metrics.empty:
        st.info("Aucune zone observée : `zone_metrics.parquet` absent ou vide.")
        return

    st.subheader("Filtres")
    layer_col, category_col, zone_col = st.columns(3)
    layers = sorted(str(value) for value in metrics["layer"].dropna().unique())
    layer = layer_col.selectbox("Couche", layers, key="zones_layer")
    subset = filter_metrics(metrics, layer=layer)
    categories = ["Toutes", *choices(subset, "category")]
    category = category_col.selectbox("Catégorie", categories, key="zones_category")
    zones = ["Toutes", *zone_names(metrics, layer)]
    zone = zone_col.selectbox("Zone", zones, key="zones_zone")

    filtered = filter_metrics(
        metrics,
        layer=layer,
        category=None if category == "Toutes" else category,
        zone=None if zone == "Toutes" else zone,
    )
    if filtered.empty:
        st.info("Aucune zone ne correspond à ces filtres.")
        return

    st.subheader("Indicateurs par zone")
    st.dataframe(
        display_zone_metrics(filtered).round(3),
        width="stretch",
        hide_index=True,
    )

    left, right = st.columns(2)
    if {"zone_name", "total_dwell_s"} <= set(filtered.columns):
        with left:
            figure = px.bar(
                filtered,
                x="zone_name",
                y="total_dwell_s",
                color="zone_name",
                title="Temps de sejour cumule (s)",
            )
            figure.update_layout(showlegend=False, height=340)
            st.plotly_chart(figure, width="stretch")
    if {"zone_name", "presence_rate"} <= set(filtered.columns):
        with right:
            figure = px.bar(
                filtered,
                x="zone_name",
                y="presence_rate",
                color="zone_name",
                title="Taux de presence",
            )
            figure.update_layout(showlegend=False, height=340, yaxis_range=[0, 1])
            st.plotly_chart(figure, width="stretch")

    transitions = data.table("transitions")
    if not transitions.empty and "layer" in transitions.columns:
        subset_transitions = transitions[transitions["layer"] == layer].copy()
        if not subset_transitions.empty:
            from_column = ["from_zone_name"]
            if "from_zone" in subset_transitions.columns:
                subset_transitions["from_zone"] = (
                    subset_transitions["from_zone"]
                    .astype("Int64")
                    .astype("string")
                    .fillna("debut")
                )
                from_column = ["from_zone"]
            st.subheader("Transitions entre zones")
            st.dataframe(
                select_columns(
                    subset_transitions,
                    [*from_column, "to_zone_name", "count", "share_from_origin"],
                ),
                width="stretch",
                hide_index=True,
            )


def tab_heatmap(data: RunData) -> None:
    snapshot = heatmap_snapshot(data.root)
    if snapshot is None:
        st.info(
            "Heatmap absente : `heatmap.npz` est introuvable ou illisible. "
            "Aucune image de remplacement n'est inventée."
        )
        return

    st.subheader("Indicateurs")
    columns = st.columns(4)
    columns[0].metric("Points de pied", f"{snapshot['n_points']:,}".replace(",", " "))
    columns[1].metric("Résolution", f"{snapshot['width']}×{snapshot['height']}")
    columns[2].metric("Pic de densité", _fmt(snapshot["max_count"], 1))
    columns[3].metric("Cellules non nulles", f"{snapshot['nonzero_cells']:,}".replace(",", " "))

    render = data.root / "heatmap.png"
    if render.is_file():
        st.subheader("Rendu gaussien (agrégat)")
        st.image(str(render), width="stretch")

    st.subheader("Matrice brute interactive")
    figure = px.imshow(
        snapshot["raw"],
        origin="upper",
        aspect="auto",
        color_continuous_scale="Jet",
        labels={"x": "x (px)", "y": "y (px)", "color": "points"},
    )
    figure.update_layout(height=430)
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Agrégat de points de pied à la résolution de la vidéo : aucune image de "
        "personne, aucun crop et aucune donnée biométrique. La matrice brute de "
        "`heatmap.npz` reste la donnée ; le PNG n'est qu'un rendu."
    )


def tracking_figure(
    boxes: list[dict[str, Any]],
    zones: list[dict[str, Any]],
    width: int,
    height: int,
) -> go.Figure:
    """Figure vectorielle : rectangles de boîtes et polygones de zones uniquement.

    Aucun trace d'image, aucun crop et aucune lecture vidéo : la figure est
    entierement reconstruite à partir des coordonnees de ``tracks.parquet``.
    """
    figure = go.Figure()
    for zone in zones:
        polygon = zone.get("polygon") or []
        if len(polygon) < 3:
            continue
        path = "M " + " L ".join(f"{x:g},{y:g}" for x, y in polygon) + " Z"
        figure.add_shape(
            type="path",
            path=path,
            fillcolor=ZONE_FILL_COLOR,
            line={"color": ZONE_LINE_COLOR, "width": 1},
        )
    for index, box in enumerate(boxes):
        figure.add_shape(
            type="rect",
            x0=box["x1"],
            y0=box["y1"],
            x1=box["x2"],
            y1=box["y2"],
            line={"color": TRACK_BOX_COLOR, "width": 2},
        )
        if index < MAX_BOX_LABELS:
            figure.add_annotation(
                x=box["x1"],
                y=max(box["y1"] - 6, 0),
                text=f"#{box['track_id']}",
                showarrow=False,
                font={"size": 9, "color": TRACK_BOX_COLOR},
            )
    figure.update_layout(
        height=520,
        xaxis={"range": [0, width], "scaleanchor": "y", "scaleratio": 1},
        yaxis={"range": [height, 0]},
        showlegend=False,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
    )
    return figure


def overlay_path(run_dir: Path, manifest: dict[str, Any]) -> Path | None:
    """Overlay de tracking déclaré par le manifeste, avec repli ``overlay.mp4``.

    Retourne ``None`` si aucun fichier non vide n'existe : aucune vidéo de
    remplacement n'est inventée.
    """
    declared = (manifest.get("artifacts") or {}).get("overlay")
    candidates: list[Path] = []
    if declared:
        candidate = Path(str(declared))
        candidates.append(candidate if candidate.is_absolute() else run_dir / candidate)
    candidates.append(run_dir / OVERLAY_FILENAME)
    for candidate in candidates:
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        except OSError:
            continue
    return None


def declared_shelf_segments(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Segments d'étagère publiables déclarés par le run, normalisés ``0..1``.

    Seuls les segments à la fois validés géométriquement et confirmés
    visuellement sont retenus : ce sont exactement ceux qui alimentent la
    distance bbox-segment. Un segment incomplet ou hors cadre est ignoré.
    """
    block = manifest.get("shelf_line_distance") or {}
    entries = block.get("segments") or []
    segments: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if not entry.get("geometry_valid") or not entry.get("visual_confirmed"):
            continue
        segment_id = str(entry.get("segment_id") or "").strip()
        if not segment_id:
            continue
        coordinates = entry.get("coordinates")
        source = coordinates if isinstance(coordinates, dict) else entry
        try:
            values = [float(source[name]) for name in ("x1", "y1", "x2", "y2")]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            continue
        segments.append(
            {
                "segment_id": segment_id,
                "x1": values[0],
                "y1": values[1],
                "x2": values[2],
                "y2": values[3],
            }
        )
    return sorted(segments, key=lambda item: item["segment_id"])


def _video_format(path: Path) -> str:
    """MIME type adapté au conteneur servi (MP4 par défaut, WebM en repli)."""
    return "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"


def tracking_demo(data: RunData) -> None:
    """Démonstration explicite : overlay vidéo du run courant, jamais un KPI."""
    st.subheader("Démonstration — tracking overlay")
    overlay = overlay_path(data.root, data.manifest)
    if overlay is None:
        st.info(
            "Overlay absent : `overlay.mp4` est introuvable ou vide pour ce run. "
            "Aucune vidéo de remplacement n'est affichée."
        )
        return

    segments = declared_shelf_segments(data.manifest)
    st.warning(
        "Vidéo de démonstration : l'overlay réaffiche la vidéo source avec les "
        "boîtes et numéros de suivi ; quand le run les déclare, les segments "
        "d'étagère utilisés sont tracés. Résultats en distribution (`same_clip`) "
        "sur un seul clip : ce n'est ni une performance produit, ni une preuve de "
        "généralisation. Les personnes apparaissent à l'image, mais aucune "
        "identité n'est établie.",
        icon="⚠️",
    )
    with st.spinner("Préparation de la vidéo pour lecture dans le navigateur…"):
        playable = browser_playable_overlay(overlay, segments=segments or None)
    if not is_browser_playable(playable):
        st.error(
            "Le navigateur ne peut pas lire le codec de cet overlay et la "
            "conversion locale a échoué. Le fichier reste disponible dans le "
            f"run : `{overlay}`."
        )
        return
    st.video(str(playable), format=_video_format(playable))
    size_mb = overlay.stat().st_size / (1024 * 1024)
    st.caption(
        f"`{overlay.name}` — {size_mb:.1f} Mo. Les numéros sont des identifiants "
        "de suivi, pas des personnes identifiées. Cette démonstration est locale "
        "au run sélectionné et ne modifie aucun indicateur."
    )
    if segments:
        st.caption(
            "Segments d'étagère déclarés par ce run : "
            + ", ".join(f"`{segment['segment_id']}`" for segment in segments)
            + "."
        )
    if playable != overlay:
        st.caption("Vidéo convertie localement pour la lecture dans le navigateur.")


def tab_trajectories(data: RunData) -> None:
    all_tracks = data.table("tracks")
    if all_tracks.empty:
        st.info("Aucune trajectoire : `tracks.parquet` absent ou vide.")
        return

    tracks = all_tracks

    st.subheader("Filtres")
    layer_col, zone_col = st.columns(2)
    zone_metrics = data.table("zone_metrics")
    layers = [("functional", "Fonctionnelle"), ("commercial", "Commerciale")]
    layer_key = layer_col.selectbox(
        "Couche",
        [key for key, _ in layers],
        format_func=dict(layers).get,
        key="traj_layer",
    )
    zone_column = "functional_zone_id" if layer_key == "functional" else "commercial_zone_id"

    zones = ["Toutes", *zone_names(zone_metrics, layer_key)] if not zone_metrics.empty else ["Toutes"]
    zone = zone_col.selectbox("Zone", zones, key="traj_zone")

    subset = tracks
    zone_id: int | None = None
    if zone != "Toutes" and not zone_metrics.empty:
        match = zone_metrics[
            (zone_metrics["layer"] == layer_key) & (zone_metrics["zone_name"] == zone)
        ]
        if not match.empty and zone_column in subset.columns:
            zone_id = int(match["zone_id"].iloc[0])
            subset = subset[subset[zone_column] == zone_id]
    if subset.empty:
        st.info("Aucune trajectoire ne correspond à ces filtres.")
        return

    track_ids = sorted(subset["track_id"].unique())
    if not track_ids:
        st.info("Aucune trajectoire dans cette sélection.")
        return
    upper = min(30, len(track_ids))
    limit = st.slider(
        "Nombre de tracks affichés",
        1,
        upper,
        min(8, upper),
        key="traj_limit",
    )
    selected = track_ids[:limit]
    sample = subset[subset["track_id"].isin(selected)]

    figure = go.Figure()
    for track_id, group in sample.groupby("track_id", sort=True):
        group = group.sort_values("frame_idx")
        figure.add_trace(
            go.Scatter(
                x=group["x"],
                y=group["y"],
                mode="lines+markers",
                name=f"#{track_id}",
                marker={"size": 2},
                line={"width": 1},
            )
        )
    figure.update_layout(
        height=520,
        xaxis_title="x (px)",
        yaxis_title="y (px)",
        yaxis={"autorange": "reversed"},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Coordonnées en pixels, sans calibration métrique. Les tracks sont des "
        "identités de suivi, pas des personnes identifiées."
    )

    st.subheader("Vue schématique d'une frame")
    frame_source = all_tracks
    if zone_id is not None and zone_column in frame_source.columns:
        frame_source = frame_source[frame_source[zone_column] == zone_id]
    frames = tracking_frames(frame_source)
    if not frames:
        st.info("Aucune frame exploitable pour le rendu vectoriel.")
    else:
        video = data.manifest.get("video") or {}
        fps = float(video.get("fps") or 0)
        frame_idx = st.selectbox(
            "Frame",
            frames,
            index=len(frames) // 2,
            format_func=lambda value: str(value)
            if fps <= 0
            else f"{value} (t ≈ {value / fps:.2f} s)",
            key="traj_frame",
        )
        boxes = tracking_boxes(frame_source, frame_idx)
        if not boxes:
            st.info("Aucune boîte exploitable sur cette frame.")
        else:
            width = int(video.get("width") or 640)
            height = int(video.get("height") or 360)
            zones = tracking_zones(data.manifest, data.root, layer_key)
            if not zones:
                st.info(
                    "Polygones de zones indisponibles dans le `zones.json` déclaré : "
                    "le rendu affiche uniquement les boîtes."
                )
            st.plotly_chart(tracking_figure(boxes, zones, width, height), width="stretch")
            st.caption(
                "Rendu vectoriel reconstruit à partir des boîtes de `tracks.parquet` : "
                "aucune frame vidéo, aucun crop de personne et aucune biométrie. "
                "Les numéros sont des identifiants de suivi, pas des personnes "
                "identifiées."
            )

    visits = data.table("visits")
    if not visits.empty:
        with st.expander("Visites reconstituées (MS5)"):
            st.dataframe(
                select_columns(
                    visits,
                    [
                        "visit_id",
                        "n_tracklets",
                        "n_observations",
                        "zone_sequence",
                        "revisit_count",
                        "link_method",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )


def tab_m3(data: RunData) -> None:
    threshold, margin = m3_thresholds(data.manifest)
    frame, source = normalize_m3(
        data.table("observations"),
        data.table("engagement"),
        threshold=threshold,
        margin=margin,
    )
    if frame.empty:
        st.info(
            "Aucune preuve M3 : `observations.parquet` et `engagement.parquet` sont "
            "absents ou vides."
        )
        return
    if source == "engagement":
        st.warning(
            "`observations.parquet` absent : repli sur `engagement.parquet`. Les codes "
            "compacts et l'accord sont recalculés avec la même règle que le pipeline ; "
            "aucune décision n'est inventée.",
            icon="⚠️",
        )
    st.caption("Preuves M3 : toutes les observations du run sont affichées.")

    zone_metrics = data.table("zone_metrics")
    layers = sorted(str(value) for value in frame["layer"].dropna().unique())
    if not layers:
        st.info("Aucune couche exploitable dans les preuves M3.")
        return

    st.subheader("Filtres")
    columns = st.columns(5)
    layer = columns[0].selectbox("Couche", layers, key="m3_layer")
    layer_subset = filter_m3(frame, zone_metrics, layer=layer)
    categories = ["Toutes", *choices(layer_subset, "category")]
    category = columns[1].selectbox("Catégorie", categories, key="m3_category")
    zones = ["Toutes", *zone_names(zone_metrics, layer)]
    zone = columns[2].selectbox("Zone", zones, key="m3_zone")
    decision = columns[3].selectbox(
        "Décision DST",
        list(DECISION_LABELS),
        format_func=DECISION_LABELS.get,
        key="m3_decision",
    )
    agreement = columns[4].selectbox(
        "Accord",
        list(AGREEMENT_LABELS),
        format_func=AGREEMENT_LABELS.get,
        key="m3_agreement",
    )

    filtered = filter_m3(
        frame,
        zone_metrics,
        layer=layer,
        category=None if category == "Toutes" else category,
        zone=None if zone == "Toutes" else zone,
        decision=None if decision == "Toutes" else decision,
        agreement=None if agreement == "Toutes" else agreement,
    )
    if filtered.empty:
        st.info("Aucune observation M3 ne correspond à ces filtres.")
        return

    counts = agreement_counts(filtered)
    metrics = st.columns(5)
    metrics[0].metric("Observations", counts["n"])
    metrics[1].metric("Accord", counts["agree"])
    metrics[2].metric("Partiel", counts["partial"])
    metrics[3].metric("Désaccord", counts["disagree"])
    metrics[4].metric("Taux d'accord", _fmt(float(counts["agreement_rate"]) * 100, 1, " %"))

    st.subheader("Engagement par ID")
    per_track = engagement_by_track(filtered)
    if per_track.empty:
        st.info("Aucun identifiant de suivi exploitable pour cette sélection.")
    else:
        track_metrics = st.columns(4)
        engaged_tracks = int((per_track["engagement_rate"] > 0).sum())
        track_metrics[0].metric("Tracks", len(per_track))
        track_metrics[1].metric("Tracks engagés", engaged_tracks)
        track_metrics[2].metric(
            "Taux moyen (par track)",
            _fmt(float(per_track["engagement_rate"].mean()) * 100, 1, " %"),
        )
        track_metrics[3].metric(
            "Taux médian (par track)",
            _fmt(float(per_track["engagement_rate"].median()) * 100, 1, " %"),
        )
        st.dataframe(
            per_track.round(3),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Chaque ligne correspond à un identifiant de suivi (`track_id`) : ce n'est pas "
            "une identité de personne. Le taux d'engagement est calculé sur les observations "
            "décidées (E/not_E) du track, avec les mêmes règles que le pipeline."
        )

    st.subheader("Détail des preuves")
    st.dataframe(
        select_columns(filtered, M3_COLUMNS).round(3),
        width="stretch",
        hide_index=True,
    )

    if {"weighted_score", "dst_belief"} <= set(filtered.columns):
        st.subheader("Score pondéré vs croyance Dempster-Shafer")
        figure = px.scatter(
            filtered,
            x="weighted_score",
            y="dst_belief",
            color="agreement",
            hover_data=[
                column
                for column in ("zone_name", "track_uid", "decision", "dst_uncertainty", "dst_conflict")
                if column in filtered.columns
            ],
            labels={"weighted_score": "score pondéré", "dst_belief": "Bel(E)"},
        )
        figure.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1,
            line={"dash": "dot", "color": "#888"},
        )
        figure.update_layout(height=430)
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Écart à la diagonale = divergence entre la lecture additive et la théorie "
            "des fonctions de croyance. `undecided` signale un manque d'évidence, pas "
            "une erreur."
        )

    zone_engagement = data.table("zone_engagement")
    if not zone_engagement.empty:
        display = zone_engagement
        if "layer" in display.columns:
            display = display[display["layer"] == layer]
        if not display.empty:
            st.subheader("Agrégation par zone")
            st.dataframe(
                select_columns(
                    display,
                    [
                        "layer",
                        "zone_name",
                        "n_tracks",
                        "engagement_rate",
                        "mean_weighted_score",
                        "mean_belief_e",
                        "mean_uncertainty",
                        "mean_conflict",
                        "decision",
                    ],
                ).round(3),
                width="stretch",
                hide_index=True,
            )

    calibration = (data.manifest.get("m3") or {}).get("calibration_status", "PENDING")
    st.caption(
        "L'accord mesure la cohérence interne de deux heuristiques, pas leur justesse "
        f"terrain. Calibration M3 : `{calibration}` tant qu'aucune étiquette "
        "`observation_id,label` n'existe. Engagement observé ≠ intention d'achat."
    )


def main() -> None:
    args = parse_args()
    st.set_page_config(
        page_title="ShopSight AI",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    selected = sidebar(args.runs_root, args.run)
    if not selected:
        st.info("Selectionnez un run dans la barre laterale.")
        return

    run_dir = Path(selected)
    if not (run_dir / "manifest.json").is_file():
        st.error(
            f"Manifeste introuvable dans `{run_dir}`. Verifiez le chemin du run ou "
            "relancez le pipeline."
        )
        return

    data = cached_run(str(run_dir))
    render_header(data)

    tabs = st.tabs(
        ["Synthèse", "Démonstration", "Zones", "Heatmap", "Trajectoires", "Preuves M3"]
    )
    with tabs[0]:
        tab_summary(data)
    with tabs[1]:
        tracking_demo(data)
    with tabs[2]:
        tab_zones(data)
    with tabs[3]:
        tab_heatmap(data)
    with tabs[4]:
        tab_trajectories(data)
    with tabs[5]:
        tab_m3(data)


if __name__ == "__main__":
    main()
