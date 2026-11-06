"""Dashboard analytique ShopSight AI (lecture seule des artefacts d'un run).

Lancement :
    streamlit run src/shopsight/dashboard/app.py -- --run runs/<run_id>

Le dashboard ne recalcule rien : il lit ``manifest.json``, ``tracks.parquet``,
``zone_metrics.parquet``, ``engagement.parquet`` et ``heatmap.npz``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shopsight.artifacts import read_json, read_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="chemin du dossier de run")
    parser.add_argument("--runs-root", default="runs", help="racine des runs")
    args, _ = parser.parse_known_args()
    return args


@st.cache_data(show_spinner=False)
def load_run(run_dir: str) -> dict:
    root = Path(run_dir)
    return {
        "root": root,
        "manifest": read_json(root / "manifest.json"),
        "tracks": read_table(root / "tracks.parquet"),
        "zone_metrics": read_table(root / "zone_metrics.parquet"),
        "engagement": read_table(root / "engagement.parquet"),
        "zone_engagement": read_table(root / "zone_engagement.csv"),
        "transitions": read_table(root / "transitions.csv"),
    }


def available_runs(runs_root: str) -> list[str]:
    root = Path(runs_root)
    if not root.is_dir():
        return []
    return sorted(
        [str(path) for path in root.iterdir() if (path / "manifest.json").is_file()],
        reverse=True,
    )


def default_index(runs: list[str], default_run: str | None) -> int:
    """Index du run demande, sinon 0 (liste triee du plus recent au plus ancien)."""
    return runs.index(default_run) if default_run in runs else 0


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

    index = default_index(runs, default_run)
    selected = st.sidebar.selectbox("Run", runs, index=index)
    st.sidebar.divider()
    st.sidebar.caption("Le dashboard ne recalcule rien : il lit les artefacts.")
    return selected


def render_header(manifest: dict) -> None:
    st.title("ShopSight AI — Engagement par zone")
    scope = manifest.get("evaluation_scope", "inconnu")
    if scope == "same_clip":
        st.warning(
            "**Portee de l'evaluation : `same_clip`.** Le modele a ete entraine sur des frames "
            "du meme clip. Les chiffres ne mesurent pas une generalisation a un autre magasin.",
            icon="⚠️",
        )
    else:
        st.info(f"Portee de l'evaluation : `{scope}`")


def tab_summary(data: dict) -> None:
    manifest = data["manifest"]
    processing = manifest["processing"]
    summary = manifest["summary"]
    video = manifest["video"]

    columns = st.columns(5)
    columns[0].metric("Tracks suivis", f"{summary['n_tracks']}")
    columns[1].metric("Frames traitees", f"{processing['n_frames_processed']}")
    columns[2].metric("Debit", f"{processing['fps_throughput']:.1f} fps")
    columns[3].metric("Duree du run", f"{processing['wall_time_s']:.1f} s")
    columns[4].metric("Taux d'engagement", f"{summary.get('engagement_rate', 0.0) * 100:.1f} %")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Video source")
        st.write(
            {
                "Resolution": f"{video['width']}×{video['height']}",
                "FPS": round(video["fps"], 3),
                "Frames": video["frame_count"],
                "Duree": f"{video['duration_s']:.1f} s",
                "SHA-256": video["sha256"][:16] + "…",
            }
        )
    with right:
        st.subheader("Traitement")
        st.write(
            {
                "Stride": processing["sample_stride"],
                "FPS effectif": processing["fps_effective"],
                "Modele": manifest["model"]["path"],
                "Croyance moyenne (E)": round(summary["mean_belief_e"], 3),
                "Conflit moyen": round(summary["mean_conflict"], 3),
            }
        )

    st.divider()
    st.subheader("Temps par etape")
    stages = processing["stage_seconds"]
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
        xaxis_title="etape",
        yaxis_title="secondes",
        showlegend=False,
    )
    st.plotly_chart(figure, width="stretch")


def tab_zones(data: dict) -> None:
    metrics = data["zone_metrics"]
    if metrics.empty:
        st.info("Aucune zone observee.")
        return

    layer = st.radio("Couche", sorted(metrics["layer"].unique()), horizontal=True)
    subset = metrics[metrics["layer"] == layer].copy()

    st.subheader("Indicateurs par zone")
    st.dataframe(
        subset[
            [
                "zone_name", "category", "n_tracks", "n_visits", "total_dwell_s",
                "mean_dwell_s", "median_dwell_s", "presence_rate", "revisits",
            ]
        ].round(3),
        width="stretch",
        hide_index=True,
    )

    left, right = st.columns(2)
    with left:
        figure = px.bar(
            subset,
            x="zone_name",
            y="total_dwell_s",
            color="zone_name",
            title="Temps de sejour cumule (s)",
        )
        figure.update_layout(showlegend=False, height=340)
        st.plotly_chart(figure, width="stretch")
    with right:
        figure = px.bar(
            subset,
            x="zone_name",
            y="presence_rate",
            color="zone_name",
            title="Taux de presence",
        )
        figure.update_layout(showlegend=False, height=340, yaxis_range=[0, 1])
        st.plotly_chart(figure, width="stretch")

    transitions = data["transitions"]
    if not transitions.empty:
        subset_transitions = transitions[transitions["layer"] == layer].copy()
        subset_transitions["from_zone"] = (
            subset_transitions["from_zone"].astype("Int64").astype("string").fillna("debut")
        )
        st.subheader("Transitions entre zones")
        st.dataframe(subset_transitions, width="stretch", hide_index=True)


def tab_trajectories(data: dict) -> None:
    root: Path = data["root"]
    heatmap_png = root / "heatmap.png"
    if heatmap_png.is_file():
        st.subheader("Heatmap de densite (points de pied)")
        st.image(str(heatmap_png), width="stretch")
        st.caption(
            "La matrice brute est conservee dans `heatmap.npz` ; le PNG est un rendu "
            "gaussien normalise par son maximum."
        )
    else:
        st.info("Heatmap absente de ce run.")

    tracks = data["tracks"]
    if tracks.empty:
        return
    st.subheader("Trajectoires echantillonnees")
    track_ids = sorted(tracks["track_id"].unique())
    limit = st.slider("Nombre de tracks affiches", 1, min(30, len(track_ids)), min(8, len(track_ids)))
    selected = track_ids[:limit]
    subset = tracks[tracks["track_id"].isin(selected)]

    figure = go.Figure()
    for track_id, group in subset.groupby("track_id"):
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


def tab_engagement(data: dict) -> None:
    zone_engagement = data["zone_engagement"]
    engagement = data["engagement"]
    if zone_engagement.empty:
        st.info("Aucun engagement calcule.")
        return

    st.subheader("Synthese M3 par zone")
    display = zone_engagement.copy()
    if "engagement_rate" not in display.columns:
        decided = display["n_engaged"] + display["n_not_engaged"]
        display["engagement_rate"] = display["n_engaged"] / decided.clip(lower=1)
    display["decision"] = display["decision"].map(
        {"engaged": "engage", "not_engaged": "non engage", "undecided": "indecis"}
    )
    st.dataframe(
        display[
            [
                "layer", "zone_name", "n_tracks", "engagement_rate", "mean_weighted_score",
                "mean_belief_e", "mean_plausibility_e", "mean_uncertainty", "mean_conflict",
                "decision",
            ]
        ].round(3),
        width="stretch",
        hide_index=True,
    )

    figure = px.scatter(
        display,
        x="mean_weighted_score",
        y="mean_belief_e",
        size="n_tracks",
        color="engagement_rate",
        color_continuous_scale="RdYlGn",
        range_color=[0, 1],
        hover_data=["zone_name", "mean_conflict", "mean_uncertainty", "decision"],
        title="Score pondere (x) vs croyance Dempster-Shafer (y), couleur = taux d'engagement",
    )
    figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot", "color": "#888"})
    figure.update_layout(height=430)
    st.plotly_chart(figure, width="stretch")

    st.caption(
        "Ecart a la diagonale = divergence entre l'approche lineaire et la theorie des "
        "fonctions de croyance. `undecided` signale un manque d'evidence, pas une erreur."
    )

    if not engagement.empty:
        st.subheader("Detail par track et par zone")
        layer = st.radio("Couche", sorted(engagement["layer"].unique()), horizontal=True, key="eng_layer")
        subset = engagement[engagement["layer"] == layer].copy()
        st.dataframe(
            subset[
                [
                    "zone_name", "track_id", "dwell_s", "revisits", "v_T", "v_D", "v_V",
                    "weighted_score", "belief_e", "plausibility_e", "uncertainty", "conflict", "decision",
                ]
            ].round(3),
            width="stretch",
            hide_index=True,
        )


def tab_quality(data: dict) -> None:
    manifest = data["manifest"]
    st.subheader("Limites assumees")
    for limitation in manifest.get("limitations", []):
        st.write(f"- {limitation}")

    st.divider()
    st.subheader("Environnement et versions")
    st.json({"environment": manifest.get("environment", {}), "versions": manifest.get("versions", {})})

    st.divider()
    st.subheader("Reproductibilite")
    st.write(
        {
            "run_id": manifest["run_id"],
            "config_sha256": manifest["config_sha256"],
            "zones_sha256": manifest["zones"]["sha256"],
            "debut (UTC)": manifest["created_at_utc"],
            "fin (UTC)": manifest["finished_at_utc"],
        }
    )

    with st.expander("Configuration complete"):
        st.json(manifest["config"])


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
        st.error(f"Manifeste introuvable dans {run_dir}")
        return

    data = load_run(str(run_dir))
    render_header(data["manifest"])

    tabs = st.tabs(["Synthese", "Zones", "Trajectoires", "Engagement (M3)", "Qualite"])
    with tabs[0]:
        tab_summary(data)
    with tabs[1]:
        tab_zones(data)
    with tabs[2]:
        tab_trajectories(data)
    with tabs[3]:
        tab_engagement(data)
    with tabs[4]:
        tab_quality(data)


if __name__ == "__main__":
    main()
