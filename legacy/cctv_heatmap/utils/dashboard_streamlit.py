# dashboard_streamlit.py

import streamlit as st
from typing import Dict, List

from core.zone_manager import Zone
from core.metrics_DST import TrackMetrics, EngagementScore


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

def configure_dashboard():
    st.set_page_config(
        page_title="CCTV Analytics Dashboard",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # CSS personnalisé
    st.markdown("""
    <style>

    .main {
        background-color: #0c0c12;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
    }

    .dashboard-title {
        font-size: 30px;
        font-weight: bold;
        color: #00e5ff;
        margin-bottom: 10px;
    }

    .dashboard-subtitle {
        font-size: 14px;
        color: #8888a0;
    }

    .section-title {
        color: #ffe000;
        font-size: 18px;
        font-weight: bold;
        border-bottom: 1px solid #45455f;
        padding-bottom: 5px;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    .metric-card {
        background-color: #161620;
        border: 1px solid #2d2d4b;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }

    .metric-value {
        font-size: 32px;
        font-weight: bold;
    }

    .metric-label {
        font-size: 13px;
        color: #8888a0;
    }

    .zone-card {
        background-color: #161620;
        border: 1px solid #2d2d4b;
        border-radius: 8px;
        padding: 10px;
        margin-bottom: 10px;
    }

    .engagement-card {
        background-color: #12121c;
        border-radius: 8px;
        padding: 8px;
        margin-bottom: 8px;
    }

    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

class StreamlitDashboard:

    def __init__(self, zones: List[Zone]):

        self.zones = zones

        # Conteneurs Streamlit
        self.video_placeholder = None
        self.heatmap_placeholder = None

    # ══════════════════════════════════════════════════════════════════════════
    # HEADER
    # ══════════════════════════════════════════════════════════════════════════

    def header(self, fps: float):

        col1, col2 = st.columns([4, 1])

        with col1:

            st.markdown(
                '<div class="dashboard-title">'
                '🛒 CCTV ANALYTICS'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="dashboard-subtitle">'
                'Customer Behavior Dashboard'
                '</div>',
                unsafe_allow_html=True
            )

        with col2:

            st.metric(
                "FPS",
                f"{fps:.1f}"
            )

    # ══════════════════════════════════════════════════════════════════════════
    # COMPTEURS GLOBAUX
    # ══════════════════════════════════════════════════════════════════════════

    def global_metrics(
        self,
        total_customers: int,
        unique_customers: int,
        lost_tracks: int
    ):

        st.markdown(
            '<div class="section-title">📊 COMPTEURS GLOBAUX</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "👥 Dans le magasin",
                total_customers
            )

        with col2:

            st.metric(
                "🧑 Clients uniques",
                unique_customers
            )

        with col3:

            st.metric(
                "⚠️ Pistes perdues",
                lost_tracks
            )

    # ══════════════════════════════════════════════════════════════════════════
    # ZONES
    # ══════════════════════════════════════════════════════════════════════════

    def zones_section(
        self,
        zone_counts: Dict[int, int],
        zone_dwell_avgs: Dict[int, float]
    ):

        st.markdown(
            '<div class="section-title">📍 ZONES DU MAGASIN</div>',
            unsafe_allow_html=True
        )

        if not self.zones:

            st.info("Aucune zone définie.")

            return

        max_count = max(
            (
                zone_counts.get(
                    zone.zone_id,
                    0
                )
                for zone in self.zones
            ),
            default=1
        )

        max_count = max(max_count, 1)

        for zone in self.zones:

            zid = zone.zone_id

            count = zone_counts.get(
                zid,
                0
            )

            dwell = zone_dwell_avgs.get(
                zid,
                0.0
            )

            # Nom de la zone
            st.markdown(
                f"**📌 {zone.name}**"
            )

            col1, col2 = st.columns([1, 3])

            with col1:

                st.metric(
                    "Clients",
                    count
                )

            with col2:

                ratio = count / max_count

                st.progress(
                    ratio,
                    text=f"{count} personne(s)"
                )

                st.caption(
                    f"⏱ Dwell moyen : {dwell:.0f} secondes"
                )

            st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════
    # ENGAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    def engagement_section(
        self,
        engagement_scores: Dict[int, EngagementScore]
    ):

        st.markdown(
            '<div class="section-title">'
            '🎯 ENGAGEMENT CLIENTS — TOP 6'
            '</div>',
            unsafe_allow_html=True
        )

        if not engagement_scores:

            st.info(
                "En attente de détections..."
            )

            return

        # Tri décroissant
        sorted_scores = sorted(
            engagement_scores.values(),
            key=lambda s: s.final_score,
            reverse=True
        )

        for score in sorted_scores[:6]:

            # Niveau
            if score.level == "high":

                emoji = "🟢"

            elif score.level == "medium":

                emoji = "🟠"

            else:

                emoji = "⚪"

            col1, col2, col3, col4 = st.columns(
                [1, 1, 1, 3]
            )

            with col1:

                st.write(
                    f"**ID {score.track_id}**"
                )

            with col2:

                st.write(
                    f"**{score.final_score:.2f}**"
                )

            with col3:

                st.write(
                    f"{emoji} {score.level}"
                )

            with col4:

                st.progress(
                    min(
                        max(
                            score.final_score,
                            0.0
                        ),
                        1.0
                    ),
                    text="Engagement"
                )

            # Composantes Dempster-Shafer
            st.caption(
                f"m(E) = {score.m_E:.3f}   |   "
                f"m(¬E) = {score.m_nE:.3f}   |   "
                f"m(Θ) = {score.m_Th:.3f}   |   "
                f"Confiance = {score.confidence:.2f}"
            )

    # ══════════════════════════════════════════════════════════════════════════
    # HEATMAP
    # ══════════════════════════════════════════════════════════════════════════

    def heatmap_section(self, heatmap_image=None):

        st.markdown(
            '<div class="section-title">🔥 HEATMAP</div>',
            unsafe_allow_html=True
        )

        if heatmap_image is not None:

            st.image(
                heatmap_image,
                caption="Customer Density Heatmap",
                use_container_width=True
            )

        else:

            st.info(
                "La heatmap sera affichée ici."
            )

    # ══════════════════════════════════════════════════════════════════════════
    # VIDEO
    # ══════════════════════════════════════════════════════════════════════════

    def video_section(self, frame=None):

        st.markdown(
            '<div class="section-title">🎥 VIDÉO — ANALYSE EN TEMPS RÉEL</div>',
            unsafe_allow_html=True
        )

        if frame is not None:

            st.image(
                frame,
                channels="BGR",
                use_container_width=True
            )

        else:

            st.info(
                "Aucune vidéo en cours."
            )

    # ══════════════════════════════════════════════════════════════════════════
    # LAYOUT PRINCIPAL
    # ══════════════════════════════════════════════════════════════════════════

    def update(
        self,
        total_customers: int,
        unique_customers: int,
        zone_counts: Dict[int, int],
        zone_dwell_avgs: Dict[int, float],
        engagement_scores: Dict[int, EngagementScore],
        fps: float = 0.0,
        lost_tracks: int = 0,
        frame=None,
        heatmap_image=None
    ):

        # Header
        self.header(fps)

        st.divider()

        # KPI
        self.global_metrics(
            total_customers,
            unique_customers,
            lost_tracks
        )

        st.divider()

        # Vidéo + Heatmap
        col1, col2 = st.columns([2, 1])

        with col1:

            self.video_section(
                frame
            )

        with col2:

            self.heatmap_section(
                heatmap_image
            )

        st.divider()

        # Zones
        self.zones_section(
            zone_counts,
            zone_dwell_avgs
        )

        st.divider()

        # Engagement
        self.engagement_section(
            engagement_scores
        )