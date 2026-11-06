import streamlit as st
## from utils.dashboard_streamlit import StreamlitDashboard
from utils.dashboard_streamlit import (
    configure_dashboard,
    StreamlitDashboard
)

from core.zone_manager import Zone


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

configure_dashboard()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

st.sidebar.title("⚙️ PARAMÈTRES")

confidence = st.sidebar.slider(
    "Seuil de confiance",
    0.1,
    1.0,
    0.5,
    0.05
)

show_tracking = st.sidebar.checkbox(
    "Tracking DeepSORT",
    value=True
)

show_heatmap = st.sidebar.checkbox(
    "Heatmap",
    value=True
)

show_engagement = st.sidebar.checkbox(
    "Engagement Score",
    value=True
)


# ══════════════════════════════════════════════════════════════════════════════
# ZONES
# ══════════════════════════════════════════════════════════════════════════════

# Exemple :
# zones = [
#     Zone(1, "Electronics", ...),
#     Zone(2, "Food", ...),
#     Zone(3, "Clothes", ...)
# ]

zones = []


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

dashboard = StreamlitDashboard(
    zones
)


# ══════════════════════════════════════════════════════════════════════════════
# DONNÉES TEMPORAIRES POUR TEST
# ══════════════════════════════════════════════════════════════════════════════

total_customers = 12

unique_customers = 27

zone_counts = {
    1: 5,
    2: 4,
    3: 2,
    4: 1
}

zone_dwell_avgs = {
    1: 65.0,
    2: 42.0,
    3: 31.0,
    4: 18.0
}

engagement_scores = {}

fps = 30.5

lost_tracks = 1


# ══════════════════════════════════════════════════════════════════════════════
# AFFICHAGE
# ══════════════════════════════════════════════════════════════════════════════

dashboard.update(
    total_customers=total_customers,
    unique_customers=unique_customers,
    zone_counts=zone_counts,
    zone_dwell_avgs=zone_dwell_avgs,
    engagement_scores=engagement_scores,
    fps=fps,
    lost_tracks=lost_tracks
)