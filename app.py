"""SiliconGuard AI - Streamlit dashboard entry point (Stage 2B)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from silicon_guard import dashboard_ui as ui

st.set_page_config(
    page_title="SiliconGuard AI · SECOM data mining",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_theme()

pages = [
    st.Page(
        "src/silicon_guard/views/overview.py",
        title="Overview",
        url_path="overview",
        default=True,
    ),
    st.Page(
        "src/silicon_guard/views/scanner.py",
        title="Defect Scanner",
        url_path="defect-scanner",
    ),
    st.Page(
        "src/silicon_guard/views/features.py",
        title="Feature Intelligence",
        url_path="feature-intelligence",
    ),
    st.Page(
        "src/silicon_guard/views/analysis.py",
        title="Model Analysis",
        url_path="model-analysis",
    ),
]
navigation = st.navigation(pages)
with st.sidebar:
    ui.sidebar_brand()
navigation.run()
