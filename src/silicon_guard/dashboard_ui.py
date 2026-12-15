"""Shared Streamlit helpers and dark navy/cyan theme for the Stage 2B dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

THEME_CSS = """
<style>
.stApp {
    background: radial-gradient(1200px 620px at 12% -10%, #12314f 0%, #071426 48%, #040d18 100%);
    color: #e6f1ff;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081a2e 0%, #061321 100%);
    border-right: 1px solid rgba(34, 211, 238, 0.16);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b9d2e5; }
.sg-header {
    border: 1px solid rgba(34, 211, 238, 0.18);
    background: linear-gradient(135deg, rgba(15, 45, 71, 0.92), rgba(8, 24, 40, 0.92));
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
}
.sg-kicker {
    color: #67e8f9;
    font-size: 0.74rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 600;
}
.sg-title {
    color: #f2f9ff;
    font-size: 2rem;
    line-height: 1.15;
    margin: 0.25rem 0 0.35rem 0;
    font-weight: 700;
}
.sg-subtitle { color: #a7c4da; margin: 0; max-width: 76rem; }
.sg-callout {
    background: rgba(15, 36, 56, 0.78);
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-left: 4px solid #22d3ee;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0 0.9rem 0;
    color: #d9ecfa;
}
.sg-callout.sg-warn { border-left-color: #fbbf24; }
.sg-callout.sg-danger { border-left-color: #fb7185; }
.sg-brand {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f2f9ff;
    letter-spacing: 0.01em;
}
.sg-brand span { color: #22d3ee; }
.sg-brand-sub { color: #7fa3be; font-size: 0.78rem; margin-top: 0.15rem; }
[data-testid="stMetric"] {
    background: rgba(15, 36, 56, 0.82);
    border: 1px solid rgba(34, 211, 238, 0.16);
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
}
[data-testid="stMetricValue"] { color: #22d3ee; }
[data-testid="stMetricLabel"] { color: #9cbcd3; }
h2, h3 { color: #e8f4ff !important; }
a { color: #67e8f9 !important; }
.stDownloadButton button, .stButton button {
    border: 1px solid rgba(34, 211, 238, 0.45);
    background: rgba(13, 42, 64, 0.85);
    color: #e6f1ff;
    border-radius: 8px;
}
.stDownloadButton button:hover, .stButton button:hover {
    border-color: #22d3ee;
    color: #a5f3fc;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(34, 211, 238, 0.14);
    border-radius: 10px;
}
[data-testid="stFileUploader"] {
    border: 1px dashed rgba(34, 211, 238, 0.35);
    border-radius: 12px;
    padding: 0.4rem;
}
.sg-footer {
    color: #6f92ad;
    font-size: 0.78rem;
    margin-top: 2rem;
    border-top: 1px solid rgba(34, 211, 238, 0.12);
    padding-top: 0.8rem;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.markdown(
        '<div class="sg-brand">Silicon<span>Guard</span> AI</div>'
        '<div class="sg-brand-sub">SECOM yield-excursion data mining · Stage 2B</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Frozen Stage 1 pipelines, one chronological held-out evaluation, no retraining. "
        "Exploratory research prototype — not a production defect detector."
    )


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sg-header"><div class="sg-kicker">{kicker}</div>'
        f'<h1 class="sg-title">{title}</h1>'
        f'<p class="sg-subtitle">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def callout(title: str, body: str, tone: str = "info") -> None:
    css = "sg-callout" if tone == "info" else f"sg-callout sg-{tone}"
    st.markdown(
        f'<div class="{css}"><strong>{title}</strong><br>{body}</div>',
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="sg-footer">Exploratory manufacturing data mining on UCI SECOM · '
        "frozen Stage 1/2A artifacts · anonymous feature identifiers only · "
        "not a production defect detection system.</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _cached_csv(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    return _cached_csv(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _cached_json(path: str, modified: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_metadata(path: Path) -> dict:
    path = Path(path)
    return _cached_json(str(path), path.stat().st_mtime)


def show_figure(path: Path, caption: str) -> None:
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Figure unavailable: {Path(path).name}")
