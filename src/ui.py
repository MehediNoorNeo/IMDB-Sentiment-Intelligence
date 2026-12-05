"""Professional research-dashboard CSS and reusable UI components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.config import PALETTE


def inject_research_css() -> None:
    """Inject consistent research-dashboard styling across all Streamlit pages."""
    st.markdown(
        f"""<style>
:root {{
    --primary: {PALETTE['primary']};
    --secondary: {PALETTE['secondary']};
    --bg: {PALETTE['background']};
    --surface: {PALETTE['surface']};
    --border: {PALETTE['border']};
    --text-primary: {PALETTE['text_primary']};
    --text-secondary: {PALETTE['text_secondary']};
    --positive: {PALETTE['positive']};
    --negative: {PALETTE['negative']};
}}

.stApp {{
    background-color: {PALETTE['background']};
    color: {PALETTE['text_primary']};
}}

[data-testid="stSidebar"] {{
    background-color: {PALETTE['surface']};
    border-right: 1px solid {PALETTE['border']};
}}

.block-container {{
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}}

.research-header {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-left: 5px solid {PALETTE['primary']};
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}}

.research-header-kicker {{
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {PALETTE['secondary']};
    margin-bottom: 0.3rem;
}}

.research-header-title {{
    font-size: 1.75rem;
    font-weight: 700;
    color: {PALETTE['primary']};
    line-height: 1.2;
    margin: 0 0 0.25rem 0;
}}

.research-header-subtitle {{
    font-size: 1rem;
    font-weight: 500;
    color: {PALETTE['text_secondary']};
    margin: 0;
}}

.research-header-desc {{
    font-size: 0.92rem;
    color: {PALETTE['text_primary']};
    margin: 0.65rem 0 0 0;
    line-height: 1.5;
}}

.kpi-card {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 1rem 1.1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    min-height: 118px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}

.kpi-label {{
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: {PALETTE['text_secondary']};
    margin-bottom: 0.35rem;
}}

.kpi-value {{
    font-size: clamp(1.08rem, 1.65vw, 1.5rem);
    font-weight: 700;
    color: {PALETTE['primary']};
    line-height: 1.2;
    margin-bottom: 0.3rem;
    overflow-wrap: anywhere;
}}

.kpi-note {{
    font-size: 0.8rem;
    color: {PALETTE['text_secondary']};
    line-height: 1.35;
}}

.surface-card {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}}

.section-heading {{
    font-size: 1.12rem;
    font-weight: 700;
    color: {PALETTE['primary']};
    margin: 0.5rem 0 0.75rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid {PALETTE['border']};
}}

.sentiment-card-pos {{
    background-color: {PALETTE['surface']};
    border: 1px solid #BBF7D0;
    border-left: 6px solid {PALETTE['positive']};
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 3px rgba(22, 163, 74, 0.08);
}}

.sentiment-card-neg {{
    background-color: {PALETTE['surface']};
    border: 1px solid #FECACA;
    border-left: 6px solid {PALETTE['negative']};
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 3px rgba(220, 38, 38, 0.08);
}}

.sentiment-badge-pos {{
    display: inline-block;
    background-color: {PALETTE['positive_soft']};
    color: {PALETTE['positive']};
    font-weight: 700;
    font-size: 0.88rem;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    letter-spacing: 0.04em;
}}

.sentiment-badge-neg {{
    display: inline-block;
    background-color: {PALETTE['negative_soft']};
    color: {PALETTE['negative']};
    font-weight: 700;
    font-size: 0.88rem;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    letter-spacing: 0.04em;
}}

.pipeline-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(126px, 1fr));
    gap: 0.55rem;
    margin: 0.5rem 0 1rem 0;
}}

.pipeline-node {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-top: 3px solid {PALETTE['primary']};
    border-radius: 8px;
    padding: 0.65rem 0.75rem;
    text-align: left;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}}

.pipeline-node-accent {{
    border-top-color: {PALETTE['secondary']};
}}

.pipeline-step-badge {{
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {PALETTE['secondary']};
    margin-bottom: 0.2rem;
}}

.pipeline-node-title {{
    font-size: 0.82rem;
    font-weight: 700;
    color: {PALETTE['primary']};
    margin-bottom: 0.2rem;
    line-height: 1.25;
}}

.pipeline-node-sub {{
    font-size: 0.73rem;
    color: {PALETTE['text_secondary']};
    line-height: 1.35;
}}

.note-banner {{
    background-color: {PALETTE['info_bg']};
    border: 1px solid {PALETTE['info_border']};
    border-radius: 8px;
    padding: 0.85rem 1rem;
    color: {PALETTE['text_primary']};
    font-size: 0.88rem;
    line-height: 1.5;
    margin: 0.5rem 0 1rem 0;
}}

.warning-banner {{
    background-color: {PALETTE['warning_bg']};
    border: 1px solid {PALETTE['warning_border']};
    border-radius: 8px;
    padding: 0.85rem 1rem;
    color: {PALETTE['text_primary']};
    font-size: 0.88rem;
    line-height: 1.5;
    margin: 0.5rem 0 1rem 0;
}}

.sidebar-meta {{
    background-color: {PALETTE['background']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 0.8rem 0.9rem;
    font-size: 0.8rem;
    color: {PALETTE['text_primary']};
    line-height: 1.5;
}}
</style>""",
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    description: str | None = None,
    kicker: str = "IMDB Sentiment Intelligence",
) -> None:
    """Render a standardized research dashboard page header."""
    safe_kicker = html.escape(kicker)
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    desc_html = (
        f'<p class="research-header-desc">{html.escape(description)}</p>'
        if description
        else ""
    )
    st.markdown(
        f'<div class="research-header">'
        f'<div class="research-header-kicker">{safe_kicker}</div>'
        f'<h1 class="research-header-title">{safe_title}</h1>'
        f'<p class="research-header-subtitle">{safe_subtitle}</p>'
        f'{desc_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    note: str = "",
    value_color: str | None = None,
) -> None:
    """Render a styled KPI metric card inside the current Streamlit column."""
    color_style = f' style="color:{value_color};"' if value_color else ""
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value"{color_style}>{html.escape(value)}</div>'
        f'{note_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(text: str) -> None:
    """Render a crisp underlined section header."""
    st.markdown(
        f'<div class="section-heading">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_flow_diagram(steps: list[tuple[str, str, bool]]) -> None:
    """Render a responsive horizontal architecture/pipeline flow diagram.

    Each tuple is ``(title, subtitle, is_accent)``.
    """
    nodes_html: list[str] = []
    total = len(steps)
    for idx, (title, subtitle, is_accent) in enumerate(steps):
        accent_cls = " pipeline-node-accent" if is_accent else ""
        arrow_suffix = " &rarr;" if idx < total - 1 else ""
        nodes_html.append(
            f'<div class="pipeline-node{accent_cls}">'
            f'<div class="pipeline-step-badge">Step {idx + 1:02d}{arrow_suffix}</div>'
            f'<div class="pipeline-node-title">{html.escape(title)}</div>'
            f'<div class="pipeline-node-sub">{html.escape(subtitle)}</div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="pipeline-row">{"".join(nodes_html)}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_status(meta: dict[str, Any] | None = None) -> None:
    """Render concise model and runtime status metadata in the sidebar."""
    if meta is None:
        st.sidebar.markdown(
            '<div class="sidebar-meta">'
            '<strong>Model Stack</strong><br>'
            'PyTorch RNN &bull; TF-IDF (5,000)<br>'
            'Artifact status: Initializing'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    device_label = str(meta.get("device", "cpu")).upper()
    params = int(meta.get("parameter_count", 0))
    st.sidebar.markdown(
        f'<div class="sidebar-meta">'
        f'<strong>Artifact Status</strong>: Loaded<br>'
        f'<strong>Architecture</strong>: PyTorch RNN ({meta["input_size"]:,} &rarr; {meta["hidden_size"]} &rarr; 1)<br>'
        f'<strong>Parameters</strong>: {params:,}<br>'
        f'<strong>Inference Device</strong>: {html.escape(device_label)}'
        f'</div>',
        unsafe_allow_html=True,
    )
