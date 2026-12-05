"""Entry point and multipage navigation router for IMDB Sentiment Intelligence."""

from __future__ import annotations

import streamlit as st

from src.resources import get_model_bundle
from src.ui import inject_research_css, render_sidebar_status


def main() -> None:
    st.set_page_config(
        page_title="IMDB Sentiment Intelligence",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_research_css()

    pages = [
        st.Page(
            "pages/1_Overview.py",
            title="Overview Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page(
            "pages/2_Sentiment_Prediction.py",
            title="Sentiment Prediction",
            icon=":material/psychology:",
        ),
        st.Page(
            "pages/3_Batch_Analysis.py",
            title="Batch Sentiment Analysis",
            icon=":material/table_view:",
        ),
        st.Page(
            "pages/4_Dataset_Explorer.py",
            title="Dataset Explorer",
            icon=":material/analytics:",
        ),
        st.Page(
            "pages/5_Model_Evaluation.py",
            title="Model Evaluation",
            icon=":material/assessment:",
        ),
        st.Page(
            "pages/6_Methodology.py",
            title="Methodology & About",
            icon=":material/architecture:",
        ),
    ]

    with st.sidebar:
        st.markdown(
            '<div style="padding:0.25rem 0 0.6rem 0;">'
            '<div style="font-size:1.1rem;font-weight:700;color:#163A5F;">'
            "IMDB Sentiment Intelligence"
            "</div>"
            '<div style="font-size:0.8rem;color:#64748B;">'
            "PyTorch RNN &bull; TF-IDF Research Platform"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    current_page = st.navigation(pages)

    with st.sidebar:
        st.divider()
        try:
            _, _, meta, _ = get_model_bundle()
            render_sidebar_status(meta)
        except Exception as exc:
            st.error(f"Model initialization issue: {exc}")

    current_page.run()


if __name__ == "__main__":
    main()
