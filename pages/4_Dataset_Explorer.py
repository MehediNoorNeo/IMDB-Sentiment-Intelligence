"""Page 4: IMDB Dataset Explorer & Exploratory Data Analysis."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.config import PALETTE
from src.data_loader import sanitize_csv_for_export
from src.resources import get_dataset_bundle, get_eda_word_frequencies
from src.ui import render_kpi_card, render_page_header, render_section_heading
from src.visualization import (
    is_wordcloud_available,
    plot_review_length_boxplot,
    plot_review_length_histogram,
    plot_sentiment_bar,
    plot_sentiment_donut,
    plot_top_words_bar,
    plot_wordcloud_figure,
)


def render() -> None:
    render_page_header(
        title="IMDB Dataset Explorer",
        subtitle="Exploratory Data Analysis, Class Balance & Searchable Review Corpus",
        description=(
            "Audit dataset integrity, explore review length distributions and top vocabulary "
            "patterns across sentiment classes, and search or export filtered reviews."
        ),
        kicker="Corpus Analytics",
    )

    try:
        bundle = get_dataset_bundle()
    except Exception as exc:
        st.error(f"Unable to load IMDB dataset: {exc}")
        return

    dedup_df = bundle.dedup_df
    total_missing = sum(bundle.missing_values_by_col.values())
    pos_dedup = int(bundle.dedup_sentiment_counts.get("positive", 0))
    neg_dedup = int(bundle.dedup_sentiment_counts.get("negative", 0))

    # Dataset Statistics
    render_section_heading("Dataset Audit Summary")
    s1, s2, s3, s4, s5, s6 = st.columns(6, gap="small")
    with s1:
        render_kpi_card("Original Records", f"{bundle.original_row_count:,}", note="Raw IMDB CSV")
    with s2:
        render_kpi_card("Deduplicated", f"{bundle.deduplicated_row_count:,}", note="Unique reviews")
    with s3:
        render_kpi_card("Missing Values", f"{total_missing:,}", note="Across all columns")
    with s4:
        render_kpi_card("Duplicate Records", f"{bundle.duplicate_row_count:,}", note="0.84% of raw corpus")
    with s5:
        render_kpi_card(
            "Positive Reviews",
            f"{pos_dedup:,}",
            note="25,000 before dedup",
            value_color=PALETTE["positive"],
        )
    with s6:
        render_kpi_card(
            "Negative Reviews",
            f"{neg_dedup:,}",
            note="25,000 before dedup",
            value_color=PALETTE["negative"],
        )

    st.markdown(
        '<div class="note-banner">'
        f"<strong>Data Integrity & Preprocessing Disclosure:</strong> Loaded in read-only mode "
        f"from <code>{bundle.dataset_location_label}</code> without modifying the source CSV. "
        "Length metrics (<code>word_count</code> and <code>char_length</code>) are computed on "
        "raw deduplicated reviews. Top frequent terms below use a clean, human-readable EDA stage "
        "(lowercasing, HTML tag removal prior to punctuation stripping, URL removal, and "
        "word-boundary English stopword filtering excluding the <code>br</code> markup token) "
        "rather than the model's legacy stemmed pipeline."
        "</div>",
        unsafe_allow_html=True,
    )

    # Interactive Visualizations
    render_section_heading("Class Balance & Review Length Distributions")
    c_donut, c_bar = st.columns(2, gap="medium")
    with c_donut:
        st.plotly_chart(
            plot_sentiment_donut(
                bundle.dedup_sentiment_counts,
                title="Sentiment Share (Deduplicated)",
                height=360,
            ),
            width="stretch",
        )
    with c_bar:
        st.plotly_chart(
            plot_sentiment_bar(
                bundle.dedup_sentiment_counts,
                title="Positive vs. Negative Counts",
                height=360,
            ),
            width="stretch",
        )

    length_metric = st.radio(
        "Length metric for histogram and box plot",
        options=["Word Count", "Character Length"],
        horizontal=True,
        key="eda_length_metric",
    )
    metric_col = "word_count" if length_metric == "Word Count" else "char_length"

    c_hist, c_box = st.columns(2, gap="medium")
    with c_hist:
        st.plotly_chart(
            plot_review_length_histogram(
                dedup_df,
                metric_col=metric_col,
                title=f"Length Distribution ({length_metric})",
                height=380,
            ),
            width="stretch",
        )
    with c_box:
        st.plotly_chart(
            plot_review_length_boxplot(
                dedup_df,
                metric_col=metric_col,
                title=f"Length by Sentiment ({length_metric})",
                height=380,
            ),
            width="stretch",
        )

    # Top Frequent Words
    render_section_heading("Most Frequent Terms by Sentiment Class")
    top_n = st.slider(
        "Number of top words to display",
        min_value=10,
        max_value=30,
        value=20,
        step=5,
        key="eda_top_n",
    )
    try:
        pos_freq_df, neg_freq_df = get_eda_word_frequencies(top_n=top_n)
        w1, w2 = st.columns(2, gap="medium")
        with w1:
            st.plotly_chart(
                plot_top_words_bar(
                    pos_freq_df,
                    sentiment_label="Positive",
                    color=PALETTE["positive"],
                    height=460,
                ),
                width="stretch",
            )
        with w2:
            st.plotly_chart(
                plot_top_words_bar(
                    neg_freq_df,
                    sentiment_label="Negative",
                    color=PALETTE["negative"],
                    height=460,
                ),
                width="stretch",
            )

        # Optional Word Clouds
        render_section_heading("Sentiment Word Clouds (Optional Visualization)")
        if is_wordcloud_available():
            pos_wc_df, neg_wc_df = get_eda_word_frequencies(top_n=100)
            wc1, wc2 = st.columns(2, gap="medium")
            with wc1:
                fig_pos_wc = plot_wordcloud_figure(pos_wc_df, "Positive", colormap="Greens")
                if fig_pos_wc is not None:
                    st.pyplot(fig_pos_wc, width="stretch")
            with wc2:
                fig_neg_wc = plot_wordcloud_figure(neg_wc_df, "Negative", colormap="Reds")
                if fig_neg_wc is not None:
                    st.pyplot(fig_neg_wc, width="stretch")
        else:
            st.info(
                "Optional `wordcloud` package is not installed in this environment, so word cloud "
                "graphics are skipped while interactive frequency bar charts above provide exact term counts."
            )
    except Exception as exc:
        st.warning(f"Unable to compute term frequency statistics: {exc}")

    # Searchable, Paginated Review Explorer & CSV Export
    render_section_heading("Searchable Review Corpus & Export")
    f1, f2, f3 = st.columns([1.0, 1.8, 0.8], gap="small")
    with f1:
        sentiment_filter = st.selectbox(
            "Filter by sentiment",
            options=["All", "Positive", "Negative"],
            index=0,
            key="explorer_sentiment_filter",
        )
    with f2:
        search_query = st.text_input(
            "Search reviews (case-insensitive keyword)",
            value="",
            placeholder="e.g., cinematography, pacing, director...",
            key="explorer_search_query",
        )
    with f3:
        page_size = st.selectbox(
            "Rows per page",
            options=[10, 25, 50, 100],
            index=1,
            key="explorer_page_size",
        )

    filtered_df = dedup_df
    if sentiment_filter != "All":
        filtered_df = filtered_df[filtered_df["sentiment"] == sentiment_filter.lower()]
    if search_query.strip():
        filtered_df = filtered_df[
            filtered_df["review"].astype(str).str.contains(search_query.strip(), case=False, regex=False)
        ]

    total_matches = len(filtered_df)
    total_pages = max(1, math.ceil(total_matches / page_size))

    p_col1, p_col2, p_col3 = st.columns([1.0, 1.5, 1.3], gap="small")
    with p_col1:
        current_page = int(
            st.number_input(
                f"Page (1–{total_pages:,})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="explorer_page_num",
            )
        )
    with p_col2:
        st.write("")
        st.caption(f"Matching reviews: **{total_matches:,}** (from {bundle.deduplicated_row_count:,} deduplicated)")
    with p_col3:
        st.write("")
        max_export_rows = 50_000
        export_slice = filtered_df[["review", "sentiment", "word_count", "char_length"]].head(max_export_rows)
        st.download_button(
            label=f"Export Filtered CSV ({len(export_slice):,} rows)",
            data=sanitize_csv_for_export(export_slice),
            file_name="imdb_filtered_reviews.csv",
            mime="text/csv",
            width="stretch",
            disabled=total_matches == 0,
        )

    if total_matches == 0:
        st.info("No reviews matched the active filter and keyword search.")
    else:
        start_idx = (current_page - 1) * page_size
        end_idx = min(start_idx + page_size, total_matches)
        page_df = filtered_df.iloc[start_idx:end_idx][
            ["review", "sentiment", "word_count", "char_length"]
        ].copy()
        page_df.columns = ["Review Text", "Sentiment", "Word Count", "Character Length"]
        page_df["Sentiment"] = page_df["Sentiment"].str.upper()
        st.dataframe(
            page_df,
            width="stretch",
            height=430,
            hide_index=True,
            column_config={
                "Review Text": st.column_config.TextColumn("Review Text", width="large"),
                "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                "Word Count": st.column_config.NumberColumn("Word Count", width="small"),
                "Character Length": st.column_config.NumberColumn("Character Length", width="small"),
            },
        )
        st.caption(f"Displaying records {start_idx + 1:,}–{end_idx:,} of {total_matches:,}.")


render()
