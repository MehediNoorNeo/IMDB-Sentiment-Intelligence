"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    NOTEBOOK_EPOCH_LAST_BATCH_LOSSES,
    NOTEBOOK_STATS,
    PALETTE,
    TRAINING_LOSS_IMAGE_PATH,
)
from src.resources import get_dataset_bundle, get_model_bundle
from src.ui import (
    render_flow_diagram,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from src.visualization import (
    plot_review_length_histogram,
    plot_sentiment_donut,
    plot_split_composition,
)


def render() -> None:
    render_page_header(
        title="IMDB Sentiment Intelligence",
        subtitle="NLP-Based Movie Review Sentiment Classification",
        description=(
            "Production analytics and inference platform built around a trained PyTorch Recurrent "
            "Neural Network (RNN) and 5,000-feature TF-IDF representation for binary sentiment "
            "classification of IMDB movie reviews."
        ),
        kicker="Executive Research Overview",
    )

    # KPI Cards
    kpi_cols = st.columns(5, gap="medium")
    with kpi_cols[0]:
        render_kpi_card(
            label="Total Dataset Reviews",
            value=f"{NOTEBOOK_STATS['total_reviews']:,}",
            note="Original IMDB CSV records (25k pos / 25k neg)",
        )
    with kpi_cols[1]:
        render_kpi_card(
            label="After Duplicate Removal",
            value=f"{NOTEBOOK_STATS['deduplicated_reviews']:,}",
            note=f"{NOTEBOOK_STATS['duplicate_reviews']:,} exact duplicates dropped",
        )
    with kpi_cols[2]:
        render_kpi_card(
            label="Training Samples",
            value=f"{NOTEBOOK_STATS['train_samples']:,}",
            note="80% notebook split (random_state=42)",
        )
    with kpi_cols[3]:
        render_kpi_card(
            label="Testing Samples",
            value=f"{NOTEBOOK_STATS['test_samples']:,}",
            note="20% notebook evaluation split",
        )
    with kpi_cols[4]:
        render_kpi_card(
            label="Model Test Accuracy",
            value=f"{float(NOTEBOOK_STATS['test_accuracy']) * 100:.2f}%",
            note="Notebook evaluation (reproduced on Page 5)",
            value_color=PALETTE["positive"],
        )

    st.markdown(
        '<div class="note-banner">'
        "<strong>Reference Scope Note:</strong> The first four KPI counts "
        "(<code>50,000</code> total reviews, <code>49,582</code> deduplicated reviews, "
        "<code>39,665</code> training samples, and <code>9,917</code> testing samples) "
        "describe the original training notebook's dataset audit and 80/20 split. "
        "Live interactive metrics and full ROC/PR evaluation can be audited directly on the "
        "<strong>Model Evaluation</strong> page."
        "</div>",
        unsafe_allow_html=True,
    )

    # Project Architecture Flow Diagram
    render_section_heading("System & Inference Architecture")
    render_flow_diagram(
        [
            ("Raw Review", "Unstructured text input", False),
            ("NLP Preprocessing", "Lowercase, regex, stopwords, stem", False),
            ("TF-IDF Vectorizer", "5,000 pre-fitted features", True),
            ("Sequence Expansion", "unsqueeze(1) -> (B, 1, 5000)", False),
            ("PyTorch RNN", "1 layer, 128 hidden units", True),
            ("FC + Sigmoid", "Linear(128, 1) -> probability", False),
            ("Sentiment Output", "POSITIVE (>0.5) / NEGATIVE", True),
        ]
    )

    # Dataset Overview Charts
    render_section_heading("Dataset Overview")
    try:
        dataset_bundle = get_dataset_bundle()
        dedup_df = dataset_bundle.dedup_df

        col_donut, col_split = st.columns(2, gap="medium")
        with col_donut:
            st.plotly_chart(
                plot_sentiment_donut(
                    dataset_bundle.dedup_sentiment_counts,
                    title="Deduplicated Sentiment Distribution (n = 49,582)",
                    height=360,
                ),
                width="stretch",
            )
        with col_split:
            st.plotly_chart(
                plot_split_composition(
                    train_count=int(NOTEBOOK_STATS["train_samples"]),
                    test_count=int(NOTEBOOK_STATS["test_samples"]),
                    duplicate_count=dataset_bundle.duplicate_row_count,
                    height=360,
                ),
                width="stretch",
            )

        length_unit = st.radio(
            "Review length metric",
            options=["Word Count", "Character Length"],
            horizontal=True,
            key="overview_length_metric",
        )
        metric_col = "word_count" if length_unit == "Word Count" else "char_length"
        st.plotly_chart(
            plot_review_length_histogram(
                dedup_df,
                metric_col=metric_col,
                title=f"IMDB Review Length Distribution ({length_unit})",
                height=360,
            ),
            width="stretch",
        )
    except Exception as exc:
        st.warning(f"Dataset visualizations could not be loaded: {exc}")

    # Model & Training Overview
    render_section_heading("Model & Training Overview")
    col_model, col_train = st.columns([1.0, 1.35], gap="medium")

    with col_model:
        try:
            _, vectorizer, meta, _ = get_model_bundle()
            vocab_len = len(vectorizer.vocabulary_)
            params = f"{meta['parameter_count']:,}"
            device_str = str(meta["device"]).upper()
        except Exception:
            vocab_len = int(NOTEBOOK_STATS["input_features"])
            params = "656,769"
            device_str = "CPU"

        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Saved Model Specifications</h4>'
            f'<p style="color:{PALETTE["text_secondary"]};font-size:0.88rem;">'
            f'Loaded directly from <code>models/rnn_model.pth</code> and '
            f'<code>models/tfidf_vectorizer.pkl</code> in evaluation mode.'
            f'</p>'
            f'<ul style="font-size:0.9rem;line-height:1.7;margin-bottom:0;">'
            f'<li><strong>Architecture:</strong> PyTorch <code>nn.RNN</code> + <code>nn.Linear</code></li>'
            f'<li><strong>Feature Representation:</strong> TF-IDF ({vocab_len:,} features)</li>'
            f'<li><strong>Input Dimension:</strong> {NOTEBOOK_STATS["input_features"]:,}</li>'
            f'<li><strong>Hidden Size:</strong> {NOTEBOOK_STATS["hidden_size"]} units</li>'
            f'<li><strong>Recurrent Layers:</strong> {NOTEBOOK_STATS["num_layers"]} (<code>batch_first=True</code>)</li>'
            f'<li><strong>Trainable Parameters:</strong> {params}</li>'
            f'<li><strong>Active Inference Device:</strong> {device_str}</li>'
            f'</ul>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Training Hyperparameters</h4>'
            f'<ul style="font-size:0.9rem;line-height:1.7;margin-bottom:0;">'
            f'<li><strong>Epochs:</strong> {NOTEBOOK_STATS["epochs"]}</li>'
            f'<li><strong>Mini-Batch Size:</strong> {NOTEBOOK_STATS["batch_size"]}</li>'
            f'<li><strong>Optimizer:</strong> {NOTEBOOK_STATS["optimizer"]}</li>'
            f'<li><strong>Loss Function:</strong> {NOTEBOOK_STATS["loss_function"]} (after Sigmoid)</li>'
            f'</ul>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_train:
        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Recorded Training Loss Curve</h4>',
            unsafe_allow_html=True,
        )
        if TRAINING_LOSS_IMAGE_PATH.is_file():
            st.image(
                str(TRAINING_LOSS_IMAGE_PATH),
                caption=(
                    "Recorded last-batch BCELoss printed at the end of each epoch "
                    "(Epochs 1–10) in RNN_for_sentiment_analysis.ipynb."
                ),
                width="stretch",
            )
        else:
            st.warning("Training loss plot image (assets/training_loss.png) was not found.")

        st.markdown(
            '<div class="warning-banner" style="margin-bottom:0.6rem;">'
            "<strong>Important Loss Clarification:</strong> The chart above plots the "
            "<strong>recorded last-batch loss at the end of each epoch</strong>—not the "
            "epoch-average loss across all mini-batches. Because mini-batch shuffling creates "
            "batch-to-batch variance, the single final batch fluctuates (e.g., 0.6393 at Epoch 2 "
            "before reaching 0.0446 at Epoch 10)."
            "</div>",
            unsafe_allow_html=True,
        )

        with st.expander("View exact recorded last-batch loss values (Epochs 1–10)"):
            loss_df = pd.DataFrame(NOTEBOOK_EPOCH_LAST_BATCH_LOSSES)
            loss_df.columns = ["Epoch", "Recorded Last-Batch Loss (BCELoss)"]
            st.dataframe(loss_df, width="stretch", hide_index=True)

        st.markdown("</div>", unsafe_allow_html=True)


render()
