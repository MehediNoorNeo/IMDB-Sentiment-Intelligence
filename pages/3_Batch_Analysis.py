"""Page 3: Batch CSV Sentiment Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score

from src.config import MAX_UPLOAD_SIZE_MB, PALETTE
from src.data_loader import (
    CSVUploadError,
    build_sample_batch_csv,
    sanitize_csv_for_export,
    validate_uploaded_csv,
)
from src.prediction import BatchPredictionOutput, predict_batch
from src.resources import get_model_bundle
from src.ui import render_kpi_card, render_page_header, render_section_heading
from src.visualization import plot_confidence_distribution, plot_sentiment_donut


def _normalize_ground_truth_label(value: object) -> int | None:
    """Map common binary sentiment labels to 1 (positive) or 0 (negative)."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"positive", "pos", "1", "true", "yes"}:
        return 1
    if text in {"negative", "neg", "0", "false", "no"}:
        return 0
    return None


def render() -> None:
    render_page_header(
        title="Batch Sentiment Analysis",
        subtitle="Scalable CSV Upload, Memory-Safe Batched Inference & Export",
        description=(
            "Upload CSV files containing multiple movie reviews, select the review text column, "
            "run batched PyTorch RNN scoring, inspect aggregate sentiment analytics, and export results."
        ),
        kicker="Batch Inference Pipeline",
    )

    # Upload Interface
    render_section_heading("1. CSV Upload & Configuration")
    up_col, sample_col = st.columns([2.2, 1.0], gap="medium")

    with up_col:
        uploaded_file = st.file_uploader(
            f"Upload CSV file (max {MAX_UPLOAD_SIZE_MB} MB)",
            type=["csv"],
            help="Upload a UTF-8 or Latin-1 CSV file with at least one text column.",
        )

    with sample_col:
        st.markdown(
            f'<div class="surface-card" style="padding:0.9rem 1rem;">'
            f'<div style="font-size:0.86rem;font-weight:600;color:{PALETTE["primary"]};">'
            f'Need a test file?</div>'
            f'<div style="font-size:0.8rem;color:{PALETTE["text_secondary"]};margin:0.25rem 0 0.65rem 0;">'
            f'Download a 6-review sample CSV containing <code>review</code> and optional '
            f'<code>actual_sentiment</code> columns.</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Download Sample CSV",
            data=build_sample_batch_csv(),
            file_name="sample_imdb_reviews.csv",
            mime="text/csv",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("Upload a CSV file above (or download the sample CSV and upload it) to begin batch analysis.")
        return

    try:
        df_uploaded, file_meta = validate_uploaded_csv(uploaded_file)
    except CSVUploadError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to validate the uploaded CSV file.")
        return

    # Show file summary
    m1, m2, m3, m4 = st.columns([1.4, 0.9, 0.9, 0.9], gap="small")
    with m1:
        render_kpi_card("Uploaded File", str(file_meta["filename"]))
    with m2:
        render_kpi_card("File Size", f"{file_meta['size_kb']:.1f} KB")
    with m3:
        render_kpi_card("Total Rows", f"{file_meta['row_count']:,}")
    with m4:
        render_kpi_card("Columns Detected", f"{file_meta['column_count']}")

    st.caption(f"Detected columns: {', '.join(f'`{c}`' for c in file_meta['columns'])}")

    # Column selection & batch configuration
    columns: list[str] = file_meta["columns"]
    default_review_idx = 0
    for idx, col_name in enumerate(columns):
        if col_name.strip().lower() == "review":
            default_review_idx = idx
            break

    cfg1, cfg2, cfg3 = st.columns([1.2, 1.2, 0.9], gap="medium")
    with cfg1:
        review_col = st.selectbox(
            "Review Text Column",
            options=columns,
            index=default_review_idx,
            help="Select the column containing movie review text.",
        )
    with cfg2:
        gt_options = ["None (No ground-truth labels)"] + [c for c in columns if c != review_col]
        gt_col = st.selectbox(
            "Optional Ground-Truth Sentiment Column",
            options=gt_options,
            index=0,
            help=(
                "Uploaded CSVs are not assumed to contain labels. Optionally select a label column "
                "(e.g., positive/negative or 1/0) to compute comparison metrics."
            ),
        )
    with cfg3:
        batch_size = st.selectbox(
            "Inference Batch Size",
            options=[64, 128, 256, 512],
            index=2,
            help="Controls sparse-to-dense conversion chunk size to bound memory usage.",
        )

    run_clicked = st.button("Run Batch Sentiment Analysis", type="primary")
    run_signature = (
        file_meta["filename"],
        file_meta["row_count"],
        round(file_meta["size_kb"], 2),
        review_col,
        gt_col,
        batch_size,
    )

    if run_clicked:
        progress_bar = st.progress(0.0, text="Initializing batch sentiment pipeline...")

        def _update_progress(frac: float, message: str) -> None:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=message)

        try:
            model, vectorizer, _, device = get_model_bundle()
            batch_output = predict_batch(
                texts=df_uploaded[review_col].tolist(),
                model=model,
                vectorizer=vectorizer,
                device=device,
                batch_size=int(batch_size),
                progress_callback=_update_progress,
            )
            progress_bar.empty()
            st.session_state["batch_prediction_output"] = batch_output
            st.session_state["batch_prediction_signature"] = run_signature
            st.session_state["batch_source_df"] = df_uploaded
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Batch analysis failed: {exc}")
            return

    stored_output: BatchPredictionOutput | None = st.session_state.get("batch_prediction_output")
    stored_sig = st.session_state.get("batch_prediction_signature")
    if stored_output is None or stored_sig != run_signature:
        st.info("Click **Run Batch Sentiment Analysis** to score the selected review column.")
        return

    results_df = stored_output.results_df.copy()

    # Optional Ground-Truth Comparison
    gt_selected = gt_col != "None (No ground-truth labels)"
    if gt_selected and gt_col in df_uploaded.columns:
        results_df["actual_sentiment_raw"] = df_uploaded[gt_col].values

    # Batch Analytics
    render_section_heading("2. Batch Analytics Summary")
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        render_kpi_card(
            "Processed Reviews",
            f"{stored_output.processed_rows:,}",
            note=f"Out of {stored_output.total_rows:,} uploaded rows",
        )
    with k2:
        render_kpi_card(
            "Positive Reviews",
            f"{stored_output.positive_count:,}",
            value_color=PALETTE["positive"],
        )
    with k3:
        render_kpi_card(
            "Negative Reviews",
            f"{stored_output.negative_count:,}",
            value_color=PALETTE["negative"],
        )
    with k4:
        render_kpi_card(
            "Positive Share",
            f"{stored_output.positive_rate * 100:.1f}%",
            value_color=PALETTE["positive"],
        )
    with k5:
        render_kpi_card(
            "Negative Share",
            f"{stored_output.negative_rate * 100:.1f}%",
            value_color=PALETTE["negative"],
        )

    if stored_output.skipped_rows > 0:
        st.warning(
            f"{stored_output.skipped_rows:,} row(s) had missing or empty review text and were "
            f"flagged as `INVALID (EMPTY)` rather than scored."
        )

    if stored_output.processed_rows > 0:
        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            st.plotly_chart(
                plot_sentiment_donut(
                    {
                        "POSITIVE": stored_output.positive_count,
                        "NEGATIVE": stored_output.negative_count,
                    },
                    title="Batch Predicted Sentiment Distribution",
                    height=350,
                ),
                width="stretch",
            )
        with ch2:
            valid_mask = results_df["predicted_sentiment"].isin(["POSITIVE", "NEGATIVE"])
            st.plotly_chart(
                plot_confidence_distribution(
                    confidences=results_df.loc[valid_mask, "prediction_confidence"].to_numpy(),
                    sentiments=results_df.loc[valid_mask, "predicted_sentiment"],
                    title="Batch Prediction Confidence Distribution",
                    height=350,
                ),
                width="stretch",
            )

    # Optional Ground Truth Comparison Block
    if gt_selected and gt_col in df_uploaded.columns:
        render_section_heading("Optional Ground-Truth Comparison")
        mapped_gt = df_uploaded[gt_col].map(_normalize_ground_truth_label)
        comparable_mask = mapped_gt.notna() & results_df["predicted_label"].notna()
        comparable_count = int(comparable_mask.sum())

        if comparable_count == 0:
            st.warning(
                f"Column `{gt_col}` did not contain recognizable binary sentiment labels "
                "(expected positive/negative, pos/neg, or 1/0)."
            )
        else:
            y_true_batch = mapped_gt[comparable_mask].astype(int).to_numpy()
            y_pred_batch = results_df.loc[comparable_mask, "predicted_label"].astype(int).to_numpy()
            batch_acc = accuracy_score(y_true_batch, y_pred_batch)
            matches = int((y_true_batch == y_pred_batch).sum())
            results_df["matches_actual"] = [
                ("Match" if (pd.notna(gt_v) and pd.notna(pr_v) and int(gt_v) == int(pr_v)) else ("Mismatch" if pd.notna(gt_v) and pd.notna(pr_v) else "N/A"))
                for gt_v, pr_v in zip(mapped_gt, results_df["predicted_label"])
            ]

            g1, g2, g3 = st.columns(3, gap="small")
            with g1:
                render_kpi_card("Comparable Labeled Rows", f"{comparable_count:,}")
            with g2:
                render_kpi_card("Exact Label Matches", f"{matches:,} / {comparable_count:,}")
            with g3:
                render_kpi_card(
                    "Observed Batch Accuracy",
                    f"{batch_acc * 100:.2f}%",
                    value_color=PALETTE["primary"],
                )

    # Results Table, Filtering & Export
    render_section_heading("3. Prediction Results Table & Export")
    filter_options = ["All", "POSITIVE", "NEGATIVE"]
    if stored_output.skipped_rows > 0:
        filter_options.append("INVALID (EMPTY)")

    f_col, exp_col = st.columns([1.4, 1.0], gap="medium")
    with f_col:
        sentiment_filter = st.selectbox(
            "Filter predictions by sentiment",
            options=filter_options,
            index=0,
        )

    if sentiment_filter == "All":
        filtered_df = results_df
    else:
        filtered_df = results_df[results_df["predicted_sentiment"] == sentiment_filter]

    display_cols = [
        "review",
        "predicted_sentiment",
        "positive_probability",
        "negative_probability",
        "prediction_confidence",
        "processing_status",
    ]
    if "actual_sentiment_raw" in filtered_df.columns:
        display_cols.insert(1, "actual_sentiment_raw")
    if "matches_actual" in filtered_df.columns:
        display_cols.append("matches_actual")

    formatted_df = filtered_df[display_cols].copy()
    rename_map = {
        "review": "Original Review",
        "actual_sentiment_raw": "Actual Sentiment",
        "predicted_sentiment": "Predicted Sentiment",
        "positive_probability": "Positive Probability",
        "negative_probability": "Negative Probability",
        "prediction_confidence": "Prediction Confidence",
        "processing_status": "Status",
        "matches_actual": "Ground-Truth Match",
    }
    formatted_df = formatted_df.rename(columns=rename_map)

    for pct_col in ("Positive Probability", "Negative Probability", "Prediction Confidence"):
        formatted_df[pct_col] = formatted_df[pct_col].map(
            lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "N/A"
        )

    with exp_col:
        st.write("")
        st.download_button(
            label=f"Export Filtered CSV ({len(filtered_df):,} rows)",
            data=sanitize_csv_for_export(filtered_df[display_cols]),
            file_name="imdb_batch_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(
        formatted_df,
        width="stretch",
        height=420,
        hide_index=True,
        column_config={
            "Original Review": st.column_config.TextColumn("Original Review", width="large"),
            "Predicted Sentiment": st.column_config.TextColumn("Predicted Sentiment", width="small"),
        },
    )
    st.caption(
        f"Showing {len(filtered_df):,} of {len(results_df):,} rows "
        f"(scored in {stored_output.elapsed_seconds:.2f}s)."
    )


render()
