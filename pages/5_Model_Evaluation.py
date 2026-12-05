"""Page 5: Dynamic Model Evaluation on the Reconstructed Test Set."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PALETTE
from src.resources import get_cached_evaluation
from src.ui import render_kpi_card, render_page_header, render_section_heading
from src.visualization import (
    plot_actual_vs_predicted_bar,
    plot_confusion_matrix_seaborn,
    plot_precision_recall_curve,
    plot_probability_distribution_by_class,
    plot_roc_curve,
)


def render() -> None:
    render_page_header(
        title="Model Evaluation",
        subtitle="Dynamic Verification of the Saved PyTorch RNN on the Reconstructed Test Split",
        description=(
            "Reconstructs the original 9,917-review test split (deduplication, exact preprocessing, "
            "pre-fitted TF-IDF transformation, and train_test_split with test_size=0.2, random_state=42) "
            "to dynamically evaluate the saved checkpoint."
        ),
        kicker="Quantitative Model Audit",
    )

    # Mandatory Methodology & Leakage Disclosure
    st.markdown(
        '<div class="warning-banner">'
        "<strong>Methodology &amp; Vocabulary Leakage Disclosure:</strong> In "
        "<code>RNN_for_sentiment_analysis.ipynb</code>, the 5,000-feature "
        "<code>TfidfVectorizer</code> was fitted across all 49,582 deduplicated reviews "
        "<em>before</em> calling <code>train_test_split</code>. Because IDF weights and the "
        "top-5,000 vocabulary were learned using both training and test documents, this evaluation "
        "contains vocabulary leakage and is <strong>not</strong> an independent, leakage-free "
        "benchmark. These metrics faithfully reproduce and audit the saved notebook model's "
        "original test split."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        eval_res = get_cached_evaluation()
    except Exception as exc:
        st.error(f"Model evaluation could not be completed: {exc}")
        return

    # Accuracy Verification Audit Note
    delta_pct = abs(eval_res.accuracy_delta) * 100.0
    st.markdown(
        '<div class="note-banner">'
        f"<strong>Reproducibility Audit:</strong> Dynamically computed accuracy on "
        f"<code>{eval_res.test_sample_count:,}</code> test reviews is "
        f"<strong>{eval_res.accuracy * 100:.4f}%</strong> (<code>{eval_res.accuracy:.6f}</code>), "
        f"matching the notebook's reported accuracy of "
        f"<strong>{eval_res.notebook_reported_accuracy * 100:.4f}%</strong> "
        f"(<code>{eval_res.notebook_reported_accuracy:.6f}</code>) with a difference of "
        f"<code>{delta_pct:.6f}%</code> (computed in {eval_res.evaluation_time_seconds:.1f}s, "
        f"positive class = <code>1</code>)."
        "</div>",
        unsafe_allow_html=True,
    )

    # Performance Metric Cards
    render_section_heading("Classification Performance Metrics")
    m1, m2, m3, m4, m5, m6 = st.columns(6, gap="small")
    with m1:
        render_kpi_card(
            "Accuracy",
            f"{eval_res.accuracy * 100:.2f}%",
            note=f"{eval_res.tp + eval_res.tn:,} / {eval_res.test_sample_count:,} correct",
            value_color=PALETTE["primary"],
        )
    with m2:
        render_kpi_card(
            "Precision (Pos=1)",
            f"{eval_res.precision * 100:.2f}%",
            note="TP / (TP + FP)",
        )
    with m3:
        render_kpi_card(
            "Recall (Pos=1)",
            f"{eval_res.recall * 100:.2f}%",
            note="TP / (TP + FN)",
        )
    with m4:
        render_kpi_card(
            "F1-Score",
            f"{eval_res.f1_score * 100:.2f}%",
            note="Harmonic mean of P & R",
        )
    with m5:
        render_kpi_card(
            "ROC-AUC",
            f"{eval_res.roc_auc:.4f}",
            note=f"PR AP: {eval_res.average_precision:.4f}",
            value_color=PALETTE["secondary"],
        )
    with m6:
        render_kpi_card(
            "Specificity",
            f"{eval_res.specificity * 100:.2f}%",
            note="TN / (TN + FP)",
        )

    # Confusion Matrix Counts Row
    cm1, cm2, cm3, cm4 = st.columns(4, gap="small")
    with cm1:
        render_kpi_card(
            "True Positives (TP)",
            f"{eval_res.tp:,}",
            note="Positive predicted positive",
            value_color=PALETTE["positive"],
        )
    with cm2:
        render_kpi_card(
            "True Negatives (TN)",
            f"{eval_res.tn:,}",
            note="Negative predicted negative",
            value_color=PALETTE["positive"],
        )
    with cm3:
        render_kpi_card(
            "False Positives (FP)",
            f"{eval_res.fp:,}",
            note="Negative predicted positive",
            value_color=PALETTE["negative"],
        )
    with cm4:
        render_kpi_card(
            "False Negatives (FN)",
            f"{eval_res.fn:,}",
            note="Positive predicted negative",
            value_color=PALETTE["negative"],
        )

    # Visualizations: Confusion Matrix & Classification Report
    render_section_heading("Confusion Matrix & Classification Report")
    col_cm, col_rep = st.columns([1.05, 1.1], gap="medium")

    with col_cm:
        cm_fig = plot_confusion_matrix_seaborn(eval_res.confusion_matrix)
        st.pyplot(cm_fig, width="stretch")

    with col_rep:
        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Per-Class Classification Report</h4>',
            unsafe_allow_html=True,
        )
        rep_df = eval_res.classification_report_df.copy()
        for col_name in ("precision", "recall", "f1-score"):
            rep_df[col_name] = rep_df[col_name].map(lambda v: f"{v:.4f}")
        rep_df["support"] = rep_df["support"].map(lambda v: f"{int(round(v)):,}")
        acc_mask = rep_df["Class / Metric"] == "accuracy"
        if acc_mask.any():
            rep_df.loc[acc_mask, ["precision", "recall"]] = "—"
            rep_df.loc[acc_mask, "support"] = f"{eval_res.test_sample_count:,}"
        rep_df.columns = ["Class / Summary", "Precision", "Recall", "F1-Score", "Support"]
        st.dataframe(rep_df, width="stretch", hide_index=True)
        st.caption(
            f"Evaluated on {eval_res.test_sample_count:,} test samples "
            f"(Negative = {(eval_res.y_true == 0).sum():,}, Positive = {(eval_res.y_true == 1).sum():,})."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ROC & Precision-Recall Curves
    render_section_heading("Discrimination & Threshold Curves")
    col_roc, col_pr = st.columns(2, gap="medium")
    with col_roc:
        st.plotly_chart(
            plot_roc_curve(eval_res.fpr, eval_res.tpr, eval_res.roc_auc, height=380),
            width="stretch",
        )
    with col_pr:
        st.plotly_chart(
            plot_precision_recall_curve(
                eval_res.pr_recall,
                eval_res.pr_precision,
                eval_res.average_precision,
                height=380,
            ),
            width="stretch",
        )

    # Probability Distribution & Actual vs Predicted Comparison
    render_section_heading("Score Calibration & Prediction Distribution")
    col_prob, col_cmp = st.columns(2, gap="medium")
    with col_prob:
        st.plotly_chart(
            plot_probability_distribution_by_class(eval_res.y_true, eval_res.y_prob, height=380),
            width="stretch",
        )
    with col_cmp:
        st.plotly_chart(
            plot_actual_vs_predicted_bar(eval_res.y_true, eval_res.y_pred, height=380),
            width="stretch",
        )

    # Metric Interpretation Guide
    render_section_heading("Metric Interpretation & Error Analysis Guide")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Core Evaluation Metrics</h4>'
            f'<ul style="font-size:0.89rem;line-height:1.65;margin-bottom:0;">'
            f'<li><strong>Accuracy:</strong> Fraction of all test reviews classified correctly '
            f'(<code>(TP + TN) / N</code>). Well-suited here because IMDB classes are nearly 50/50 balanced.</li>'
            f'<li><strong>Precision (Positive = 1):</strong> Share of reviews predicted positive that are '
            f'truly positive (<code>TP / (TP + FP)</code>). Measures resistance to false alarms.</li>'
            f'<li><strong>Recall / Sensitivity (Positive = 1):</strong> Share of truly positive reviews '
            f'successfully identified (<code>TP / (TP + FN)</code>). Measures positive coverage.</li>'
            f'<li><strong>F1-Score:</strong> Harmonic mean of precision and recall, summarizing balanced '
            f'positive-class performance at the 0.50 decision threshold.</li>'
            f'<li><strong>ROC-AUC:</strong> Probability that a randomly chosen positive review receives '
            f'a higher sigmoid score than a randomly chosen negative review across all thresholds.</li>'
            f'<li><strong>Specificity:</strong> True negative rate (<code>TN / (TN + FP)</code>), '
            f'measuring how accurately negative reviews are preserved without positive misclassification.</li>'
            f'</ul>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            f'<div class="surface-card">'
            f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">Interpreting Errors (FP &amp; FN)</h4>'
            f'<p style="font-size:0.89rem;line-height:1.6;">'
            f'<strong>False Positives ({eval_res.fp:,} reviews):</strong> Actually negative reviews '
            f'classified as <code>POSITIVE</code>. In bag-of-words TF-IDF models, this frequently occurs '
            f'when negative reviews use sarcastic praise or negated positive phrases (e.g., <em>"not worth '
            f'watching"</em>, <em>"could have been brilliant"</em>) because unigram TF-IDF ignores word order.'
            f'</p>'
            f'<p style="font-size:0.89rem;line-height:1.6;margin-bottom:0;">'
            f'<strong>False Negatives ({eval_res.fn:,} reviews):</strong> Actually positive reviews '
            f'classified as <code>NEGATIVE</code>. Common in mixed or understated praise where a positive '
            f'review discusses dark themes or flaws early before recommending the film overall.'
            f'</p>'
            f'</div>',
            unsafe_allow_html=True,
        )


render()
