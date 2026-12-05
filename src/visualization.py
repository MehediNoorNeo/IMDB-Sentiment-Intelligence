"""Reusable Plotly, Matplotlib, and Seaborn chart builders with consistent styling."""

from __future__ import annotations

import importlib.util
from typing import Any

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.config import PALETTE


def is_wordcloud_available() -> bool:
    """Return True only when the optional ``wordcloud`` package is installed."""
    return importlib.util.find_spec("wordcloud") is not None


def apply_research_plotly_style(
    fig: go.Figure,
    title: str,
    height: int = 380,
    show_legend: bool = True,
    right_margin: int = 24,
) -> go.Figure:
    """Apply clean research-dashboard styling to a Plotly figure."""
    bottom_margin = 78 if show_legend else 48
    fig.update_layout(
        title={
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
            "font": {"size": 13.5, "color": PALETTE["primary"], "family": "Inter, Segoe UI, sans-serif"},
        },
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font={"color": PALETTE["text_primary"], "family": "Inter, Segoe UI, sans-serif", "size": 12},
        margin={"l": 48, "r": right_margin, "t": 52, "b": bottom_margin},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255,255,255,0.9)",
        },
        hoverlabel={
            "bgcolor": PALETTE["primary"],
            "font_size": 12,
            "font_color": "#FFFFFF",
        },
    )
    fig.update_xaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        linecolor="#CBD5E1",
        title_font={"color": PALETTE["text_secondary"], "size": 12},
        tickfont={"color": PALETTE["text_secondary"], "size": 11},
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        linecolor="#CBD5E1",
        title_font={"color": PALETTE["text_secondary"], "size": 12},
        tickfont={"color": PALETTE["text_secondary"], "size": 11},
    )
    return fig


def plot_sentiment_donut(
    counts: dict[str, int],
    title: str = "Sentiment Class Distribution",
    height: int = 360,
) -> go.Figure:
    """Create a sentiment distribution donut chart using green/red semantics."""
    labels = ["Positive", "Negative"]
    values = [
        int(counts.get("positive", counts.get("POSITIVE", 0))),
        int(counts.get("negative", counts.get("NEGATIVE", 0))),
    ]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker={"colors": [PALETTE["positive"], PALETTE["negative"]], "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="percent",
                textposition="inside",
                insidetextfont={"color": "#FFFFFF", "size": 12},
                hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    total = sum(values)
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#64748B'>Reviews</span>",
        x=0.5,
        y=0.5,
        font={"size": 16, "color": PALETTE["primary"]},
        showarrow=False,
    )
    return apply_research_plotly_style(fig, title=title, height=height, show_legend=True)


def plot_sentiment_bar(
    counts: dict[str, int],
    title: str = "Positive vs. Negative Review Counts",
    height: int = 360,
) -> go.Figure:
    """Create a vertical bar chart comparing positive and negative review counts."""
    pos_val = int(counts.get("positive", counts.get("POSITIVE", 0)))
    neg_val = int(counts.get("negative", counts.get("NEGATIVE", 0)))
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Positive", "Negative"],
                y=[pos_val, neg_val],
                marker_color=[PALETTE["positive"], PALETTE["negative"]],
                text=[f"{pos_val:,}", f"{neg_val:,}"],
                textposition="auto",
                hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
                width=0.48,
            )
        ]
    )
    fig.update_yaxes(title_text="Number of Reviews")
    return apply_research_plotly_style(fig, title=title, height=height, show_legend=False)


def plot_split_composition(
    train_count: int,
    test_count: int,
    duplicate_count: int = 0,
    height: int = 340,
) -> go.Figure:
    """Visualize dataset composition and 80/20 train/test split."""
    categories = ["Training Set (80%)", "Test Set (20%)"]
    values = [train_count, test_count]
    colors = [PALETTE["primary"], PALETTE["secondary"]]

    if duplicate_count > 0:
        categories.append("Removed Duplicates")
        values.append(duplicate_count)
        colors.append("#94A3B8")

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=categories,
                orientation="h",
                marker_color=colors,
                text=[f"{v:,}" for v in values],
                textposition="auto",
                hovertemplate="<b>%{y}</b><br>Reviews: %{x:,}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="Review Count")
    fig.update_yaxes(autorange="reversed")
    return apply_research_plotly_style(
        fig,
        title="Dataset Composition & Train / Test Split",
        height=height,
        show_legend=False,
    )


def plot_review_length_histogram(
    df: pd.DataFrame,
    metric_col: str = "word_count",
    title: str = "Review Length Distribution (Word Count)",
    height: int = 370,
) -> go.Figure:
    """Histogram of review lengths split by sentiment."""
    upper_clip = int(np.percentile(df[metric_col], 99))
    clipped = df[df[metric_col] <= upper_clip].copy()
    clipped["Sentiment"] = clipped["sentiment"].str.capitalize()

    fig = px.histogram(
        clipped,
        x=metric_col,
        color="Sentiment",
        barmode="overlay",
        nbins=50,
        opacity=0.65,
        color_discrete_map={"Positive": PALETTE["positive"], "Negative": PALETTE["negative"]},
        labels={metric_col: "Word Count per Review" if metric_col == "word_count" else "Character Count per Review"},
    )
    fig.update_yaxes(title_text="Frequency")
    return apply_research_plotly_style(fig, title=f"{title} (<=99th pct)", height=height, show_legend=True)


def plot_review_length_boxplot(
    df: pd.DataFrame,
    metric_col: str = "word_count",
    title: str = "Review Length Comparison by Sentiment",
    height: int = 370,
) -> go.Figure:
    """Box plot comparing review lengths across positive and negative classes."""
    plot_df = df[[metric_col, "sentiment"]].copy()
    plot_df["Sentiment"] = plot_df["sentiment"].str.capitalize()
    fig = px.box(
        plot_df,
        x="Sentiment",
        y=metric_col,
        color="Sentiment",
        color_discrete_map={"Positive": PALETTE["positive"], "Negative": PALETTE["negative"]},
        points=False,
        labels={metric_col: "Word Count" if metric_col == "word_count" else "Character Count"},
    )
    return apply_research_plotly_style(fig, title=title, height=height, show_legend=False)


def plot_top_words_bar(
    freq_df: pd.DataFrame,
    sentiment_label: str,
    color: str,
    height: int = 440,
) -> go.Figure:
    """Horizontal bar chart of most frequent words for a sentiment class."""
    ordered = freq_df.sort_values("frequency", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["frequency"],
                y=ordered["term"],
                orientation="h",
                marker_color=color,
                text=ordered["frequency"].map(lambda v: f"{v:,}"),
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Occurrences: %{x:,}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="Term Frequency")
    fig.update_yaxes(title_text="")
    return apply_research_plotly_style(
        fig,
        title=f"Most Frequent Terms — {sentiment_label} Reviews",
        height=height,
        show_legend=False,
        right_margin=64,
    )


def plot_confidence_distribution(
    confidences: np.ndarray,
    sentiments: pd.Series | None = None,
    title: str = "Prediction Confidence Distribution",
    height: int = 360,
) -> go.Figure:
    """Histogram of model prediction confidence scores (50% to 100%)."""
    valid_mask = ~np.isnan(confidences)
    valid_conf = confidences[valid_mask] * 100.0

    if sentiments is not None:
        valid_sent = sentiments.iloc[valid_mask].astype(str)
        plot_df = pd.DataFrame({"Confidence (%)": valid_conf, "Predicted Sentiment": valid_sent})
        fig = px.histogram(
            plot_df,
            x="Confidence (%)",
            color="Predicted Sentiment",
            nbins=25,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"POSITIVE": PALETTE["positive"], "NEGATIVE": PALETTE["negative"]},
        )
    else:
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=valid_conf,
                    nbinsx=25,
                    marker_color=PALETTE["secondary"],
                    hovertemplate="Confidence: %{x:.1f}%<br>Count: %{y}<extra></extra>",
                )
            ]
        )
        fig.update_xaxes(title_text="Prediction Confidence (%)")

    fig.update_xaxes(range=[48, 102])
    fig.update_yaxes(title_text="Review Count")
    return apply_research_plotly_style(fig, title=title, height=height, show_legend=sentiments is not None)


def plot_probability_distribution_by_class(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    height: int = 380,
) -> go.Figure:
    """Histogram of predicted positive probabilities segmented by actual class."""
    plot_df = pd.DataFrame(
        {
            "Predicted Positive Probability": y_prob,
            "Actual Class": np.where(y_true == 1, "Actual Positive (1)", "Actual Negative (0)"),
        }
    )
    fig = px.histogram(
        plot_df,
        x="Predicted Positive Probability",
        color="Actual Class",
        nbins=40,
        barmode="overlay",
        opacity=0.68,
        color_discrete_map={
            "Actual Positive (1)": PALETTE["positive"],
            "Actual Negative (0)": PALETTE["negative"],
        },
    )
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color=PALETTE["primary"],
        annotation_text="Threshold (0.50)",
        annotation_position="top right",
    )
    fig.update_xaxes(range=[0.0, 1.0])
    fig.update_yaxes(title_text="Test Review Count")
    return apply_research_plotly_style(
        fig,
        title="Predicted Probability by True Class",
        height=height,
        show_legend=True,
    )


def plot_actual_vs_predicted_bar(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    height: int = 370,
) -> go.Figure:
    """Grouped bar chart comparing ground-truth and predicted class counts."""
    actual_neg = int((y_true == 0).sum())
    actual_pos = int((y_true == 1).sum())
    pred_neg = int((y_pred == 0).sum())
    pred_pos = int((y_pred == 1).sum())

    fig = go.Figure(
        data=[
            go.Bar(
                name="Actual Label",
                x=["Negative (0)", "Positive (1)"],
                y=[actual_neg, actual_pos],
                marker_color=PALETTE["primary"],
                text=[f"{actual_neg:,}", f"{actual_pos:,}"],
                textposition="auto",
            ),
            go.Bar(
                name="Predicted Label",
                x=["Negative (0)", "Positive (1)"],
                y=[pred_neg, pred_pos],
                marker_color=PALETTE["secondary"],
                text=[f"{pred_neg:,}", f"{pred_pos:,}"],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Test Sample Count")
    return apply_research_plotly_style(
        fig,
        title="Actual vs. Predicted Sentiment",
        height=height,
        show_legend=True,
    )


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    height: int = 380,
) -> go.Figure:
    """Interactive ROC curve with AUC annotation."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"PyTorch RNN (AUC = {roc_auc:.4f})",
            line={"color": PALETTE["secondary"], "width": 2.5},
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.50)",
            line={"color": "#94A3B8", "width": 1.5, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="False Positive Rate (1 - Specificity)", range=[0, 1])
    fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[0, 1.02])
    return apply_research_plotly_style(
        fig,
        title=f"ROC Curve (AUC = {roc_auc:.4f})",
        height=height,
        show_legend=True,
    )


def plot_precision_recall_curve(
    recall: np.ndarray,
    precision: np.ndarray,
    average_precision: float,
    height: int = 380,
) -> go.Figure:
    """Interactive Precision-Recall curve with Average Precision score."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PyTorch RNN (AP = {average_precision:.4f})",
            line={"color": PALETTE["positive"], "width": 2.5},
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Recall (Sensitivity)", range=[0, 1])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    return apply_research_plotly_style(
        fig,
        title=f"Precision–Recall Curve (AP = {average_precision:.4f})",
        height=height,
        show_legend=True,
    )


def plot_confusion_matrix_seaborn(cm: np.ndarray) -> matplotlib.figure.Figure:
    """Static scientific Seaborn confusion matrix heatmap with counts and percentages."""
    total = cm.sum()
    quad_labels = [["True Negative (TN)", "False Positive (FP)"], ["False Negative (FN)", "True Positive (TP)"]]
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            count = cm[i, j]
            pct = (count / total * 100.0) if total > 0 else 0.0
            annot[i, j] = f"{quad_labels[i][j]}\n{count:,} ({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=140)
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.set_facecolor(PALETTE["surface"])

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=False,
        linewidths=1.5,
        linecolor="#FFFFFF",
        annot_kws={"size": 10.5, "weight": "bold"},
        xticklabels=["Predicted Negative (0)", "Predicted Positive (1)"],
        yticklabels=["Actual Negative (0)", "Actual Positive (1)"],
        ax=ax,
    )
    ax.set_title(
        "Confusion Matrix — Reconstructed Test Set",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["primary"],
        pad=12,
    )
    ax.set_xlabel("Model Prediction", fontsize=10.5, color=PALETTE["text_primary"], labelpad=8)
    ax.set_ylabel("Ground Truth", fontsize=10.5, color=PALETTE["text_primary"], labelpad=8)
    ax.tick_params(colors=PALETTE["text_primary"], labelsize=9.5)
    fig.tight_layout()
    return fig


def plot_wordcloud_figure(
    freq_df: pd.DataFrame,
    sentiment_label: str,
    colormap: str = "Greens",
) -> matplotlib.figure.Figure | None:
    """Build a Matplotlib word cloud figure if ``wordcloud`` is installed."""
    if not is_wordcloud_available():
        return None

    from wordcloud import WordCloud  # type: ignore[import-not-found]

    freqs: dict[str, int] = dict(zip(freq_df["term"], freq_df["frequency"]))
    wc = WordCloud(
        width=800,
        height=420,
        background_color=PALETTE["surface"],
        colormap=colormap,
        max_words=100,
        prefer_horizontal=0.85,
    ).generate_from_frequencies(freqs)

    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        f"{sentiment_label} Review Word Cloud",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["primary"],
        pad=8,
    )
    fig.tight_layout()
    return fig
