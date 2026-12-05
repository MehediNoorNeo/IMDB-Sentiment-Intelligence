"""Page 2: Interactive Single-Review Sentiment Prediction."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.prediction import PredictionResult, predict_single
from src.preprocessing import (
    InvalidReviewInputError,
    NLTKResourceError,
    preprocess_text_with_steps,
)
from src.resources import get_model_bundle
from src.ui import render_page_header, render_section_heading
from src.visualization import apply_research_plotly_style

_EXAMPLE_REVIEWS: list[dict[str, str]] = [
    {
        "label": "Positive Review — Cinematic Craft",
        "text": (
            "An unforgettable theatrical experience. The cinematography is breathtaking, "
            "the screenplay balances tension and warmth effortlessly, and every member of "
            "the cast delivers a nuanced, deeply believable performance from start to finish."
        ),
    },
    {
        "label": "Negative Review — Pacing & Writing",
        "text": (
            "What a disappointing waste of a promising premise. The pacing drags painfully "
            "through the second act, the dialogue sounds unnatural and forced, and the "
            "predictable ending leaves zero emotional impact."
        ),
    },
    {
        "label": "Positive Review — Character Drama",
        "text": (
            "A smart, finely acted drama that trusts its audience. Subtle direction and "
            "an understated musical score elevate what could have been a simple story "
            "into one of the strongest films of the decade."
        ),
    },
]


def _load_example_callback(example_text: str) -> None:
    st.session_state["single_review_input"] = example_text
    st.session_state.pop("single_prediction_result", None)
    st.session_state.pop("single_prediction_error", None)


def _clear_input_callback() -> None:
    st.session_state["single_review_input"] = ""
    st.session_state.pop("single_prediction_result", None)
    st.session_state.pop("single_prediction_error", None)


def _build_probability_bar(pos_prob: float, neg_prob: float) -> go.Figure:
    """Create a horizontal stacked probability indicator bar."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Model Score"],
            x=[pos_prob * 100.0],
            name=f"Positive ({pos_prob * 100:.1f}%)",
            orientation="h",
            marker_color=PALETTE["positive"],
            text=f"POSITIVE {pos_prob * 100:.1f}%",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="Positive Score: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Model Score"],
            x=[neg_prob * 100.0],
            name=f"Negative ({neg_prob * 100:.1f}%)",
            orientation="h",
            marker_color=PALETTE["negative"],
            text=f"NEGATIVE {neg_prob * 100:.1f}%",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="Negative Score: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title_text="Sigmoid Score Split (%)")
    fig.update_yaxes(showticklabels=False)
    return apply_research_plotly_style(
        fig,
        title="Visual Sentiment Score Indicator",
        height=170,
        show_legend=False,
    )


def _render_prediction_result(result: PredictionResult) -> None:
    is_pos = result.predicted_sentiment == "POSITIVE"
    card_cls = "sentiment-card-pos" if is_pos else "sentiment-card-neg"
    badge_cls = "sentiment-badge-pos" if is_pos else "sentiment-badge-neg"
    accent_color = PALETTE["positive"] if is_pos else PALETTE["negative"]

    st.markdown(
        f'<div class="{card_cls}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">'
        f'<div>'
        f'<div style="font-size:0.8rem;font-weight:600;color:{PALETTE["text_secondary"]};'
        f'text-transform:uppercase;letter-spacing:0.05em;">Predicted Sentiment</div>'
        f'<div style="margin-top:0.35rem;"><span class="{badge_cls}">'
        f'{html.escape(result.predicted_sentiment)}</span></div>'
        f'</div>'
        f'<div style="text-align:right;">'
        f'<div style="font-size:0.8rem;font-weight:600;color:{PALETTE["text_secondary"]};'
        f'text-transform:uppercase;letter-spacing:0.05em;">Confidence</div>'
        f'<div style="font-size:1.75rem;font-weight:700;color:{accent_color};">'
        f'{result.confidence * 100:.1f}%</div>'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    r1c1, r1c2 = st.columns(2, gap="small")
    r1c1.metric("Positive Probability", f"{result.positive_probability * 100:.1f}%")
    r1c2.metric("Negative Probability", f"{result.negative_probability * 100:.1f}%")
    r2c1, r2c2 = st.columns(2, gap="small")
    r2c1.metric("Matched TF-IDF Terms", f"{result.active_feature_count:,} / 5,000")
    r2c2.metric("Inference Latency", f"{result.inference_time_ms:.1f} ms")

    st.plotly_chart(
        _build_probability_bar(result.positive_probability, result.negative_probability),
        width="stretch",
    )

    if result.active_feature_count == 0:
        st.warning(
            "None of the preprocessed tokens in this input matched the 5,000-term TF-IDF "
            "vocabulary. The resulting score reflects only the model's baseline bias."
        )

    st.markdown(
        '<div class="note-banner">'
        "<strong>Probability Calibration Note:</strong> These percentages are raw sigmoid "
        "outputs from a binary cross-entropy (<code>BCELoss</code>) RNN classifier. "
        "They represent relative model confidence scores rather than calibrated real-world "
        "probabilities or classification guarantees."
        "</div>",
        unsafe_allow_html=True,
    )


def render() -> None:
    render_page_header(
        title="Single-Review Sentiment Prediction",
        subtitle="Live PyTorch RNN Inference with Exact Legacy Preprocessing",
        description=(
            "Enter or load a movie review to preprocess it with the exact notebook NLP pipeline, "
            "vectorize it with the saved TF-IDF vocabulary, and inspect live RNN scores."
        ),
        kicker="Interactive Inference",
    )

    if "single_review_input" not in st.session_state:
        st.session_state["single_review_input"] = ""

    col_input, col_output = st.columns([1.05, 1.0], gap="large")

    with col_input:
        render_section_heading("Review Input")

        selected_example = st.selectbox(
            "Select a sample review preset (optional)",
            options=[ex["label"] for ex in _EXAMPLE_REVIEWS],
            index=0,
        )
        selected_text = next(
            ex["text"] for ex in _EXAMPLE_REVIEWS if ex["label"] == selected_example
        )

        review_text = st.text_area(
            "Movie Review Text",
            key="single_review_input",
            height=220,
            placeholder=(
                "Paste or type an English movie review here (e.g., plot pacing, acting, "
                "cinematography, screenplay quality)..."
            ),
        )

        char_count = len(review_text)
        word_count = len(review_text.split()) if review_text.strip() else 0
        c_left, c_right = st.columns(2)
        c_left.caption(f"Characters: **{char_count:,}**")
        c_right.caption(f"Words: **{word_count:,}**")

        b1, b2, b3 = st.columns([1.2, 1.0, 1.0], gap="small")
        with b1:
            predict_clicked = st.button(
                "Predict Sentiment",
                type="primary",
                width="stretch",
            )
        with b2:
            st.button(
                "Example Review",
                width="stretch",
                on_click=_load_example_callback,
                args=(selected_text,),
            )
        with b3:
            st.button(
                "Clear Input",
                width="stretch",
                on_click=_clear_input_callback,
            )

        if predict_clicked:
            try:
                model, vectorizer, _, device = get_model_bundle()
                result = predict_single(review_text, model=model, vectorizer=vectorizer, device=device)
                st.session_state["single_prediction_result"] = result
                st.session_state.pop("single_prediction_error", None)
            except (InvalidReviewInputError, NLTKResourceError) as exc:
                st.session_state.pop("single_prediction_result", None)
                st.session_state["single_prediction_error"] = str(exc)
            except Exception:
                st.session_state.pop("single_prediction_result", None)
                st.session_state["single_prediction_error"] = (
                    "Prediction failed due to an unexpected preprocessing or inference error."
                )

    with col_output:
        render_section_heading("Prediction Output")
        err = st.session_state.get("single_prediction_error")
        pred_result: PredictionResult | None = st.session_state.get("single_prediction_result")

        if err:
            st.error(err)
        elif pred_result is not None:
            _render_prediction_result(pred_result)
        else:
            st.markdown(
                f'<div class="surface-card" style="text-align:center;padding:2.5rem 1.5rem;">'
                f'<div style="font-size:1.05rem;font-weight:600;color:{PALETTE["primary"]};">'
                f'Awaiting Review Input</div>'
                f'<p style="color:{PALETTE["text_secondary"]};font-size:0.9rem;margin-top:0.5rem;">'
                f'Enter a review on the left or click <strong>Example Review</strong>, then press '
                f'<strong>Predict Sentiment</strong> to run genuine inference with the saved PyTorch RNN.'
                f'</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Diagnostic Preprocessing Trace Expander (only when a valid result exists)
    pred_result = st.session_state.get("single_prediction_result")
    if pred_result is not None:
        with st.expander("Inspect Preprocessing Steps & Active TF-IDF Terms"):
            try:
                trace = preprocess_text_with_steps(pred_result.raw_text)
                st.markdown("**Stage-by-Stage Transformation (Exact Notebook Pipeline)**")
                st.dataframe(
                    [
                        {"Stage": "1. Lowercase", "Output Preview": trace.lowercased[:280]},
                        {"Stage": "2. URL Removal", "Output Preview": trace.urls_removed[:280]},
                        {"Stage": "3. Punctuation Removal", "Output Preview": trace.punctuation_removed[:280]},
                        {"Stage": "4. HTML Tag Removal", "Output Preview": trace.html_removed[:280]},
                        {"Stage": "5. Stopword String Replace", "Output Preview": trace.stopwords_removed[:280]},
                        {"Stage": "6. Porter Stemmed Tokens", "Output Preview": trace.stemmed[:280]},
                    ],
                    width="stretch",
                    hide_index=True,
                )
                _, vectorizer, _, _ = get_model_bundle()
                vec_row = vectorizer.transform([pred_result.processed_text])
                if vec_row.nnz > 0:
                    feature_names = vectorizer.get_feature_names_out()
                    indices = vec_row.indices
                    weights = vec_row.data
                    order = weights.argsort()[::-1][:15]
                    top_terms = [
                        {"TF-IDF Token": feature_names[indices[i]], "TF-IDF Weight": round(float(weights[i]), 4)}
                        for i in order
                    ]
                    st.markdown("**Highest-Weighted Matched Vocabulary Features**")
                    st.dataframe(top_terms, width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Unable to display preprocessing trace: {exc}")


render()
