"""Page 6: Technical Methodology, Architecture & Limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import NOTEBOOK_STATS, PALETTE
from src.preprocessing import preprocess_text_with_steps
from src.ui import render_flow_diagram, render_page_header, render_section_heading


def render() -> None:
    render_page_header(
        title="Methodology & Technical Architecture",
        subtitle="NLP Pipeline, Single-Timestep PyTorch RNN Design & Engineering Tradeoffs",
        description=(
            "Complete technical documentation of the preprocessing pipeline, TF-IDF vectorization, "
            "PyTorch RNN formulation, training hyperparameters, and methodological limitations."
        ),
        kicker="Technical Documentation",
    )

    # Project Objective
    render_section_heading("Project Objective")
    st.markdown(
        f'<div class="surface-card">'
        f'<p style="font-size:0.93rem;line-height:1.65;margin-bottom:0;">'
        f'The goal of <strong>IMDB Sentiment Intelligence</strong> is to classify unstructured movie '
        f'reviews from the 50,000-sample IMDB benchmark into binary sentiment polarities '
        f'(<strong>POSITIVE</strong> vs. <strong>NEGATIVE</strong>) while demonstrating clean '
        f'separation between model artifacts, reproducible evaluation, batch inference engineering, '
        f'and transparent reporting of model limitations.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # NLP Pipeline
    render_section_heading("End-to-End NLP Inference Pipeline")
    render_flow_diagram(
        [
            ("Raw Movie Review", "Input string", False),
            ("Text Preprocessing", "6 deterministic stages", False),
            ("TF-IDF Vectorization", "5,000-dim sparse vector", True),
            ("PyTorch RNN", "1 layer, 128 hidden units", True),
            ("Sigmoid Probability", "Score in (0, 1)", False),
            ("Sentiment Classification", "Threshold > 0.50", True),
        ]
    )

    # Preprocessing Explanation
    render_section_heading("Text Preprocessing Pipeline (Exact Legacy Compatibility)")
    prep_rows = [
        {
            "Step": "1. Lowercase Conversion",
            "Operation": "<code>text.lower()</code>",
            "Purpose": "Normalizes casing so 'Great' and 'great' map identically.",
        },
        {
            "Step": "2. URL Removal",
            "Operation": '<code>re.sub(r"http\\S+", "", text)</code>',
            "Purpose": "Removes embedded HTTP/HTTPS hyperlinks from review text.",
        },
        {
            "Step": "3. Punctuation Removal",
            "Operation": '<code>re.sub(r"[^A-Za-z0-9\\s]", "", text)</code>',
            "Purpose": "Retains only alphanumeric characters and whitespace.",
        },
        {
            "Step": "4. HTML Tag Removal",
            "Operation": '<code>re.sub(r"&lt;.*?&gt;", "", text)</code>',
            "Purpose": (
                "Executed after Step 3 in the notebook; because '&lt;' and '&gt;' were already "
                "stripped, HTML breaks such as '&lt;br /&gt;' remain as token 'br'."
            ),
        },
        {
            "Step": "5. Stopword Removal",
            "Operation": "<code>word_tokenize</code> + <code>text.replace(word, '')</code>",
            "Purpose": (
                "Checks NLTK English stopwords and removes each matched stopword via string replacement. "
                "Preserved verbatim to maintain exact parity with the saved TF-IDF vocabulary."
            ),
        },
        {
            "Step": "6. Porter Stemming",
            "Operation": "NLTK <code>PorterStemmer</code> per token",
            "Purpose": "Reduces inflected word forms to stems and rejoins with single spaces.",
        },
    ]
    rows_html = "".join(
        f'<tr>'
        f'<td style="padding:0.65rem 0.85rem;font-weight:600;color:{PALETTE["primary"]};'
        f'border-bottom:1px solid {PALETTE["border"]};white-space:nowrap;">{r["Step"]}</td>'
        f'<td style="padding:0.65rem 0.85rem;border-bottom:1px solid {PALETTE["border"]};'
        f'font-size:0.86rem;">{r["Operation"]}</td>'
        f'<td style="padding:0.65rem 0.85rem;border-bottom:1px solid {PALETTE["border"]};'
        f'color:{PALETTE["text_primary"]};font-size:0.88rem;line-height:1.5;">{r["Purpose"]}</td>'
        f'</tr>'
        for r in prep_rows
    )
    st.markdown(
        f'<div class="surface-card" style="padding:0;overflow-x:auto;">'
        f'<table style="width:100%;border-collapse:collapse;text-align:left;">'
        f'<thead><tr style="background-color:{PALETTE["background"]};">'
        f'<th style="padding:0.7rem 0.85rem;font-size:0.8rem;text-transform:uppercase;'
        f'color:{PALETTE["text_secondary"]};border-bottom:1px solid {PALETTE["border"]};">Stage</th>'
        f'<th style="padding:0.7rem 0.85rem;font-size:0.8rem;text-transform:uppercase;'
        f'color:{PALETTE["text_secondary"]};border-bottom:1px solid {PALETTE["border"]};">Operation</th>'
        f'<th style="padding:0.7rem 0.85rem;font-size:0.8rem;text-transform:uppercase;'
        f'color:{PALETTE["text_secondary"]};border-bottom:1px solid {PALETTE["border"]};">Purpose &amp; Behavior</th>'
        f'</tr></thead><tbody>{rows_html}</tbody></table></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="warning-banner">'
        "<strong>Why Legacy Preprocessing Is Preserved Verbatim:</strong> In Step 5, "
        "<code>text.replace(word, '')</code> matches stopword substrings even inside longer words "
        "(e.g., stripping <code>'on'</code> or <code>'is'</code> inside larger tokens), and Step 3 "
        "runs before Step 4. Because <code>models/tfidf_vectorizer.pkl</code> and "
        "<code>models/rnn_model.pth</code> were trained directly on those resulting tokens, replacing "
        "this function silently with token-level stopword filtering would break feature alignment "
        "and degrade accuracy. Fixing preprocessing cleanly requires regenerating the TF-IDF "
        "vectorizer and retraining the RNN."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Interactive Preprocessing Trace Demo (Inspect Exact Stage Outputs)"):
        sample_in = st.text_input(
            "Sample text to trace through the 6 stages",
            value="One of the best movies I watched!<br />Check http://example.com for details.",
            key="methodology_trace_input",
        )
        if sample_in.strip():
            trace = preprocess_text_with_steps(sample_in)
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Stage": "Raw Input", "Text": trace.raw_text},
                        {"Stage": "1. Lowercase", "Text": trace.lowercased},
                        {"Stage": "2. URL Removal", "Text": trace.urls_removed},
                        {"Stage": "3. Punctuation Removal", "Text": trace.punctuation_removed},
                        {"Stage": "4. HTML Removal", "Text": trace.html_removed},
                        {"Stage": "5. Stopword Replace", "Text": trace.stopwords_removed},
                        {"Stage": "6. Porter Stemmed", "Text": trace.stemmed},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    # TF-IDF & RNN Architecture
    render_section_heading("TF-IDF Representation & PyTorch RNN Architecture")
    st.markdown(
        f'<div class="surface-card">'
        f'<h4 style="margin-top:0;color:{PALETTE["primary"]};">TF-IDF Vectorization</h4>'
        f'<p style="font-size:0.91rem;line-height:1.6;margin-bottom:0;">'
        f'Term Frequency–Inverse Document Frequency (<code>TfidfVectorizer(max_features=5000)</code>) '
        f'transforms preprocessed text into a fixed <strong>5,000-dimensional</strong> sparse vector. '
        f'Each entry weights a term by how often it appears in the review relative to how rarely '
        f'it appears across the corpus, normalized to unit L2 norm. During inference, the dashboard '
        f'calls <code>vectorizer.transform(...)</code> only and never refits the vocabulary.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    render_flow_diagram(
        [
            ("Input (5000 Features)", "TF-IDF vector (B, 5000)", False),
            ("Sequence Dimension", "unsqueeze(1) -> (B, 1, 5000)", True),
            ("RNN (128 Hidden Units)", "nn.RNN(5000, 128, 1, batch_first=True)", True),
            ("Fully Connected Layer", "nn.Linear(128, 1) on out[:, -1, :]", False),
            ("Sigmoid", "torch.sigmoid(logit)", False),
            ("Binary Prediction", "POSITIVE (>0.5) / NEGATIVE", True),
        ]
    )

    st.markdown(
        '<div class="note-banner">'
        "<strong>Architectural Clarification (Single Recurrent Timestep):</strong> This model passes "
        "the entire 5,000-dimensional TF-IDF vector as a <strong>single timestep</strong> "
        "(<code>sequence_length = 1</code> via <code>xb.unsqueeze(1)</code>). It does <em>not</em> "
        "process individual words sequentially across multiple timesteps. Mathematically, a single-step "
        "Elman RNN with zero-initialized hidden state computes "
        "<code>h = tanh(W_ih * x + b_ih + b_hh)</code> before the linear readout layer."
        "</div>",
        unsafe_allow_html=True,
    )

    # Training Configuration & Limitations
    col_cfg, col_lim = st.columns(2, gap="medium")
    with col_cfg:
        render_section_heading("Training Configuration")
        cfg_df = pd.DataFrame(
            [
                {"Parameter": "Epochs", "Value": str(NOTEBOOK_STATS["epochs"])},
                {"Parameter": "Batch Size", "Value": str(NOTEBOOK_STATS["batch_size"])},
                {"Parameter": "Optimizer", "Value": str(NOTEBOOK_STATS["optimizer"])},
                {"Parameter": "Loss Function", "Value": f"{NOTEBOOK_STATS['loss_function']} (after Sigmoid)"},
                {"Parameter": "Input Features", "Value": f"{NOTEBOOK_STATS['input_features']:,}"},
                {"Parameter": "Hidden Size", "Value": str(NOTEBOOK_STATS["hidden_size"])},
                {"Parameter": "Recurrent Layers", "Value": str(NOTEBOOK_STATS["num_layers"])},
                {"Parameter": "Train / Test Split", "Value": "80% / 20% (random_state=42)"},
            ]
        )
        st.dataframe(cfg_df, width="stretch", hide_index=True)

    with col_lim:
        render_section_heading("Known Project Limitations")
        st.markdown(
            f'<div class="surface-card">'
            f'<ul style="font-size:0.89rem;line-height:1.68;margin-bottom:0;">'
            f'<li><strong>Bag-of-Words TF-IDF Features:</strong> Discards word order, syntax, '
            f'and long-range negation scope (e.g., "not good" vs. "good").</li>'
            f'<li><strong>Single Recurrent Timestep:</strong> Feeding a TF-IDF vector at '
            f'<code>seq_len=1</code> prevents the RNN from modeling sequential token dependencies.</li>'
            f'<li><strong>Binary Output Only:</strong> Forces every review into POSITIVE or NEGATIVE '
            f'without a neutral or mixed-sentiment category.</li>'
            f'<li><strong>Legacy Preprocessing Artifacts:</strong> Punctuation removal before HTML '
            f'stripping leaves <code>br</code> tokens, and substring stopword replacement mutates '
            f'overlapping words; resolving either requires retraining.</li>'
            f'<li><strong>Vocabulary Leakage in Evaluation:</strong> The saved vectorizer was fitted '
            f'before the 80/20 split, so test metrics reflect shared vocabulary and IDF statistics.</li>'
            f'</ul>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Summary & Technology Stack
    render_section_heading("Project Summary & Technology Stack")
    stack_cols = st.columns(4, gap="small")
    stack_items = [
        ("Core Runtime & UI", "Python, Streamlit"),
        ("Deep Learning & NLP", "PyTorch, Scikit-learn, NLTK"),
        ("Data & Serialization", "Pandas, NumPy, Joblib"),
        ("Visualization", "Plotly, Matplotlib, Seaborn"),
    ]
    for col, (cat, tools) in zip(stack_cols, stack_items):
        with col:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">{cat}</div>'
                f'<div style="font-size:1rem;font-weight:700;color:{PALETTE["primary"]};">{tools}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


render()
