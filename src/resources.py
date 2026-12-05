"""Streamlit resource and data caching wrappers decoupling UI from backend logic."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import NOTEBOOK_STATS
from src.data_loader import DatasetBundle, load_imdb_dataset
from src.evaluation import EvaluationResult, evaluate_saved_model
from src.model import (
    RNN,
    load_rnn_model,
    load_tfidf_vectorizer,
    verify_artifact_compatibility,
)
from src.preprocessing import ensure_nltk_resources, extract_top_eda_terms


@st.cache_resource(show_spinner="Loading PyTorch RNN checkpoint and TF-IDF vectorizer...")
def get_model_bundle() -> tuple[RNN, TfidfVectorizer, dict[str, Any], torch.device]:
    """Load and cache the trained RNN, TF-IDF vectorizer, metadata, and device once."""
    ensure_nltk_resources(auto_download=True)
    model, meta, device = load_rnn_model()
    vectorizer = load_tfidf_vectorizer()
    verify_artifact_compatibility(meta, vectorizer)
    return model, vectorizer, meta, device


@st.cache_data(show_spinner="Loading and auditing IMDB dataset...")
def get_dataset_bundle() -> DatasetBundle:
    """Load and cache the audited IMDB dataset bundle."""
    return load_imdb_dataset()


@st.cache_data(show_spinner="Computing most frequent terms by sentiment...")
def get_eda_word_frequencies(top_n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute and cache top-N EDA unigram frequencies for positive and negative reviews."""
    bundle = get_dataset_bundle()
    df = bundle.dedup_df
    pos_texts = df.loc[df["sentiment"] == "positive", "review"].tolist()
    neg_texts = df.loc[df["sentiment"] == "negative", "review"].tolist()
    pos_df = extract_top_eda_terms(pos_texts, top_n=top_n)
    neg_df = extract_top_eda_terms(neg_texts, top_n=top_n)
    return pos_df, neg_df


@st.cache_data(
    show_spinner=(
        "Reconstructing the original 9,917-review test split and evaluating the saved "
        "PyTorch RNN (cached after first run; takes ~25–30s initially)..."
    )
)
def get_cached_evaluation(
    test_size: float = float(NOTEBOOK_STATS["test_size"]),
    random_state: int = int(NOTEBOOK_STATS["random_state"]),
) -> EvaluationResult:
    """Compute and cache the full evaluation suite on the reconstructed test split."""
    model, vectorizer, _, device = get_model_bundle()
    bundle = get_dataset_bundle()
    return evaluate_saved_model(
        dedup_df=bundle.dedup_df,
        model=model,
        vectorizer=vectorizer,
        device=device,
        test_size=test_size,
        random_state=random_state,
    )
