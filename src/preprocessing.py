"""Exact NLP preprocessing pipeline compatible with the trained RNN & TF-IDF artifacts."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer

_URL_RE = re.compile(r"http\S+")
_PUNCT_RE = re.compile(r"[^A-Za-z0-9\s]")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_EDA_RE = re.compile(r"[^a-z\s]")

_PORTER_STEMMER = PorterStemmer()

_REQUIRED_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("stopwords", "corpora/stopwords"),
)


class NLTKResourceError(RuntimeError):
    """Raised when required NLTK corpora or tokenizers are unavailable."""


class InvalidReviewInputError(ValueError):
    """Raised when review input is empty, missing, or otherwise invalid."""


@dataclass(frozen=True)
class PreprocessingTrace:
    """Intermediate outputs across each stage of the original notebook pipeline."""

    raw_text: str
    lowercased: str
    urls_removed: str
    punctuation_removed: str
    html_removed: str
    stopwords_removed: str
    stemmed: str


def ensure_nltk_resources(auto_download: bool = True) -> dict[str, bool]:
    """Verify required NLTK resources exist, optionally downloading missing ones."""
    status: dict[str, bool] = {}
    missing: list[str] = []

    for package_name, resource_path in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
            status[package_name] = True
        except LookupError:
            if auto_download:
                try:
                    downloaded = nltk.download(package_name, quiet=True)
                    nltk.data.find(resource_path)
                    status[package_name] = bool(downloaded)
                except Exception:
                    status[package_name] = False
                    missing.append(package_name)
            else:
                status[package_name] = False
                missing.append(package_name)

    if missing:
        pkg_list = ", ".join(missing)
        raise NLTKResourceError(
            f"Missing required NLTK resource(s): {pkg_list}. "
            f"Run `python -m nltk.downloader {' '.join(missing)}` in an online environment."
        )

    return status


@lru_cache(maxsize=1)
def _get_stop_words() -> frozenset[str]:
    """Load English stopwords once after confirming NLTK resources are available."""
    ensure_nltk_resources(auto_download=True)
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=131072)
def _stem_token(token: str) -> str:
    """Memoized Porter stemming (exact deterministic match to PorterStemmer.stem)."""
    return _PORTER_STEMMER.stem(token)


def validate_review_text(text: Any) -> str:
    """Validate that a single review is a non-empty string."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        raise InvalidReviewInputError("Please enter a movie review before running prediction.")
    if not isinstance(text, str):
        raise InvalidReviewInputError("Review input must be valid text.")
    cleaned = text.strip()
    if not cleaned:
        raise InvalidReviewInputError("Review text cannot be empty or whitespace only.")
    return text


def _apply_notebook_pipeline(text: str) -> PreprocessingTrace:
    """Run the exact six-stage notebook preprocessing pipeline and capture traces."""
    stop_words = _get_stop_words()

    # Stage 1: Lowercase conversion
    lowercased = text.lower()

    # Stage 2: URL removal
    urls_removed = _URL_RE.sub("", lowercased)

    # Stage 3: Punctuation removal (original notebook order: before HTML tag removal)
    punctuation_removed = _PUNCT_RE.sub("", urls_removed)

    # Stage 4: HTML tag removal (kept in original order for exact model compatibility)
    html_removed = _HTML_RE.sub("", punctuation_removed)

    # Stage 5: Stopword removal preserving original string.replace behavior
    stopwords_removed = html_removed
    tokens = word_tokenize(stopwords_removed)
    for word in tokens:
        if word in stop_words:
            stopwords_removed = stopwords_removed.replace(word, "")

    # Stage 6: Porter stemming
    stemmed_tokens = [_stem_token(token) for token in word_tokenize(stopwords_removed)]
    stemmed = " ".join(stemmed_tokens)

    return PreprocessingTrace(
        raw_text=text,
        lowercased=lowercased,
        urls_removed=urls_removed,
        punctuation_removed=punctuation_removed,
        html_removed=html_removed,
        stopwords_removed=stopwords_removed,
        stemmed=stemmed,
    )


def preprocess_text(text: Any) -> str:
    """Preprocess a single movie review using the exact notebook-compatible pipeline.

    Important compatibility note:
        The original notebook removes punctuation before HTML tags and removes
        stopwords via ``text.replace(word, "")``. This function preserves that
        exact behavior because ``models/tfidf_vectorizer.pkl`` and
        ``models/rnn_model.pth`` were trained on its exact output. Correcting this
        behavior requires retraining the model and refitting a new vectorizer.
    """
    validated = validate_review_text(text)
    try:
        return _apply_notebook_pipeline(validated).stemmed
    except NLTKResourceError:
        raise
    except Exception as exc:
        raise RuntimeError("Text preprocessing failed due to an unexpected text parsing error.") from exc


def preprocess_text_with_steps(text: Any) -> PreprocessingTrace:
    """Preprocess a single review and return intermediate outputs for inspection."""
    validated = validate_review_text(text)
    try:
        return _apply_notebook_pipeline(validated)
    except NLTKResourceError:
        raise
    except Exception as exc:
        raise RuntimeError("Text preprocessing failed due to an unexpected text parsing error.") from exc


def preprocess_batch(
    texts: Sequence[Any],
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[list[str], list[bool]]:
    """Preprocess a sequence of reviews, safely flagging invalid or empty rows.

    Returns:
        Tuple of ``(processed_texts, valid_flags)`` aligned with the input sequence.
        Invalid/missing rows receive an empty string and ``False`` in ``valid_flags``.
    """
    ensure_nltk_resources(auto_download=True)
    total = len(texts)
    processed: list[str] = []
    valid_flags: list[bool] = []

    report_every = max(1, total // 25) if total > 0 else 1

    for idx, item in enumerate(texts):
        if item is None or pd.isna(item):
            processed.append("")
            valid_flags.append(False)
        else:
            item_str = str(item)
            if not item_str.strip():
                processed.append("")
                valid_flags.append(False)
            else:
                processed.append(_apply_notebook_pipeline(item_str).stemmed)
                valid_flags.append(True)

        if progress_callback is not None and ((idx + 1) % report_every == 0 or idx + 1 == total):
            progress_callback((idx + 1) / max(total, 1), f"Preprocessed {idx + 1:,} / {total:,} reviews")

    return processed, valid_flags


def clean_text_for_eda(text: str) -> str:
    """Clean text strictly for human-readable EDA frequency plots (never for model inference).

    Strips HTML tags BEFORE punctuation, removes URLs, keeps alphabetical words,
    and excludes standalone HTML line-break artifact ``br``.
    """
    lowered = text.lower()
    no_html = _HTML_RE.sub(" ", lowered)
    no_urls = _URL_RE.sub(" ", no_html)
    alpha_only = _NON_ALPHA_EDA_RE.sub(" ", no_urls)
    return alpha_only


def extract_top_eda_terms(
    texts: Sequence[str],
    top_n: int = 20,
    max_features: int = 5000,
) -> pd.DataFrame:
    """Compute top-N human-readable unigram frequencies for EDA visualizations."""
    ensure_nltk_resources(auto_download=True)
    stop_words = list(_get_stop_words() | {"br"})
    cleaned_docs = [clean_text_for_eda(str(t)) for t in texts]

    vectorizer = CountVectorizer(
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-z]{2,}\b",
        max_features=max_features,
    )
    matrix = vectorizer.fit_transform(cleaned_docs)
    counts = matrix.sum(axis=0).A1
    vocab = vectorizer.get_feature_names_out()

    freq_df = (
        pd.DataFrame({"term": vocab, "frequency": counts.astype(int)})
        .sort_values("frequency", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return freq_df
