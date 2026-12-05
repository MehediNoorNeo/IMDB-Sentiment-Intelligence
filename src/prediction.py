"""Single and memory-safe batch sentiment inference using the saved PyTorch RNN."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import DEFAULT_BATCH_SIZE
from src.model import RNN
from src.preprocessing import preprocess_batch, preprocess_text


@dataclass(frozen=True)
class PredictionResult:
    """Structured output for a single movie review prediction."""

    raw_text: str
    processed_text: str
    positive_probability: float
    negative_probability: float
    predicted_label: int
    predicted_sentiment: str
    confidence: float
    active_feature_count: int
    is_empty_after_preprocessing: bool
    inference_time_ms: float


@dataclass(frozen=True)
class BatchPredictionOutput:
    """Batch inference output table and summary counts."""

    results_df: pd.DataFrame
    total_rows: int
    processed_rows: int
    skipped_rows: int
    positive_count: int
    negative_count: int
    positive_rate: float
    negative_rate: float
    elapsed_seconds: float


def _run_rnn_probabilities(
    sparse_features: Any,
    model: RNN,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_callback: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """Run batched forward passes through the RNN and return sigmoid probabilities."""
    total_samples = sparse_features.shape[0]
    if total_samples == 0:
        return np.empty(0, dtype=np.float32)

    probs_chunks: list[np.ndarray] = []
    model.eval()

    with torch.inference_mode():
        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            dense_batch = sparse_features[start:end].toarray()
            tensor_batch = torch.tensor(
                dense_batch,
                dtype=torch.float32,
                device=device,
            ).unsqueeze(1)
            logits = model(tensor_batch).view(-1)
            batch_probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs_chunks.append(batch_probs)

            if progress_callback is not None:
                progress_callback(
                    end / total_samples,
                    f"Scored {end:,} / {total_samples:,} reviews",
                )

    return np.concatenate(probs_chunks, axis=0)


def predict_single(
    text: Any,
    model: RNN,
    vectorizer: TfidfVectorizer,
    device: torch.device,
) -> PredictionResult:
    """Preprocess and classify a single movie review."""
    t0 = time.perf_counter()
    processed_text = preprocess_text(text)
    features = vectorizer.transform([processed_text])
    active_features = int(features.nnz)

    probs = _run_rnn_probabilities(features, model, device, batch_size=1)
    pos_prob = float(np.clip(probs[0], 0.0, 1.0))
    neg_prob = float(1.0 - pos_prob)
    pred_label = int(pos_prob > 0.5)
    pred_sentiment = "POSITIVE" if pred_label == 1 else "NEGATIVE"
    confidence = float(max(pos_prob, neg_prob))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PredictionResult(
        raw_text=str(text),
        processed_text=processed_text,
        positive_probability=pos_prob,
        negative_probability=neg_prob,
        predicted_label=pred_label,
        predicted_sentiment=pred_sentiment,
        confidence=confidence,
        active_feature_count=active_features,
        is_empty_after_preprocessing=not bool(processed_text.strip()),
        inference_time_ms=elapsed_ms,
    )


def predict_batch(
    texts: Sequence[Any],
    model: RNN,
    vectorizer: TfidfVectorizer,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_callback: Callable[[float, str], None] | None = None,
) -> BatchPredictionOutput:
    """Preprocess and score a batch of reviews cleanly, handling missing/empty rows."""
    t0 = time.perf_counter()
    total_rows = len(texts)

    def _prep_cb(frac: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(frac * 0.65, msg)

    processed_texts, valid_flags = preprocess_batch(texts, progress_callback=_prep_cb)

    valid_indices = [idx for idx, is_valid in enumerate(valid_flags) if is_valid]
    valid_processed = [processed_texts[idx] for idx in valid_indices]

    pos_probs_full = np.full(total_rows, np.nan, dtype=np.float64)
    neg_probs_full = np.full(total_rows, np.nan, dtype=np.float64)
    confidences_full = np.full(total_rows, np.nan, dtype=np.float64)
    pred_labels_full: list[int | None] = [None] * total_rows
    pred_sentiments_full: list[str] = ["INVALID (EMPTY)"] * total_rows
    status_full: list[str] = ["Skipped — empty or missing review"] * total_rows
    active_features_full = np.zeros(total_rows, dtype=int)

    if valid_indices:
        if progress_callback is not None:
            progress_callback(0.7, "Vectorizing preprocessed reviews with saved TF-IDF...")
        features_sparse = vectorizer.transform(valid_processed)
        nnz_per_row = np.asarray(features_sparse.getnnz(axis=1)).ravel()

        def _infer_cb(frac: float, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(0.72 + frac * 0.28, msg)

        valid_probs = _run_rnn_probabilities(
            features_sparse,
            model=model,
            device=device,
            batch_size=max(1, int(batch_size)),
            progress_callback=_infer_cb,
        )

        for local_i, orig_idx in enumerate(valid_indices):
            p_pos = float(np.clip(valid_probs[local_i], 0.0, 1.0))
            p_neg = float(1.0 - p_pos)
            label = int(p_pos > 0.5)
            pos_probs_full[orig_idx] = p_pos
            neg_probs_full[orig_idx] = p_neg
            confidences_full[orig_idx] = max(p_pos, p_neg)
            pred_labels_full[orig_idx] = label
            pred_sentiments_full[orig_idx] = "POSITIVE" if label == 1 else "NEGATIVE"
            active_features_full[orig_idx] = int(nnz_per_row[local_i])
            if nnz_per_row[local_i] == 0:
                status_full[orig_idx] = "Processed (0 vocabulary matches)"
            else:
                status_full[orig_idx] = "Processed"

    results_df = pd.DataFrame(
        {
            "review": ["" if (t is None or pd.isna(t)) else str(t) for t in texts],
            "predicted_sentiment": pred_sentiments_full,
            "predicted_label": pred_labels_full,
            "positive_probability": pos_probs_full,
            "negative_probability": neg_probs_full,
            "prediction_confidence": confidences_full,
            "active_tfidf_features": active_features_full,
            "processing_status": status_full,
        }
    )

    processed_rows = len(valid_indices)
    skipped_rows = total_rows - processed_rows
    positive_count = int((results_df["predicted_sentiment"] == "POSITIVE").sum())
    negative_count = int((results_df["predicted_sentiment"] == "NEGATIVE").sum())
    positive_rate = (positive_count / processed_rows) if processed_rows > 0 else 0.0
    negative_rate = (negative_count / processed_rows) if processed_rows > 0 else 0.0

    return BatchPredictionOutput(
        results_df=results_df,
        total_rows=total_rows,
        processed_rows=processed_rows,
        skipped_rows=skipped_rows,
        positive_count=positive_count,
        negative_count=negative_count,
        positive_rate=positive_rate,
        negative_rate=negative_rate,
        elapsed_seconds=time.perf_counter() - t0,
    )
