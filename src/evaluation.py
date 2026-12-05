"""Reproducible model evaluation mirroring the original notebook test split."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import DEFAULT_BATCH_SIZE, NOTEBOOK_STATS
from src.model import RNN
from src.prediction import _run_rnn_probabilities
from src.preprocessing import preprocess_batch


@dataclass(frozen=True)
class EvaluationResult:
    """Comprehensive evaluation outputs computed dynamically from the saved RNN."""

    y_true: np.ndarray
    y_prob: np.ndarray
    y_pred: np.ndarray
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    specificity: float
    average_precision: float
    confusion_matrix: np.ndarray
    tn: int
    fp: int
    fn: int
    tp: int
    fpr: np.ndarray
    tpr: np.ndarray
    roc_thresholds: np.ndarray
    pr_precision: np.ndarray
    pr_recall: np.ndarray
    pr_thresholds: np.ndarray
    classification_report_df: pd.DataFrame
    train_sample_count: int
    test_sample_count: int
    notebook_reported_accuracy: float
    accuracy_delta: float
    evaluation_time_seconds: float


def evaluate_saved_model(
    dedup_df: pd.DataFrame,
    model: RNN,
    vectorizer: TfidfVectorizer,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    test_size: float = float(NOTEBOOK_STATS["test_size"]),
    random_state: int = int(NOTEBOOK_STATS["random_state"]),
    progress_callback: Callable[[float, str], None] | None = None,
) -> EvaluationResult:
    """Evaluate the saved PyTorch RNN on the reconstructed original test split.

    Preserves the exact notebook procedure:
    1. Duplicate removal (passed via ``dedup_df``).
    2. Label encoding (``negative`` -> 0, ``positive`` -> 1).
    3. ``train_test_split(..., test_size=0.2, random_state=42)``.
       Note: Because ``train_test_split`` depends only on row count and seed, and
       ``models/tfidf_vectorizer.pkl`` was already fitted in the notebook,
       preprocessing the reconstructed 9,917 test rows and calling
       ``vectorizer.transform`` reproduces the exact notebook ``X_test`` matrix.
    4. Batched inference using ``model.eval()`` and ``torch.inference_mode()``.
    """
    t0 = time.perf_counter()

    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(dedup_df["sentiment"].astype(str))
    # Verify positive class maps to label 1 (alphabetical: negative=0, positive=1)
    if list(label_encoder.classes_) != ["negative", "positive"]:
        y_all = (dedup_df["sentiment"].astype(str).str.lower() == "positive").astype(int).to_numpy()

    reviews_train, reviews_test, _, y_test = train_test_split(
        dedup_df["review"].tolist(),
        y_all,
        test_size=test_size,
        random_state=random_state,
    )

    def _prep_cb(frac: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(frac * 0.78, msg)

    processed_test, _ = preprocess_batch(reviews_test, progress_callback=_prep_cb)

    if progress_callback is not None:
        progress_callback(0.82, "Vectorizing reconstructed test set with saved TF-IDF...")

    x_test_sparse = vectorizer.transform(processed_test)

    def _infer_cb(frac: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(0.85 + frac * 0.15, msg)

    y_prob = _run_rnn_probabilities(
        x_test_sparse,
        model=model,
        device=device,
        batch_size=batch_size,
        progress_callback=_infer_cb,
    )
    y_pred = (y_prob > 0.5).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))
    avg_prec = float(average_precision_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob, pos_label=1)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_prob, pos_label=1)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Negative (0)", "Positive (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T
    report_df.index.name = "Class / Metric"
    report_df = report_df.reset_index()

    notebook_acc = float(NOTEBOOK_STATS["test_accuracy"])

    return EvaluationResult(
        y_true=np.asarray(y_test, dtype=int),
        y_prob=np.asarray(y_prob, dtype=np.float64),
        y_pred=np.asarray(y_pred, dtype=int),
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=auc,
        specificity=specificity,
        average_precision=avg_prec,
        confusion_matrix=cm,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        fpr=fpr,
        tpr=tpr,
        roc_thresholds=roc_thresholds,
        pr_precision=pr_precision,
        pr_recall=pr_recall,
        pr_thresholds=pr_thresholds,
        classification_report_df=report_df,
        train_sample_count=len(reviews_train),
        test_sample_count=len(reviews_test),
        notebook_reported_accuracy=notebook_acc,
        accuracy_delta=acc - notebook_acc,
        evaluation_time_seconds=time.perf_counter() - t0,
    )
