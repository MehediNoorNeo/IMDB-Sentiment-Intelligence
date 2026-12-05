"""Central configuration, palette, paths, and reference constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DATA_DIR: Path = PROJECT_ROOT / "data"

MODEL_PATH: Path = MODELS_DIR / "rnn_model.pth"
VECTORIZER_PATH: Path = MODELS_DIR / "tfidf_vectorizer.pkl"
TRAINING_LOSS_IMAGE_PATH: Path = ASSETS_DIR / "training_loss.png"

DATASET_CANDIDATE_PATHS: tuple[Path, ...] = (
    DATA_DIR / "IMDB Dataset.csv",
    PROJECT_ROOT / "IMDB Dataset.csv",
    PROJECT_ROOT / ".ipynb_checkpoints" / "IMDB Dataset-checkpoint.csv",
)

# Design system color palette (Professional Research Dashboard)
PALETTE: dict[str, str] = {
    "primary": "#163A5F",
    "secondary": "#2563EB",
    "background": "#F5F7FA",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text_primary": "#1F2937",
    "text_secondary": "#64748B",
    "positive": "#16A34A",
    "positive_soft": "#DCFCE7",
    "negative": "#DC2626",
    "negative_soft": "#FEE2E2",
    "warning_bg": "#FEF3C7",
    "warning_border": "#F59E0B",
    "info_bg": "#EFF6FF",
    "info_border": "#BFDBFE",
}

# Reference statistics and training setup documented in RNN_for_sentiment_analysis.ipynb
NOTEBOOK_STATS: dict[str, object] = {
    "total_reviews": 50_000,
    "duplicate_reviews": 418,
    "deduplicated_reviews": 49_582,
    "train_samples": 39_665,
    "test_samples": 9_917,
    "test_accuracy": 0.855399818493496,
    "input_features": 5_000,
    "hidden_size": 128,
    "num_layers": 1,
    "epochs": 10,
    "batch_size": 64,
    "optimizer": "Adam",
    "loss_function": "BCELoss",
    "random_state": 42,
    "test_size": 0.2,
}

# Recorded last-batch loss per epoch from cell 44 of RNN_for_sentiment_analysis.ipynb
NOTEBOOK_EPOCH_LAST_BATCH_LOSSES: list[dict[str, float | int]] = [
    {"epoch": 1, "last_batch_loss": 0.2394694685935974},
    {"epoch": 2, "last_batch_loss": 0.639268696308136},
    {"epoch": 3, "last_batch_loss": 0.2498013973236084},
    {"epoch": 4, "last_batch_loss": 0.14483481645584106},
    {"epoch": 5, "last_batch_loss": 0.28849470615386963},
    {"epoch": 6, "last_batch_loss": 0.32033678889274597},
    {"epoch": 7, "last_batch_loss": 0.132171630859375},
    {"epoch": 8, "last_batch_loss": 0.21205808222293854},
    {"epoch": 9, "last_batch_loss": 0.22491423785686493},
    {"epoch": 10, "last_batch_loss": 0.04464735835790634},
]

MAX_UPLOAD_SIZE_MB: int = 25
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
DEFAULT_BATCH_SIZE: int = 256
