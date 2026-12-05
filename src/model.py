"""PyTorch RNN architecture and trusted artifact loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import MODEL_PATH, VECTORIZER_PATH


class ModelArtifactError(RuntimeError):
    """Raised when required model or vectorizer artifacts cannot be loaded safely."""


class RNN(nn.Module):
    """PyTorch single-layer RNN classifier matching the saved training checkpoint.

    Receives an input tensor of shape ``(batch_size, 1, input_size)`` where a
    TF-IDF feature vector is expanded along a singleton sequence dimension,
    extracts the final recurrent timestep hidden state, and projects it through
    a linear layer to a single logit.
    """

    def __init__(
        self,
        input_size: int = 5000,
        hidden_size: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out


# Public alias for clarity when referencing the architecture externally
SentimentRNN = RNN


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise fall back safely to CPU."""
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    return torch.device("cpu")


def load_rnn_model(
    model_path: Path = MODEL_PATH,
    device: torch.device | None = None,
) -> tuple[RNN, dict[str, Any], torch.device]:
    """Load the trusted PyTorch RNN checkpoint onto the target device in eval mode."""
    resolved_path = Path(model_path).resolve()
    if resolved_path != MODEL_PATH.resolve():
        raise ModelArtifactError(
            "Refusing to load an untrusted model checkpoint outside the project artifacts directory."
        )
    if not resolved_path.is_file():
        raise ModelArtifactError(
            "Trained model checkpoint (models/rnn_model.pth) was not found."
        )

    target_device = device or get_device()
    try:
        checkpoint = torch.load(
            resolved_path,
            map_location=target_device,
            weights_only=True,
        )
    except Exception as exc:
        raise ModelArtifactError(
            "Unable to load the saved PyTorch RNN checkpoint safely."
        ) from exc

    required_keys = {"model_state_dict", "input_size", "hidden_size", "num_layers"}
    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint.keys()):
        raise ModelArtifactError(
            "Model checkpoint metadata is incomplete or incompatible."
        )

    input_size = int(checkpoint["input_size"])
    hidden_size = int(checkpoint["hidden_size"])
    num_layers = int(checkpoint["num_layers"])

    model = RNN(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()

    meta: dict[str, Any] = {
        "input_size": input_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": str(target_device),
    }
    return model, meta, target_device


def load_tfidf_vectorizer(vectorizer_path: Path = VECTORIZER_PATH) -> TfidfVectorizer:
    """Load the saved, pre-fitted TF-IDF vectorizer without ever refitting it."""
    resolved_path = Path(vectorizer_path).resolve()
    if resolved_path != VECTORIZER_PATH.resolve():
        raise ModelArtifactError(
            "Refusing to load an untrusted vectorizer outside the project artifacts directory."
        )
    if not resolved_path.is_file():
        raise ModelArtifactError(
            "Saved TF-IDF vectorizer (models/tfidf_vectorizer.pkl) was not found."
        )

    try:
        vectorizer = joblib.load(resolved_path)
    except Exception as exc:
        raise ModelArtifactError(
            "Unable to deserialize the saved TF-IDF vectorizer."
        ) from exc

    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_"):
        raise ModelArtifactError(
            "Loaded vectorizer artifact is not a fitted scikit-learn TfidfVectorizer."
        )

    return vectorizer


def verify_artifact_compatibility(
    checkpoint_meta: dict[str, Any],
    vectorizer: TfidfVectorizer,
) -> None:
    """Verify that the vectorizer vocabulary size matches the RNN input dimension."""
    vocab_size = len(vectorizer.vocabulary_)
    expected_input = int(checkpoint_meta["input_size"])
    if vocab_size != expected_input:
        raise ModelArtifactError(
            f"Artifact dimension mismatch: vectorizer vocabulary has {vocab_size} features, "
            f"but the RNN expects {expected_input}."
        )
