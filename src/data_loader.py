"""Dataset loading, upload validation, and safe CSV export utilities."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATASET_CANDIDATE_PATHS, MAX_UPLOAD_SIZE_BYTES, MAX_UPLOAD_SIZE_MB, PROJECT_ROOT

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the IMDB Dataset CSV cannot be located."""


class CSVUploadError(ValueError):
    """Raised when an uploaded CSV fails security or schema validation."""


@dataclass(frozen=True)
class DatasetBundle:
    """In-memory audited dataset summary and deduplicated DataFrame."""

    dedup_df: pd.DataFrame
    original_row_count: int
    deduplicated_row_count: int
    duplicate_row_count: int
    missing_values_by_col: dict[str, int]
    original_sentiment_counts: dict[str, int]
    dedup_sentiment_counts: dict[str, int]
    dataset_location_label: str


def resolve_dataset_path() -> Path:
    """Locate IMDB Dataset.csv without mutating the source file or leaking OS paths."""
    for candidate in DATASET_CANDIDATE_PATHS:
        if candidate.is_file():
            return candidate
    raise DatasetNotFoundError(
        "IMDB Dataset.csv was not found in data/, the project root, or .ipynb_checkpoints/."
    )


def load_imdb_dataset() -> DatasetBundle:
    """Load and audit the IMDB dataset in memory without modifying the source CSV."""
    dataset_path = resolve_dataset_path()
    df_raw = pd.read_csv(dataset_path)

    expected_cols = {"review", "sentiment"}
    if not expected_cols.issubset(df_raw.columns):
        raise ValueError("IMDB dataset CSV must contain 'review' and 'sentiment' columns.")

    original_row_count = int(len(df_raw))
    missing_counts = {str(col): int(val) for col, val in df_raw.isnull().sum().items()}
    duplicate_row_count = int(df_raw.duplicated().sum())
    original_sentiment_counts = {
        str(k): int(v) for k, v in df_raw["sentiment"].value_counts().items()
    }

    dedup_df = df_raw.drop_duplicates().reset_index(drop=True)
    dedup_sentiment_counts = {
        str(k): int(v) for k, v in dedup_df["sentiment"].value_counts().items()
    }

    # Add non-destructive length analytics columns in memory for visualization
    dedup_df["char_length"] = dedup_df["review"].astype(str).str.len()
    dedup_df["word_count"] = dedup_df["review"].astype(str).str.split().str.len()

    try:
        rel_label = str(dataset_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel_label = dataset_path.name

    return DatasetBundle(
        dedup_df=dedup_df,
        original_row_count=original_row_count,
        deduplicated_row_count=int(len(dedup_df)),
        duplicate_row_count=duplicate_row_count,
        missing_values_by_col=missing_counts,
        original_sentiment_counts=original_sentiment_counts,
        dedup_sentiment_counts=dedup_sentiment_counts,
        dataset_location_label=rel_label,
    )


def validate_uploaded_csv(
    uploaded_file: Any,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and parse an uploaded CSV file safely."""
    if uploaded_file is None:
        raise CSVUploadError("No CSV file was provided.")

    file_name = str(getattr(uploaded_file, "name", "uploaded.csv"))
    if not file_name.lower().endswith(".csv"):
        raise CSVUploadError("Unsupported file format. Please upload a valid .csv file.")

    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise CSVUploadError("The uploaded CSV file is empty (0 bytes).")

    if len(raw_bytes) > max_size_bytes:
        raise CSVUploadError(
            f"Uploaded file exceeds the {MAX_UPLOAD_SIZE_MB} MB limit "
            f"({len(raw_bytes) / (1024 * 1024):.2f} MB received)."
        )

    df_uploaded: pd.DataFrame | None = None
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df_uploaded = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise CSVUploadError("The uploaded CSV contains no readable records or headers.") from exc
        except pd.errors.ParserError as exc:
            raise CSVUploadError("Malformed CSV file: unable to parse rows and delimiters cleanly.") from exc
        except Exception as exc:
            raise CSVUploadError("Unable to parse the uploaded CSV file.") from exc

    if df_uploaded is None:
        raise CSVUploadError("Unable to decode CSV file using UTF-8 or Latin-1 encoding.") from last_error

    if df_uploaded.empty or len(df_uploaded.columns) == 0:
        raise CSVUploadError("The uploaded CSV contains headers but zero data rows.")

    metadata = {
        "filename": Path(file_name).name,
        "size_kb": len(raw_bytes) / 1024.0,
        "row_count": int(len(df_uploaded)),
        "column_count": int(len(df_uploaded.columns)),
        "columns": [str(c) for c in df_uploaded.columns],
    }
    return df_uploaded, metadata


def _sanitize_cell_for_csv(value: Any) -> Any:
    """Neutralize spreadsheet formula injection on string cells before export."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_csv_for_export(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes with formula-injection neutralization."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].map(_sanitize_cell_for_csv)
    return safe_df.to_csv(index=False).encode("utf-8-sig")


def build_sample_batch_csv() -> bytes:
    """Return a clean sample CSV payload for testing Batch Sentiment Analysis."""
    sample_rows = [
        {
            "review": (
                "An extraordinary cinematic achievement with nuanced performances, "
                "inventive cinematography, and an emotionally resonant screenplay."
            ),
            "actual_sentiment": "positive",
        },
        {
            "review": (
                "The pacing dragged endlessly, the dialogue felt wooden, and none of the "
                "characters showed credible motivation from start to finish."
            ),
            "actual_sentiment": "negative",
        },
        {
            "review": (
                "Sharp editing, memorable score, and charismatic leads turn a familiar "
                "premise into one of the most entertaining films of the year."
            ),
            "actual_sentiment": "positive",
        },
        {
            "review": (
                "Predictable plot twists, muddy visual effects, and a completely "
                "uninspired finale make this sequel easy to skip."
            ),
            "actual_sentiment": "negative",
        },
        {
            "review": (
                "A quietly devastating character study elevated by subtle direction "
                "and remarkably naturalistic acting."
            ),
            "actual_sentiment": "positive",
        },
        {
            "review": (
                "Overstuffed with clichés and loud filler scenes that fail to disguise "
                "how thin the underlying story actually is."
            ),
            "actual_sentiment": "negative",
        },
    ]
    return sanitize_csv_for_export(pd.DataFrame(sample_rows))
