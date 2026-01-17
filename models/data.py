"""
models/data.py
───────────────
Loads Phase 2 engineered datasets and returns clean X, y arrays for training.

This is intentionally thin. It does one job: take a CSV/Parquet path,
return (X, y) with the right feature columns in the right order.

Why a separate module:
  Both the training pipeline and the Streamlit demo need to load model-ready
  data. Centralising here means one fix propagates everywhere.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from features.definitions import LABEL_COL, MODEL_FEATURES

logger = logging.getLogger(__name__)


def load_split(path: Path) -> pd.DataFrame:
    """Load a Phase 2 engineered split from Parquet or CSV."""
    path = Path(path)
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            pass
    csv = path.with_suffix(".csv") if path.suffix == ".parquet" else path
    if not csv.exists():
        # Try the other extension
        csv = path.with_suffix(".csv")
    if not csv.exists():
        raise FileNotFoundError(
            f"No engineered data at {path} or {csv}.\n"
            "Run Phase 2 first: python run_phase2.py"
        )
    return pd.read_csv(csv)


def to_X_y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix X and label vector y from an engineered DataFrame.

    Features are selected in the exact order defined in features/definitions.py.
    This order must match at training AND inference time — the model doesn't
    know column names, only column positions.

    Args:
        df: Engineered DataFrame from Phase 2.

    Returns:
        X: float32 array of shape (n_rows, n_features)
        y: int8 array of shape (n_rows,)
    """
    present = [f for f in MODEL_FEATURES if f in df.columns]
    missing = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing:
        logger.warning("Missing %d features (will be zero-filled): %s", len(missing), missing[:5])
        for col in missing:
            df = df.copy()
            df[col] = 0.0

    X = df[MODEL_FEATURES].values.astype("float32")
    y = df[LABEL_COL].values.astype("int8")

    # Replace any remaining NaN/Inf with 0 — clean input is non-negotiable
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    logger.debug("X shape: %s | y positive rate: %.4f", X.shape, y.mean())
    return X, y


def get_feature_names() -> list[str]:
    """Return the ordered feature list (same order as columns in X)."""
    return list(MODEL_FEATURES)
