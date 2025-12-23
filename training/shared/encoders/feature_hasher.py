"""
training/shared/encoders/feature_hasher.py
───────────────────────────────────────────
Feature hashing (the "hashing trick") for high-cardinality categoricals.

WHY FEATURE HASHING (senior note):
────────────────────────────────────
In RTB, categorical features like `publisher_id`, `ad_category`, and
`user_segment` can have millions of unique values.  One-hot encoding them
would produce sparse matrices wider than available RAM.  Two alternatives:

  Option A — Embedding lookup (neural approach):
    Build a vocabulary → integer mapping, then learn dense embeddings.
    Requires knowing the vocabulary at training time.  New unseen values
    (new publishers, new ad formats) need special handling ("unknown" token)
    or periodic vocabulary rebuilds.

  Option B — Feature hashing (our choice for Phase 1):
    Apply a hash function to the raw string value, modulo a fixed dimension D.
    No vocabulary required.  New values are handled automatically.
    Collisions (different strings → same bucket) are a controlled tradeoff:
    with D=100,000, collision probability for random pairs is 1/100,000.
    This is acceptable for tree models where the feature is just one of many.

  We use hashing in Phase 1 because:
    1. It works without a pre-built vocabulary (no two-pass over data required)
    2. LightGBM handles the resulting integer indices natively
    3. It mirrors what production ad systems actually do at scale
    4. Phase 4 (CTR model) will add learned embeddings on top

Hash function choice:
  We use Python's built-in `hash()` with a fixed seed (PYTHONHASHSEED) for
  development, but switch to MurmurHash3 (via mmh3) for production because:
    - Python's hash() is randomised per process start since Python 3.3
    - MurmurHash3 is deterministic, fast, and has excellent distribution
  We include a fallback to SHA-256 if mmh3 is not installed.
"""

from __future__ import annotations

import hashlib
import logging
import struct
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Hash backend ──────────────────────────────────────────────────────────────

def _make_hash_fn(seed: int = 42) -> Callable[[str], int]:
    """
    Return the best available hash function.

    Tries mmh3 first (fast, production-grade), falls back to SHA-256.
    Both are deterministic and seed-stable.

    Args:
        seed: Hash seed for mmh3.

    Returns:
        A callable that maps a string to a non-negative integer.
    """
    try:
        import mmh3

        def _mmh3_hash(value: str) -> int:
            return abs(mmh3.hash(value, seed=seed, signed=False))

        logger.debug("Using MurmurHash3 backend (mmh3).")
        return _mmh3_hash

    except ImportError:
        logger.debug("mmh3 not available; falling back to SHA-256 hash backend.")

        def _sha256_hash(value: str) -> int:
            digest = hashlib.sha256(value.encode("utf-8")).digest()
            # Take the first 8 bytes and interpret as an unsigned 64-bit int
            return struct.unpack(">Q", digest[:8])[0]

        return _sha256_hash


# ── Feature hasher ────────────────────────────────────────────────────────────

class CriteoFeatureHasher:
    """
    Hash-based encoder for Criteo categorical features.

    Transforms raw hex-string categorical columns into integer bucket indices
    in [0, hash_dim).  Integer features are normalised separately.

    Args:
        hash_dim: Number of buckets.  Higher = fewer collisions, more RAM.
                  100,000 is a practical default for tree-based models.
        seed: Hash seed for reproducibility.
        null_bucket: Which bucket index to use for missing categoricals.
                     Conventionally 0 (reserved as the "null" bucket).
    """

    def __init__(
        self,
        hash_dim: int = 100_000,
        seed: int = 42,
        null_bucket: int = 0,
    ) -> None:
        self.hash_dim = hash_dim
        self.seed = seed
        self.null_bucket = null_bucket
        self._hash_fn = _make_hash_fn(seed)
        logger.info(
            "CriteoFeatureHasher: hash_dim=%d, seed=%d", hash_dim, seed
        )

    def hash_value(self, value: str | None) -> int:
        """
        Hash a single string value to a bucket index.

        Args:
            value: Raw categorical value (e.g. '0a1b2c3d').  None → null_bucket.

        Returns:
            Integer in [0, hash_dim).
        """
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return self.null_bucket
        if not isinstance(value, str) or value.strip() == "":
            return self.null_bucket
        return self._hash_fn(value) % self.hash_dim

    def hash_series(self, series: pd.Series) -> pd.Series:
        """
        Vectorised hashing of a pandas Series.

        NaN/None/empty-string values are mapped to `null_bucket`.

        Args:
            series: Categorical feature column (object dtype).

        Returns:
            int32 Series with values in [0, hash_dim).
        """
        # Replace NaN with a sentinel so we can apply vectorised map
        filled = series.fillna("__NULL__")
        hashed = filled.map(
            lambda v: self.null_bucket if v == "__NULL__" else self._hash_fn(v) % self.hash_dim
        )
        return hashed.astype("int32")

    def hash_dataframe(
        self,
        df: pd.DataFrame,
        categorical_cols: list[str],
    ) -> pd.DataFrame:
        """
        Hash all categorical columns in a DataFrame in-place (returns copy).

        Each column `Ci` is replaced with its hashed integer index.
        Column names are preserved so downstream code doesn't need to change.

        Args:
            df: Input DataFrame.
            categorical_cols: List of column names to hash.

        Returns:
            New DataFrame with categorical columns replaced by int32 indices.
        """
        df = df.copy()
        for col in categorical_cols:
            if col not in df.columns:
                logger.warning("Column '%s' not found in DataFrame — skipping.", col)
                continue
            df[col] = self.hash_series(df[col])
            logger.debug("Hashed column '%s'", col)
        return df

    @staticmethod
    def normalise_integers(
        df: pd.DataFrame,
        integer_cols: list[str],
        clip_value: float = 1e6,
    ) -> pd.DataFrame:
        """
        Normalise integer features with log1p transform after clipping.

        Why log1p:
          Integer features in Criteo (counts, durations) are heavily
          right-skewed — a small fraction of values are orders of magnitude
          larger than the median.  Log1p compresses the range, reducing the
          influence of outliers and helping tree models find clean split points.

          log1p(0) = 0, so zero values are preserved exactly.
          Negative values are clipped to 0 (counts can't be negative).

        Why clip first:
          Extreme outliers (e.g. a user with 10M page views) create deep,
          narrow decision tree branches that generalise poorly.  Clipping
          at 1e6 before log-transforming prevents this.

        Args:
            df: Input DataFrame.
            integer_cols: Columns to normalise.
            clip_value: Maximum value before log1p (outlier guard).

        Returns:
            DataFrame with integer columns normalised to float32.
        """
        df = df.copy()
        for col in integer_cols:
            if col not in df.columns:
                logger.warning("Integer column '%s' not found — skipping.", col)
                continue
            # Fill NaN with 0 (missing count = no observed activity)
            filled = df[col].fillna(0.0).clip(lower=0.0, upper=clip_value)
            df[col] = np.log1p(filled).astype("float32")
        return df
