"""
training/shared/data_loader.py
───────────────────────────────
Scalable, chunked data loader for the Criteo Display Advertising dataset.

Design decisions (senior note):
  1. CHUNKED READING: The full Criteo file is ~11 GB.  Loading it entirely
     into memory would require ~30 GB RAM (pandas overhead).  We read in
     configurable chunks and process/write incrementally.  This makes the
     pipeline runnable on a laptop with 16 GB RAM.

  2. EARLY SCHEMA ENFORCEMENT: We cast columns to their correct dtypes
     immediately after reading each chunk, before any transformations.
     This surfaces data quality issues at the ingestion boundary — the
     cheapest place to catch them — rather than silently propagating NaNs
     or wrong types into model training.

  3. ITERATOR PATTERN: The loader exposes a generator interface
     (`iter_chunks`) so downstream consumers (feature engineering,
     validation) can be composed without holding more than one chunk
     in memory at a time.

  4. REPRODUCIBLE SAMPLING: When `sample_rows` is set, we sample
     deterministically using a fixed seed.  This means the same
     development dataset is always produced regardless of execution order.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from data.raw.criteo.download import (
    ALL_COLS,
    CATEGORICAL_COLS,
    INTEGER_COLS,
    LABEL_COL,
)

logger = logging.getLogger(__name__)

# ── Type maps ─────────────────────────────────────────────────────────────────

# We read integers as float32 so that pandas can represent NaN.
# (Python's int dtype cannot hold NaN — a frequent source of silent bugs.)
# We'll cast to nullable Int32 after filling/dropping nulls downstream.
INTEGER_DTYPE = "float32"
CATEGORICAL_DTYPE = "object"   # Kept as string; hashed in feature engineering
LABEL_DTYPE = "int8"


# ── Data loader ───────────────────────────────────────────────────────────────

class CriteoDataLoader:
    """
    Chunked, schema-enforced loader for the Criteo TSV dataset.

    Args:
        file_path: Path to train.txt (real or synthetic).
        chunk_size: Rows per chunk.  Default 100k ≈ ~150 MB RAM per chunk.
        sample_rows: If set, only load this many rows total (for dev/testing).
        random_seed: Seed for reproducible sampling.
    """

    def __init__(
        self,
        file_path: Path,
        chunk_size: int = 100_000,
        sample_rows: int | None = None,
        random_seed: int = 42,
    ) -> None:
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size
        self.sample_rows = sample_rows
        self.random_seed = random_seed
        self._validate_file()

    def _validate_file(self) -> None:
        """Assert the file exists and is non-empty before starting any work."""
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Criteo file not found: {self.file_path}\n"
                "Generate synthetic data with:\n"
                "  python -m data.raw.criteo.download --generate --rows 500000"
            )
        if self.file_path.stat().st_size == 0:
            raise ValueError(f"Criteo file is empty: {self.file_path}")
        logger.info("CriteoDataLoader initialised → %s", self.file_path)

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        """
        Yield processed DataFrame chunks from the Criteo file.

        Each chunk has:
          - Correct column names (label, I1-I13, C1-C26)
          - Integer features as float32 (NaN-compatible)
          - Categorical features as object/str
          - Label as int8

        Yields:
            pd.DataFrame with schema-enforced columns.
        """
        rows_yielded = 0
        chunk_idx = 0

        dtype_map = (
            {LABEL_COL: str}
            | {c: INTEGER_DTYPE for c in INTEGER_COLS}
            | {c: CATEGORICAL_DTYPE for c in CATEGORICAL_COLS}
        )

        reader = pd.read_csv(
            self.file_path,
            sep="\t",
            header=None,
            names=ALL_COLS,
            dtype=dtype_map,
            chunksize=self.chunk_size,
            na_values=[""],       # Empty strings → NaN
            keep_default_na=True,
        )

        for chunk in reader:
            # ── Coerce label ─────────────────────────────────────────────────
            chunk[LABEL_COL] = pd.to_numeric(
                chunk[LABEL_COL], errors="coerce"
            ).astype("Int8")  # Nullable integer

            # ── Drop rows with invalid labels ────────────────────────────────
            before = len(chunk)
            chunk = chunk.dropna(subset=[LABEL_COL])
            dropped = before - len(chunk)
            if dropped:
                logger.warning(
                    "Chunk %d: dropped %d rows with missing labels",
                    chunk_idx, dropped,
                )

            chunk[LABEL_COL] = chunk[LABEL_COL].astype("int8")

            # ── Apply sample limit ────────────────────────────────────────────
            if self.sample_rows is not None:
                remaining = self.sample_rows - rows_yielded
                if remaining <= 0:
                    logger.debug("Sample limit (%s) reached.", self.sample_rows)
                    return
                chunk = chunk.iloc[:remaining]

            rows_yielded += len(chunk)
            chunk_idx += 1

            logger.debug(
                "Chunk %d: %d rows | total so far: %s",
                chunk_idx, len(chunk), f"{rows_yielded:,}",
            )
            yield chunk

    def load_full(self) -> pd.DataFrame:
        """
        Load the entire dataset (up to `sample_rows`) into a single DataFrame.

        Senior note: Only use this for datasets that fit comfortably in RAM.
        For the full 45M-row Criteo file, use `iter_chunks` instead and
        write intermediate results to Parquet.
        """
        logger.info("Loading full dataset into memory (sample_rows=%s)...",
                    self.sample_rows)
        chunks = list(self.iter_chunks())
        df = pd.concat(chunks, ignore_index=True)
        logger.info("Loaded %s rows, %d columns", f"{len(df):,}", len(df.columns))
        return df

    @staticmethod
    def schema_summary(df: pd.DataFrame) -> dict[str, object]:
        """
        Return a summary dict of schema statistics for logging / reporting.

        Args:
            df: Any DataFrame loaded by this class.

        Returns:
            Dict with row count, missing rates, positive rate, dtype map.
        """
        total = len(df)
        missing_rates = {
            col: round(df[col].isna().sum() / total, 4)
            for col in df.columns
        }
        positive_rate = float(df[LABEL_COL].mean()) if total > 0 else 0.0

        return {
            "total_rows": total,
            "positive_rate": round(positive_rate, 4),
            "missing_rates": missing_rates,
            "dtypes": {col: str(df[col].dtype) for col in df.columns},
        }
