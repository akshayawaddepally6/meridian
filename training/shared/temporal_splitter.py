"""
training/shared/temporal_splitter.py
──────────────────────────────────────
Temporal train / calibration / test splitting.

WHY THIS MODULE EXISTS (senior note — read this carefully):
────────────────────────────────────────────────────────────
The most common and most damaging mistake in ad ML is using RANDOM splits
for train/test.  Here is why it is wrong:

  Imagine you have 30 days of auction data.  User Alice clicks an ad on
  day 15.  If you random-split, Alice's day-15 impression might land in
  the training set while her day-10 impression (which has correlated
  behavioural features) lands in the test set.  Your model "sees the future"
  of Alice during training because her behavioural features on day 10 reflect
  events that — in real deployment — haven't happened yet.

  This produces TEST AUC THAT IS 5-15 POINTS HIGHER than what you will
  actually see in production.  You ship the model, it performs badly, and
  you spend two weeks debugging before realising the split was wrong.

The correct approach:
  • Training data   = days 1–21   (model learns from historical patterns)
  • Calibration data = days 22–25  (calibrator is fit on held-out data)
  • Test data        = days 26–30  (final evaluation; touch this LAST)

Criteo specifics:
  The real Criteo file has no timestamps.  We reconstruct a synthetic
  "day" column by dividing rows into equal-sized day buckets based on their
  row index.  This is the standard approach in published Criteo benchmarks.
  We document this assumption explicitly in the split metadata.

  Total rows in full dataset: ~45.84M
  Rows per synthetic day:     ~45.84M / 30 ≈ 1.53M
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Split = Literal["train", "calibration", "test"]

TOTAL_SYNTHETIC_DAYS: int = 30


# ── Split metadata ────────────────────────────────────────────────────────────

@dataclass
class SplitMetadata:
    """
    Metadata record written alongside each split file.

    Storing metadata with data files is a production discipline.  When you
    come back to a model six months later, you need to know exactly which
    rows went into training.  A JSON sidecar next to each Parquet file
    gives you that traceability without opening the (potentially huge) file.
    """
    split_name: Split
    total_rows: int
    positive_rows: int
    negative_rows: int
    positive_rate: float
    day_range: tuple[int, int]           # (first_day, last_day) inclusive
    total_days: int
    rows_per_day: int
    synthetic_days: bool                  # True = row-position proxy; False = real ts
    source_file: str
    random_seed: int


# ── Splitter ──────────────────────────────────────────────────────────────────

class TemporalSplitter:
    """
    Assigns a synthetic day label to each row and splits into
    train / calibration / test by day boundary.

    Args:
        total_days: Total number of day buckets (default 30).
        train_days: Days in training split (default 21).
        calibration_days: Days in calibration split (default 4).
        test_days: Days in test split (default 5).
        random_seed: Used only for any future stochastic extensions.

    The three splits must sum to `total_days`.
    """

    def __init__(
        self,
        total_days: int = TOTAL_SYNTHETIC_DAYS,
        train_days: int = 21,
        calibration_days: int = 4,
        test_days: int = 5,
        random_seed: int = 42,
    ) -> None:
        if train_days + calibration_days + test_days != total_days:
            raise ValueError(
                f"train_days ({train_days}) + calibration_days ({calibration_days}) "
                f"+ test_days ({test_days}) must equal total_days ({total_days})."
            )
        self.total_days = total_days
        self.train_days = train_days
        self.calibration_days = calibration_days
        self.test_days = test_days
        self.random_seed = random_seed

        # Day boundaries (1-indexed)
        self.train_end: int = train_days
        self.calibration_end: int = train_days + calibration_days
        self.test_end: int = total_days

        logger.info(
            "TemporalSplitter: train=days 1-%d | calibration=days %d-%d | "
            "test=days %d-%d",
            self.train_end,
            self.train_end + 1, self.calibration_end,
            self.calibration_end + 1, self.test_end,
        )

    def assign_day_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a synthetic `day` column (1-indexed) based on row position.

        Row position is a reliable proxy for time in Criteo because the
        file is sorted chronologically.  We divide the total row count
        into `total_days` equal buckets.

        Args:
            df: DataFrame with a RangeIndex or any integer index.

        Returns:
            DataFrame with new `day` column (int8).
        """
        n = len(df)
        rows_per_day = max(1, n // self.total_days)

        # np.arange gives us row positions; integer division maps to day buckets
        day_labels = (np.arange(n) // rows_per_day + 1).clip(1, self.total_days)
        df = df.copy()
        df["day"] = day_labels.astype("int8")
        return df

    def assign_split_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a `split` column ('train' | 'calibration' | 'test') based on `day`.

        Requires `day` column to be present (call `assign_day_column` first).

        Args:
            df: DataFrame with `day` column.

        Returns:
            DataFrame with new `split` column (category dtype — saves RAM).
        """
        if "day" not in df.columns:
            raise ValueError("Call assign_day_column() before assign_split_column().")

        conditions = [
            df["day"] <= self.train_end,
            (df["day"] > self.train_end) & (df["day"] <= self.calibration_end),
            df["day"] > self.calibration_end,
        ]
        choices = ["train", "calibration", "test"]
        df = df.copy()
        split_values = np.select(conditions, choices, default="unknown")
        df["split"] = pd.Categorical(
            split_values,
            categories=choices,
            ordered=True,
        )
        return df

    def split(self, df: pd.DataFrame) -> dict[Split, pd.DataFrame]:
        """
        Apply day assignment and split a DataFrame into three named DataFrames.

        Args:
            df: Full dataset (any size, must fit in RAM for this method).

        Returns:
            Dict with keys 'train', 'calibration', 'test'.
        """
        df = self.assign_day_column(df)
        df = self.assign_split_column(df)

        splits: dict[Split, pd.DataFrame] = {
            "train": df[df["split"] == "train"].copy(),
            "calibration": df[df["split"] == "calibration"].copy(),
            "test": df[df["split"] == "test"].copy(),
        }

        for name, sdf in splits.items():
            pos_rate = sdf["label"].mean() if len(sdf) else 0.0
            logger.info(
                "Split %-12s | rows: %8s | positive rate: %.4f",
                name, f"{len(sdf):,}", pos_rate,
            )

        return splits

    def build_metadata(
        self,
        split_name: Split,
        df: pd.DataFrame,
        source_file: str,
        rows_per_day: int,
    ) -> SplitMetadata:
        """
        Build a SplitMetadata record for a given split DataFrame.

        Args:
            split_name: One of 'train', 'calibration', 'test'.
            df: The split DataFrame (must have 'label' and 'day' columns).
            source_file: String path to the source data file.
            rows_per_day: Approximate rows per synthetic day bucket.

        Returns:
            SplitMetadata dataclass.
        """
        total = len(df)
        pos = int(df["label"].sum())
        day_min = int(df["day"].min()) if total > 0 else 0
        day_max = int(df["day"].max()) if total > 0 else 0

        return SplitMetadata(
            split_name=split_name,
            total_rows=total,
            positive_rows=pos,
            negative_rows=total - pos,
            positive_rate=round(pos / total, 6) if total > 0 else 0.0,
            day_range=(day_min, day_max),
            total_days=self.total_days,
            rows_per_day=rows_per_day,
            synthetic_days=True,
            source_file=source_file,
            random_seed=self.random_seed,
        )

    @staticmethod
    def save_metadata(metadata: SplitMetadata, output_dir: Path) -> None:
        """
        Persist split metadata as a JSON sidecar file.

        Args:
            metadata: SplitMetadata instance.
            output_dir: Directory where the corresponding data file lives.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        meta_path = output_dir / f"{metadata.split_name}_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(asdict(metadata), fh, indent=2, default=str)
        logger.info("Metadata saved → %s", meta_path)

    @staticmethod
    def assert_no_leakage(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        split_col: str = "day",
    ) -> None:
        """
        Assert that train and test splits have no overlapping day buckets.

        This is your automated guard against data leakage.  Call it in tests
        and at the end of any preprocessing pipeline.

        Args:
            train_df: Training split DataFrame.
            test_df: Test (or calibration) split DataFrame.
            split_col: Column name holding day/time labels.

        Raises:
            AssertionError: If any day appears in both splits.
        """
        train_days = set(train_df[split_col].unique())
        test_days = set(test_df[split_col].unique())
        overlap = train_days & test_days
        assert not overlap, (
            f"DATA LEAKAGE DETECTED: {len(overlap)} day(s) appear in both "
            f"train and test splits: {sorted(overlap)}"
        )
        logger.info("✓ No temporal leakage detected between train and test splits.")
