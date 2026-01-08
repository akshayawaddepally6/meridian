"""
features/engineering.py
────────────────────────
Feature engineering pipeline for Meridian.

WHAT THIS DOES:
  Takes the Phase 1 processed CSVs (hashed categoricals + log1p integers)
  and adds engineered features:
    1. Contextual features  — time signals derived from synthetic day labels
    2. User proxy features  — CTR aggregates grouped by user cohort bucket (C1)
    3. Item proxy features  — CTR aggregates grouped by publisher (C2) and category (C3)
    4. Cross features       — user × category affinity

PORTFOLIO HONESTY NOTE (show this in your demo):
  In a real RTB system, user features come from a Redis feature store updated
  by a Flink streaming job in real time. Here, we compute equivalent aggregate
  statistics from the Criteo training data using pandas groupby — the *same*
  mathematical signal, implemented with the simplest possible tool.

  This is not a shortcut. This is the right tool for a portfolio project:
    ✓ Same feature semantics as production
    ✓ Fully explainable to interviewers
    ✓ No infrastructure dependencies
    ✓ Runs on any laptop in seconds

  The architecture diagram in the README shows the production version.
  This file shows the portfolio version. Both are correct in their context.

LEAKAGE PREVENTION:
  All aggregate statistics (user CTR proxy, publisher CTR proxy) are computed
  ONLY from the training split, then applied (joined) to calibration and test.
  This mirrors what happens in production: the feature store is populated from
  historical data, never from future data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from features.definitions import (
    CATEGORICAL_RAW,
    CROSS_FEATURES,
    INTEGER_RAW,
    ITEM_FEATURES,
    LABEL_COL,
    MODEL_FEATURES,
    USER_FEATURES,
)

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Computes all engineered features and produces the final model-ready dataset.

    Args:
        stats_dir: Where to save/load aggregate statistics (the "feature store").
                   These are fit on train only, then reused for calibration/test.
    """

    def __init__(self, stats_dir: Path = Path("features/store")) -> None:
        self.stats_dir = Path(stats_dir)
        self.stats_dir.mkdir(parents=True, exist_ok=True)

        # Populated by fit(), used by transform()
        self._user_stats: pd.DataFrame | None = None
        self._publisher_stats: pd.DataFrame | None = None
        self._category_stats: pd.DataFrame | None = None
        self._global_ctr: float = 0.25   # fallback for unseen buckets

    # ── Fit (training split only) ──────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame) -> "FeatureEngineer":
        """
        Compute aggregate statistics from the training split.
        This is the equivalent of 'populating the feature store'.

        IMPORTANT: Call this ONLY on training data. Never on calibration or test.

        Args:
            train_df: Training split DataFrame from Phase 1.

        Returns:
            self (for method chaining)
        """
        logger.info("Fitting feature engineer on %s training rows...", f"{len(train_df):,}")
        self._global_ctr = float(train_df[LABEL_COL].mean())

        # ── User proxy: group by C1 bucket ────────────────────────────────────
        # C1 is the lowest-cardinality categorical (1,460 unique values in Criteo)
        # We use it as a proxy for "user cohort" — users who hash to the same
        # bucket likely share demographic or behavioural properties.
        # Min-count threshold prevents noisy estimates from rare buckets.
        self._user_stats = self._compute_ctr_stats(
            train_df, group_col="C1", prefix="user",
            min_count=10,
        )

        # ── Publisher proxy: group by C2 bucket ───────────────────────────────
        self._publisher_stats = self._compute_ctr_stats(
            train_df, group_col="C2", prefix="publisher",
            min_count=5,
        )

        # ── Category proxy: group by C3 bucket ────────────────────────────────
        # C3 has very high cardinality (~10M unique) so most buckets will be
        # singleton — that's fine, they'll fall back to global CTR.
        self._category_stats = self._compute_ctr_stats(
            train_df, group_col="C3", prefix="category",
            min_count=3,
        )

        self._save_stats()
        logger.info(
            "✓ Feature stats computed: %d user buckets, %d publisher buckets, %d category buckets",
            len(self._user_stats),
            len(self._publisher_stats),
            len(self._category_stats),
        )
        return self

    def _compute_ctr_stats(
        self,
        df: pd.DataFrame,
        group_col: str,
        prefix: str,
        min_count: int = 5,
    ) -> pd.DataFrame:
        """
        Compute CTR and frequency statistics for a groupby column.

        Uses Bayesian smoothing (additive smoothing) to handle low-count buckets:
            smoothed_ctr = (clicks + α) / (impressions + α/global_ctr)
        where α = min_count acts as a prior strength.

        This prevents rare buckets from getting extreme CTR estimates (0% or 100%)
        that would mislead the model.

        Args:
            df: DataFrame with label column and group_col.
            group_col: Column to group by.
            prefix: String prefix for output column names.
            min_count: Minimum impressions for reliable CTR estimate (also prior strength).

        Returns:
            DataFrame indexed by group_col values with smoothed CTR and frequency.
        """
        agg = df.groupby(group_col)[LABEL_COL].agg(
            clicks="sum",
            impressions="count",
        ).reset_index()

        # Bayesian smoothing: blend group CTR toward global CTR for small counts
        alpha = min_count
        prior = self._global_ctr
        agg[f"{prefix}_ctr_proxy"] = (
            (agg["clicks"] + alpha * prior) /
            (agg["impressions"] + alpha)
        ).astype("float32")

        # Frequency: log1p so it's on the same scale as other features
        agg[f"{prefix}_freq_proxy"] = np.log1p(agg["impressions"]).astype("float32")

        return agg.set_index(group_col)[[f"{prefix}_ctr_proxy", f"{prefix}_freq_proxy"]]

    # ── Transform (any split) ─────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame, split_name: str = "") -> pd.DataFrame:
        """
        Apply all feature engineering to a DataFrame.

        Can be called on train, calibration, or test — uses only statistics
        computed during fit() (no leakage from the split being transformed).

        Args:
            df: Phase 1 processed DataFrame.
            split_name: Optional label for logging.

        Returns:
            DataFrame with all MODEL_FEATURES present plus label, day, split.
        """
        if self._user_stats is None:
            raise RuntimeError("Call fit() before transform().")

        label = split_name or "data"
        logger.info("Transforming %s rows (%s)...", f"{len(df):,}", label)

        out = df.copy()

        # ── 1. Contextual features ────────────────────────────────────────────
        out = self._add_contextual_features(out)

        # ── 2. User proxy features ────────────────────────────────────────────
        out = self._join_stats(out, self._user_stats, join_col="C1",
                               fallback_ctr=self._global_ctr,
                               freq_col="user_freq_proxy")
        out = out.rename(columns={
            "user_ctr_proxy": "user_click_rate_proxy",
            "user_freq_proxy": "user_freq_proxy",
        })

        # ── 3. Item proxy features ────────────────────────────────────────────
        out = self._join_stats(out, self._publisher_stats, join_col="C2",
                               fallback_ctr=self._global_ctr,
                               freq_col="publisher_freq_proxy")
        out = out.rename(columns={
            "publisher_ctr_proxy": "publisher_ctr_proxy",
        })
        out = out.drop(columns=["publisher_freq_proxy"], errors="ignore")

        out = self._join_stats(out, self._category_stats, join_col="C3",
                               fallback_ctr=self._global_ctr,
                               freq_col="category_freq_proxy")
        out = out.rename(columns={
            "category_ctr_proxy": "category_ctr_proxy",
        })
        out = out.drop(columns=["category_freq_proxy"], errors="ignore")

        # ── 4. Cross features ─────────────────────────────────────────────────
        out["user_category_affinity"] = (
            out["user_click_rate_proxy"] * out["category_ctr_proxy"]
        ).astype("float32")

        # ── Verify all expected features are present ──────────────────────────
        missing = [f for f in MODEL_FEATURES if f not in out.columns]
        if missing:
            logger.error("Missing features after engineering: %s", missing)
            raise ValueError(f"Feature engineering incomplete. Missing: {missing}")

        logger.info("✓ %s: %d features ready", label, len(MODEL_FEATURES))
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit on train_df and immediately transform it."""
        return self.fit(train_df).transform(train_df, "train")

    # ── Helper methods ────────────────────────────────────────────────────────

    @staticmethod
    def _add_contextual_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add cyclical time features from synthetic day labels.

        We use sine/cosine encoding for cyclic variables (hour, day-of-week)
        because it preserves the circular distance — hour 23 is close to hour 0,
        and Sunday is close to Monday. A linear encoding (0-23) would make the
        model think they're far apart, harming predictions for midnight traffic.

        Since Criteo has no real timestamps, we derive a synthetic hour from
        the day bucket (each day bucket gets a representative hour) and derive
        day-of-week from day mod 7. This is a portfolio approximation documented
        clearly — a real system reads these from the bid request directly.
        """
        out = df.copy()
        day = out["day"].astype(float)

        # Synthetic hour: derive from day bucket (0-29) → hour 0-23
        # In production: read directly from bid request timestamp
        synthetic_hour = (day * 24 / 30).astype(int) % 24
        out["hour_sin"] = np.sin(2 * np.pi * synthetic_hour / 24).astype("float32")
        out["hour_cos"] = np.cos(2 * np.pi * synthetic_hour / 24).astype("float32")

        # Weekend flag: day mod 7, where 5=Sat, 6=Sun
        day_of_week = (day.astype(int) % 7)
        out["is_weekend"] = (day_of_week >= 5).astype("float32")
        out["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7).astype("float32")
        out["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7).astype("float32")

        return out

    def _join_stats(
        self,
        df: pd.DataFrame,
        stats: pd.DataFrame,
        join_col: str,
        fallback_ctr: float,
        freq_col: str,
    ) -> pd.DataFrame:
        """
        Left-join pre-computed stats onto df by join_col.
        Unseen buckets (not in training stats) get the global CTR fallback.
        """
        out = df.merge(stats, left_on=join_col, right_index=True, how="left")

        # Fill unseen buckets with global CTR and zero frequency
        ctr_col = [c for c in stats.columns if "ctr" in c][0]
        out[ctr_col] = out[ctr_col].fillna(fallback_ctr).astype("float32")
        out[freq_col] = out[freq_col].fillna(0.0).astype("float32")

        return out

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_stats(self) -> None:
        """Save fit statistics to disk so they can be reloaded without refitting."""
        if self._user_stats is not None:
            self._user_stats.to_csv(self.stats_dir / "user_stats.csv")
        if self._publisher_stats is not None:
            self._publisher_stats.to_csv(self.stats_dir / "publisher_stats.csv")
        if self._category_stats is not None:
            self._category_stats.to_csv(self.stats_dir / "category_stats.csv")

        meta = {"global_ctr": self._global_ctr}
        with open(self.stats_dir / "meta.json", "w") as f:
            json.dump(meta, f)
        logger.info("Feature stats saved → %s", self.stats_dir)

    def load(self) -> "FeatureEngineer":
        """
        Load pre-computed statistics from disk.
        Call this instead of fit() when you want to transform new data
        without access to the training split.
        """
        try:
            self._user_stats = pd.read_csv(
                self.stats_dir / "user_stats.csv", index_col=0
            )
            self._publisher_stats = pd.read_csv(
                self.stats_dir / "publisher_stats.csv", index_col=0
            )
            self._category_stats = pd.read_csv(
                self.stats_dir / "category_stats.csv", index_col=0
            )
            with open(self.stats_dir / "meta.json") as f:
                meta = json.load(f)
            self._global_ctr = meta["global_ctr"]
            logger.info("✓ Feature stats loaded from %s", self.stats_dir)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Feature stats not found in {self.stats_dir}. "
                "Run the Phase 2 pipeline first: python run_phase2.py"
            )
        return self

    @staticmethod
    def get_feature_importance_labels() -> dict[str, str]:
        """
        Human-readable labels for the demo's feature importance chart.
        Maps technical feature names to display names.
        """
        labels = {}
        for i in range(1, 14):
            labels[f"I{i}"] = f"Numeric feature {i}"
        for i in range(1, 27):
            labels[f"C{i}"] = f"Category feature {i}"
        labels.update({
            "hour_sin": "Hour of day (sin)",
            "hour_cos": "Hour of day (cos)",
            "is_weekend": "Weekend flag",
            "day_of_week_sin": "Day of week (sin)",
            "day_of_week_cos": "Day of week (cos)",
            "user_click_rate_proxy": "User CTR proxy",
            "user_freq_proxy": "User frequency",
            "publisher_ctr_proxy": "Publisher CTR proxy",
            "category_ctr_proxy": "Category CTR proxy",
            "user_category_affinity": "User × Category affinity",
        })
        return labels
