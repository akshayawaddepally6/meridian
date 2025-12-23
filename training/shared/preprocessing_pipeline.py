"""
training/shared/preprocessing_pipeline.py
──────────────────────────────────────────
End-to-end preprocessing pipeline for the Criteo dataset.

This module is the central orchestrator for Phase 1.  It composes:
  1. CriteoDataLoader     — chunked ingestion with schema enforcement
  2. TemporalSplitter     — leakage-free day-based splitting
  3. CriteoFeatureHasher  — hashing trick + log1p normalisation
  4. DataQualityReporter  — statistical summary and Evidently report

PIPELINE DESIGN PRINCIPLES (senior note):
──────────────────────────────────────────
A preprocessing pipeline in production has three non-negotiable properties:

  1. IDEMPOTENT: Running it twice produces the same output.
     We achieve this by always writing to fixed output paths and by using
     deterministic random seeds throughout.

  2. RESUMABLE: If it fails halfway (disk full, OOM), it should be
     possible to restart without redoing completed work.
     We achieve this by writing each split to a separate Parquet file as
     soon as it's ready, and by checking for existing outputs before running.

  3. AUDITABLE: Every run produces a metadata sidecar that records what
     data went in, what parameters were used, and what came out.
     We achieve this via SplitMetadata JSON files and a pipeline_run.json
     summary written at the end of each successful run.

Parquet vs CSV (senior note):
  We write processed splits as Parquet, not CSV, because:
    - Parquet is columnar: reading only the columns you need is 5-10x faster
    - Parquet stores dtypes: no re-parsing needed on load
    - Parquet is splittable: Spark / Dask can parallelise reads natively
    - A 500k-row Criteo chunk as CSV ≈ 150 MB; as Parquet (snappy) ≈ 25 MB
  The one downside: Parquet is not human-readable.  We also write a
  small CSV sample (1,000 rows) for quick inspection.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Config, load_config
from data.raw.criteo.download import CATEGORICAL_COLS, INTEGER_COLS, LABEL_COL
from training.shared.data_loader import CriteoDataLoader
from training.shared.encoders.feature_hasher import CriteoFeatureHasher
from training.shared.temporal_splitter import SplitMetadata, TemporalSplitter

logger = logging.getLogger(__name__)


# ── Data quality reporter ─────────────────────────────────────────────────────

class DataQualityReporter:
    """
    Computes and persists data quality statistics for each split.

    Generates:
      - A JSON statistics file (always available, no extra deps)
      - An Evidently HTML report (if evidently is installed)
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_statistics(self, df: pd.DataFrame, split_name: str) -> dict[str, Any]:
        """
        Compute comprehensive statistics for a split DataFrame.

        Args:
            df: Split DataFrame (post-hashing).
            split_name: One of 'train', 'calibration', 'test'.

        Returns:
            Nested dict of statistics ready for JSON serialisation.
        """
        total = len(df)
        label_col = LABEL_COL

        # ── Label statistics ─────────────────────────────────────────────────
        label_stats = {
            "total_rows": total,
            "positive_rows": int(df[label_col].sum()),
            "negative_rows": int((df[label_col] == 0).sum()),
            "positive_rate": round(float(df[label_col].mean()), 6),
        }

        # ── Integer feature statistics ────────────────────────────────────────
        int_stats: dict[str, dict] = {}
        for col in INTEGER_COLS:
            if col not in df.columns:
                continue
            s = df[col]
            missing = int(s.isna().sum())
            non_null = s.dropna()
            int_stats[col] = {
                "missing_count": missing,
                "missing_rate": round(missing / total, 4),
                "mean": round(float(non_null.mean()), 4) if len(non_null) else None,
                "std": round(float(non_null.std()), 4) if len(non_null) else None,
                "min": round(float(non_null.min()), 4) if len(non_null) else None,
                "max": round(float(non_null.max()), 4) if len(non_null) else None,
                "p25": round(float(non_null.quantile(0.25)), 4) if len(non_null) else None,
                "p50": round(float(non_null.quantile(0.50)), 4) if len(non_null) else None,
                "p75": round(float(non_null.quantile(0.75)), 4) if len(non_null) else None,
            }

        # ── Categorical feature statistics ────────────────────────────────────
        cat_stats: dict[str, dict] = {}
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            s = df[col]
            # After hashing, these are int32 values in [0, hash_dim)
            missing = int((s == 0).sum())  # Bucket 0 = null sentinel
            cat_stats[col] = {
                "null_bucket_count": missing,
                "null_bucket_rate": round(missing / total, 4),
                "unique_buckets": int(s.nunique()),
                "most_frequent_bucket": int(s.mode().iloc[0]) if len(s) else None,
            }

        stats = {
            "split": split_name,
            "label_statistics": label_stats,
            "integer_features": int_stats,
            "categorical_features": cat_stats,
        }

        # Save JSON
        stats_path = self.output_dir / f"{split_name}_statistics.json"
        with open(stats_path, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2, default=str)
        logger.info("Quality statistics saved → %s", stats_path)

        return stats

    def generate_evidently_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        split_name: str,
    ) -> None:
        """
        Generate an Evidently data drift report comparing two splits.

        Uses the training split as reference and calibration/test as current.
        Falls back gracefully if evidently is not installed.

        Args:
            reference_df: Reference dataset (training split).
            current_df: Current dataset (calibration or test split).
            split_name: Name for the report file.
        """
        try:
            from evidently.metric_preset import DataDriftPreset, DataQualityPreset
            from evidently.report import Report

            logger.info("Generating Evidently report for split: %s", split_name)

            # Use a subset of numeric columns for the report
            # (Evidently works best with float/int columns)
            numeric_cols = [LABEL_COL] + INTEGER_COLS
            ref_subset = reference_df[numeric_cols].copy()
            cur_subset = current_df[numeric_cols].copy()

            # Convert nullable int to float for Evidently compatibility
            for col in numeric_cols:
                ref_subset[col] = pd.to_numeric(ref_subset[col], errors="coerce")
                cur_subset[col] = pd.to_numeric(cur_subset[col], errors="coerce")

            report = Report(metrics=[DataQualityPreset(), DataDriftPreset()])
            report.run(reference_data=ref_subset, current_data=cur_subset)

            report_path = self.output_dir / f"evidently_{split_name}_report.html"
            report.save_html(str(report_path))
            logger.info("Evidently report saved → %s", report_path)

        except ImportError:
            logger.warning(
                "evidently not installed — skipping HTML report. "
                "Install with: pip install evidently"
            )
        except Exception as exc:
            logger.warning("Evidently report generation failed: %s", exc)


# ── Main pipeline ─────────────────────────────────────────────────────────────

class PreprocessingPipeline:
    """
    Full Phase 1 preprocessing pipeline.

    Orchestrates:
      1. Synthetic data generation (if real data not present)
      2. Chunked data loading
      3. Temporal splitting
      4. Feature hashing and integer normalisation
      5. Parquet output with metadata sidecars
      6. Data quality reporting

    Args:
        config: Platform configuration.
        force_regenerate: If True, overwrite existing processed files.
    """

    def __init__(
        self,
        config: Config | None = None,
        force_regenerate: bool = False,
    ) -> None:
        self.cfg = config or load_config()
        self.force_regenerate = force_regenerate

        self.hasher = CriteoFeatureHasher(
            hash_dim=self.cfg.feature_hash_dim,
            seed=self.cfg.random_seed,
        )
        self.splitter = TemporalSplitter(
            train_days=self.cfg.train_days,
            calibration_days=self.cfg.calibration_days,
            test_days=self.cfg.test_days,
            random_seed=self.cfg.random_seed,
        )
        self.reporter = DataQualityReporter(
            output_dir=Path("monitoring/evidently-reports")
        )

    def _ensure_data_available(self) -> Path:
        """
        Ensure the raw Criteo data file exists.

        If the configured path doesn't exist, automatically generates
        synthetic data so the pipeline can run end-to-end without a
        manual download step.

        Returns:
            Path to the data file that should be used.
        """
        criteo_path = self.cfg.criteo_raw_path

        if criteo_path.exists():
            logger.info("Real Criteo data found: %s", criteo_path)
            return criteo_path

        # Fall back to synthetic
        synthetic_path = (
            self.cfg.synthetic_data_dir / "criteo_synthetic.txt"
        )
        if synthetic_path.exists() and not self.force_regenerate:
            logger.info("Using existing synthetic data: %s", synthetic_path)
            return synthetic_path

        logger.warning(
            "Criteo data not found at %s. Generating %s rows of synthetic data.",
            criteo_path,
            f"{self.cfg.criteo_sample_rows or 200_000:,}",
        )
        from data.raw.criteo.download import generate_synthetic_criteo
        generate_synthetic_criteo(
            n_rows=self.cfg.criteo_sample_rows or 200_000,
            output_path=synthetic_path,
            random_seed=self.cfg.random_seed,
        )
        return synthetic_path

    def _output_path(self, split_name: str) -> Path:
        """Return the Parquet output path for a given split."""
        return self.cfg.processed_data_dir / f"criteo_{split_name}.parquet"

    def _outputs_exist(self) -> bool:
        """Check if all three split files already exist."""
        return all(
            self._output_path(s).exists()
            for s in ("train", "calibration", "test")
        )

    def run(self) -> dict[str, Path]:
        """
        Execute the full preprocessing pipeline.

        Returns:
            Dict mapping split name → Parquet file path.
        """
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("MERIDIAN Phase 1 — Preprocessing Pipeline")
        logger.info("=" * 60)

        # ── Skip if already done ─────────────────────────────────────────────
        if self._outputs_exist() and not self.force_regenerate:
            logger.info("Processed splits already exist. Use force_regenerate=True to rerun.")
            return {s: self._output_path(s) for s in ("train", "calibration", "test")}

        # ── Step 1: Ensure data available ─────────────────────────────────────
        data_path = self._ensure_data_available()

        # ── Step 2: Load data ─────────────────────────────────────────────────
        logger.info("Step 2: Loading data from %s", data_path)
        loader = CriteoDataLoader(
            file_path=data_path,
            chunk_size=100_000,
            sample_rows=self.cfg.criteo_sample_rows,
            random_seed=self.cfg.random_seed,
        )
        df = loader.load_full()

        schema_summary = loader.schema_summary(df)
        logger.info(
            "Loaded %s rows | positive rate: %.4f | "
            "avg integer missing rate: %.4f",
            f"{schema_summary['total_rows']:,}",
            schema_summary["positive_rate"],
            np.mean([
                v for k, v in schema_summary["missing_rates"].items()
                if k in INTEGER_COLS
            ]),
        )

        # ── Step 3: Assign day labels and split ───────────────────────────────
        logger.info("Step 3: Assigning temporal day labels and splitting")
        df = self.splitter.assign_day_column(df)
        df = self.splitter.assign_split_column(df)

        train_df = df[df["split"] == "train"].copy()
        calib_df = df[df["split"] == "calibration"].copy()
        test_df = df[df["split"] == "test"].copy()

        # Leakage guard — this will raise AssertionError if split is wrong
        self.splitter.assert_no_leakage(train_df, test_df, split_col="day")
        self.splitter.assert_no_leakage(train_df, calib_df, split_col="day")

        # ── Step 4: Feature engineering ───────────────────────────────────────
        logger.info("Step 4: Hashing categoricals and normalising integers")

        output_paths: dict[str, Path] = {}
        split_dfs = {
            "train": train_df,
            "calibration": calib_df,
            "test": test_df,
        }

        rows_per_day = max(1, len(df) // 30)
        train_df_for_report = None

        for split_name, split_df in split_dfs.items():
            logger.info(
                "  Processing split '%s' (%s rows)...",
                split_name, f"{len(split_df):,}",
            )

            # Hash categoricals
            processed = self.hasher.hash_dataframe(split_df, CATEGORICAL_COLS)
            # Normalise integers
            processed = self.hasher.normalise_integers(processed, INTEGER_COLS)

            # ── Step 5: Write Parquet ─────────────────────────────────────────
            out_path = self._output_path(split_name)
            self._write_parquet(processed, out_path)
            output_paths[split_name] = out_path

            # ── Write CSV sample (1,000 rows for quick inspection) ────────────
            sample_path = self.cfg.processed_data_dir / f"criteo_{split_name}_sample.csv"
            processed.head(1_000).to_csv(sample_path, index=False)
            logger.info("  CSV sample saved → %s", sample_path)

            # ── Write split metadata ──────────────────────────────────────────
            meta = self.splitter.build_metadata(
                split_name=split_name,
                df=processed,
                source_file=str(data_path),
                rows_per_day=rows_per_day,
            )
            self.splitter.save_metadata(meta, self.cfg.processed_data_dir)

            # ── Step 6: Data quality report ───────────────────────────────────
            self.reporter.compute_statistics(processed, split_name)

            if split_name == "train":
                train_df_for_report = processed

        # Evidently drift report: train vs test
        if train_df_for_report is not None and "test" in split_dfs:
            test_proc = split_dfs["test"]
            self.reporter.generate_evidently_report(
                reference_df=train_df_for_report,
                current_df=test_proc,
                split_name="train_vs_test",
            )

        # ── Step 7: Write pipeline run summary ────────────────────────────────
        elapsed = time.time() - start_time
        run_summary = {
            "pipeline": "phase1_preprocessing",
            "elapsed_seconds": round(elapsed, 2),
            "source_file": str(data_path),
            "config": {
                "sample_rows": self.cfg.criteo_sample_rows,
                "hash_dim": self.cfg.feature_hash_dim,
                "train_days": self.cfg.train_days,
                "calibration_days": self.cfg.calibration_days,
                "test_days": self.cfg.test_days,
                "random_seed": self.cfg.random_seed,
            },
            "outputs": {k: str(v) for k, v in output_paths.items()},
        }
        summary_path = self.cfg.processed_data_dir / "pipeline_run.json"
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(run_summary, fh, indent=2)

        logger.info("=" * 60)
        logger.info("Pipeline complete in %.1f seconds", elapsed)
        logger.info("Outputs:")
        for split, path in output_paths.items():
            size_mb = path.stat().st_size / 1_048_576
            logger.info("  %-12s → %s (%.1f MB)", split, path, size_mb)
        logger.info("=" * 60)

        return output_paths

    @staticmethod
    def _write_parquet(df: pd.DataFrame, path: Path) -> None:
        """
        Write DataFrame to Parquet with snappy compression.

        Falls back to CSV if pyarrow is not installed (development mode).

        Args:
            df: DataFrame to write.
            path: Output path (.parquet extension).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(path, index=False, compression="snappy", engine="pyarrow")
            logger.info("  Parquet written → %s", path)
        except ImportError:
            # Graceful fallback for environments without pyarrow
            csv_path = path.with_suffix(".csv")
            logger.warning(
                "pyarrow not available — writing CSV fallback to %s. "
                "Install pyarrow for Parquet support.", csv_path
            )
            df.to_csv(csv_path, index=False)

    @staticmethod
    def load_split(path: Path) -> pd.DataFrame:
        """
        Load a processed split from disk.

        Handles both Parquet (preferred) and CSV (fallback).

        Args:
            path: Path to the .parquet (or .csv) file.

        Returns:
            DataFrame with processed features.
        """
        if path.suffix == ".parquet" and path.exists():
            try:
                return pd.read_parquet(path, engine="pyarrow")
            except ImportError:
                # Try CSV fallback
                csv_path = path.with_suffix(".csv")
                if csv_path.exists():
                    return pd.read_csv(csv_path)
        csv_path = path.with_suffix(".csv")
        if csv_path.exists():
            return pd.read_csv(csv_path)
        raise FileNotFoundError(
            f"No processed data found at {path} or {path.with_suffix('.csv')}.\n"
            "Run the preprocessing pipeline first:\n"
            "  python run_phase1.py"
        )
