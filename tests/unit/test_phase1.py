"""
tests/unit/test_phase1.py
──────────────────────────
Unit tests for Phase 1: Data ingestion and dataset preparation.

Testing philosophy (senior note):
  Each test has ONE assertion target.  When a test fails, you should be
  able to identify the broken component from the test name alone, without
  reading the test body.  Name tests as:
    test_<what_is_being_tested>_<expected_behaviour>

  We test the CONTRACT of each component, not its implementation.
  This means tests don't import private functions (prefixed `_`) and
  don't assert on internal state.  Tests that know too much about
  implementation become a maintenance burden when you refactor.

  We use fixtures (small synthetic DataFrames) rather than touching
  real files.  Unit tests must run in under 5 seconds total, with no
  I/O to disk unless absolutely necessary.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Fixtures ───────────────────────────────────────────────────────────────────

LABEL_COL = "label"
INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
ALL_COLS = [LABEL_COL] + INTEGER_COLS + CATEGORICAL_COLS

N_ROWS = 3_000   # Small enough for instant tests


def _make_synthetic_df(
    n_rows: int = N_ROWS,
    positive_rate: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a minimal synthetic Criteo-schema DataFrame for testing."""
    rng = np.random.default_rng(seed)
    data = {LABEL_COL: rng.binomial(1, positive_rate, size=n_rows).astype("int8")}

    for col in INTEGER_COLS:
        vals = rng.normal(5.0, 10.0, size=n_rows).clip(0)
        # Inject 5% missing
        mask = rng.random(n_rows) < 0.05
        vals = vals.astype(object)
        vals[mask] = np.nan
        data[col] = vals

    for col in CATEGORICAL_COLS:
        tokens = [f"{rng.integers(0, 1000):08x}" for _ in range(n_rows)]
        # Inject 1% missing
        mask = rng.random(n_rows) < 0.01
        tokens = [None if mask[i] else tokens[i] for i in range(n_rows)]
        data[col] = tokens

    df = pd.DataFrame(data)
    for col in INTEGER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# TemporalSplitter tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestTemporalSplitter:
    """Tests for the temporal splitting logic."""

    def setup_method(self):
        from training.shared.temporal_splitter import TemporalSplitter
        self.splitter = TemporalSplitter(
            total_days=30, train_days=21, calibration_days=4, test_days=5
        )
        self.df = _make_synthetic_df()

    def test_day_column_added(self):
        result = self.splitter.assign_day_column(self.df)
        assert "day" in result.columns

    def test_day_column_range_is_valid(self):
        result = self.splitter.assign_day_column(self.df)
        assert result["day"].min() >= 1
        assert result["day"].max() <= 30

    def test_split_column_contains_expected_values(self):
        df = self.splitter.assign_day_column(self.df)
        result = self.splitter.assign_split_column(df)
        assert set(result["split"].unique()) == {"train", "calibration", "test"}

    def test_no_rows_lost_during_split(self):
        splits = self.splitter.split(self.df)
        total_after = sum(len(v) for v in splits.values())
        assert total_after == len(self.df)

    def test_train_split_larger_than_test(self):
        splits = self.splitter.split(self.df)
        assert len(splits["train"]) > len(splits["test"])

    def test_no_temporal_leakage_between_train_and_test(self):
        splits = self.splitter.split(self.df)
        # Should not raise
        self.splitter.assert_no_leakage(
            splits["train"], splits["test"], split_col="day"
        )

    def test_no_temporal_leakage_between_train_and_calibration(self):
        splits = self.splitter.split(self.df)
        self.splitter.assert_no_leakage(
            splits["train"], splits["calibration"], split_col="day"
        )

    def test_assert_no_leakage_raises_on_overlapping_days(self):
        """Deliberately introduce overlap to confirm the guard catches it."""
        splits = self.splitter.split(self.df)
        # Corrupt: set some test rows to a training day
        corrupted_test = splits["test"].copy()
        corrupted_test["day"] = 1   # Day 1 is always in train
        with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
            self.splitter.assert_no_leakage(
                splits["train"], corrupted_test, split_col="day"
            )

    def test_invalid_day_counts_raises_value_error(self):
        from training.shared.temporal_splitter import TemporalSplitter
        with pytest.raises(ValueError, match="must equal total_days"):
            TemporalSplitter(
                total_days=30, train_days=20, calibration_days=4, test_days=5
            )

    def test_metadata_is_serialisable(self):
        splits = self.splitter.split(self.df)
        meta = self.splitter.build_metadata(
            split_name="train",
            df=splits["train"],
            source_file="test_source.txt",
            rows_per_day=100,
        )
        # Should be JSON-serialisable without errors
        json_str = json.dumps(meta.__dict__, default=str)
        parsed = json.loads(json_str)
        assert parsed["split_name"] == "train"


# ═══════════════════════════════════════════════════════════════════════════════
# CriteoFeatureHasher tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestCriteoFeatureHasher:
    """Tests for the feature hashing and integer normalisation."""

    def setup_method(self):
        from training.shared.encoders.feature_hasher import CriteoFeatureHasher
        self.hasher = CriteoFeatureHasher(hash_dim=100_000, seed=42)
        self.df = _make_synthetic_df()

    def test_hash_value_returns_integer(self):
        result = self.hasher.hash_value("abc123")
        assert isinstance(result, int)

    def test_hash_value_is_within_hash_dim(self):
        for val in ["abc", "xyz", "0a1b2c3d", "hello_world"]:
            result = self.hasher.hash_value(val)
            assert 0 <= result < 100_000, f"Hash out of range for value: {val}"

    def test_hash_value_none_returns_null_bucket(self):
        assert self.hasher.hash_value(None) == 0

    def test_hash_value_empty_string_returns_null_bucket(self):
        assert self.hasher.hash_value("") == 0

    def test_hash_value_is_deterministic(self):
        """Same input must always produce same output."""
        v1 = self.hasher.hash_value("test_token")
        v2 = self.hasher.hash_value("test_token")
        assert v1 == v2

    def test_hash_series_returns_int32(self):
        series = pd.Series(["abc", "def", None, "ghi", ""])
        result = self.hasher.hash_series(series)
        assert result.dtype == "int32"

    def test_hash_series_null_maps_to_null_bucket(self):
        series = pd.Series([None, np.nan, ""])
        result = self.hasher.hash_series(series)
        assert (result == 0).all()

    def test_hash_series_all_values_within_range(self):
        rng = np.random.default_rng(0)
        tokens = [f"{rng.integers(0, 9999):08x}" for _ in range(1_000)]
        series = pd.Series(tokens)
        result = self.hasher.hash_series(series)
        assert (result >= 0).all()
        assert (result < 100_000).all()

    def test_hash_dataframe_replaces_categorical_columns(self):
        result = self.hasher.hash_dataframe(self.df, CATEGORICAL_COLS)
        for col in CATEGORICAL_COLS:
            assert result[col].dtype == "int32", f"Column {col} not int32"

    def test_hash_dataframe_preserves_other_columns(self):
        result = self.hasher.hash_dataframe(self.df, CATEGORICAL_COLS)
        assert LABEL_COL in result.columns
        for col in INTEGER_COLS:
            assert col in result.columns

    def test_hash_dataframe_does_not_modify_input(self):
        original_dtype = self.df[CATEGORICAL_COLS[0]].dtype
        _ = self.hasher.hash_dataframe(self.df, CATEGORICAL_COLS)
        # Input DataFrame should be unchanged (returns copy)
        assert self.df[CATEGORICAL_COLS[0]].dtype == original_dtype

    def test_normalise_integers_log1p_applied(self):
        df_with_zeros = self.df.copy()
        df_with_zeros["I1"] = 0.0
        result = self.hasher.normalise_integers(df_with_zeros, ["I1"])
        # log1p(0) = 0 exactly
        assert (result["I1"] == 0.0).all()

    def test_normalise_integers_fills_nan_with_zero(self):
        df = self.df.copy()
        df["I1"] = np.nan
        result = self.hasher.normalise_integers(df, ["I1"])
        assert not result["I1"].isna().any()

    def test_normalise_integers_clips_outliers(self):
        df = self.df.copy()
        df["I1"] = 1e9   # Far above clip_value=1e6
        result = self.hasher.normalise_integers(df, ["I1"], clip_value=1e6)
        # All values should be log1p(1e6), not log1p(1e9)
        expected = np.log1p(1e6)
        assert np.allclose(result["I1"].values, expected, rtol=1e-5)

    def test_normalise_integers_output_is_float32(self):
        result = self.hasher.normalise_integers(self.df, INTEGER_COLS)
        for col in INTEGER_COLS:
            assert result[col].dtype == "float32", f"Column {col} not float32"


# ═══════════════════════════════════════════════════════════════════════════════
# Synthetic data generator tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSyntheticGenerator:
    """Tests for the Criteo synthetic data generator."""

    def test_generate_creates_file(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out = tmp_path / "synthetic.txt"
        generate_synthetic_criteo(n_rows=100, output_path=out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_generate_correct_row_count(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out = tmp_path / "synthetic.txt"
        generate_synthetic_criteo(n_rows=500, output_path=out)
        with open(out) as f:
            lines = f.readlines()
        assert len(lines) == 500

    def test_generate_correct_column_count(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out = tmp_path / "synthetic.txt"
        generate_synthetic_criteo(n_rows=50, output_path=out)
        with open(out) as f:
            first_line = f.readline().strip()
        cols = first_line.split("\t")
        assert len(cols) == 40, f"Expected 40 columns, got {len(cols)}"

    def test_generate_binary_labels(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out = tmp_path / "synthetic.txt"
        generate_synthetic_criteo(n_rows=200, output_path=out)
        labels = set()
        with open(out) as f:
            for line in f:
                labels.add(line.split("\t")[0])
        assert labels.issubset({"0", "1"})

    def test_generate_is_reproducible(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out1 = tmp_path / "s1.txt"
        out2 = tmp_path / "s2.txt"
        generate_synthetic_criteo(n_rows=100, output_path=out1, random_seed=0)
        generate_synthetic_criteo(n_rows=100, output_path=out2, random_seed=0)
        assert out1.read_text() == out2.read_text()

    def test_generate_different_seeds_produce_different_data(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        out1 = tmp_path / "s1.txt"
        out2 = tmp_path / "s2.txt"
        generate_synthetic_criteo(n_rows=100, output_path=out1, random_seed=1)
        generate_synthetic_criteo(n_rows=100, output_path=out2, random_seed=2)
        assert out1.read_text() != out2.read_text()


# ═══════════════════════════════════════════════════════════════════════════════
# AuctionSimulator tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAuctionSimulator:
    """Tests for the synthetic auction event generator."""

    def setup_method(self):
        from data.synthetic.auction_generator import AuctionSimulator
        self.sim = AuctionSimulator(random_seed=42)

    def test_generate_auction_sequence_has_required_keys(self):
        seq = self.sim.generate_auction_sequence()
        assert {"bid_request", "bid_response", "impression", "click", "conversion"}.issubset(
            seq.keys()
        )

    def test_bid_request_has_required_fields(self):
        seq = self.sim.generate_auction_sequence()
        req = seq["bid_request"]
        for field in ["auction_id", "user_id", "floor_price_cpm", "device_type"]:
            assert field in req

    def test_below_floor_bid_results_in_no_impression(self):
        from data.synthetic.auction_generator import AuctionSimulator
        # Set bid far below any reasonable floor
        sim = AuctionSimulator(our_bid_cpm=0.001, random_seed=42)
        results = [sim.generate_auction_sequence() for _ in range(50)]
        impressions = [r for r in results if r["impression"] is not None]
        # With bid=$0.001 CPM we should win essentially nothing
        assert len(impressions) == 0

    def test_click_implies_impression_exists(self):
        sequences = [self.sim.generate_auction_sequence() for _ in range(200)]
        for seq in sequences:
            if seq["click"] is not None:
                assert seq["impression"] is not None, \
                    "Click without impression — causality violated"

    def test_conversion_implies_click_exists(self):
        sequences = [self.sim.generate_auction_sequence() for _ in range(200)]
        for seq in sequences:
            if seq["conversion"] is not None:
                assert seq["click"] is not None, \
                    "Conversion without click — causality violated"

    def test_batch_generate_returns_correct_count(self):
        results = self.sim.generate_batch(n_auctions=100)
        assert len(results) == 100

    def test_batch_generate_writes_jsonl(self, tmp_path):
        out = tmp_path / "events.jsonl"
        self.sim.generate_batch(n_auctions=50, output_path=out)
        assert out.exists()
        lines = out.read_text().strip().split("\n")
        assert len(lines) == 50
        # Each line must be valid JSON
        for line in lines:
            parsed = json.loads(line)
            assert "bid_request" in parsed

    def test_streaming_simulator_stats_update(self):
        from data.synthetic.auction_generator import StreamingSimulator
        sim = StreamingSimulator(random_seed=42)
        for _ in range(20):
            stats = sim.tick()
        assert stats["total_auctions"] == 20
        assert 0 <= stats["win_rate"] <= 1
        assert 0 <= stats["ctr"] <= 1
        assert 0 <= stats["cvr"] <= 1


# ═══════════════════════════════════════════════════════════════════════════════
# CriteoDataLoader tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestCriteoDataLoader:
    """Tests for the chunked data loader."""

    def test_load_full_from_synthetic_file(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        from training.shared.data_loader import CriteoDataLoader

        synthetic = tmp_path / "train.txt"
        generate_synthetic_criteo(n_rows=1_000, output_path=synthetic)

        loader = CriteoDataLoader(
            file_path=synthetic,
            chunk_size=500,
            sample_rows=1_000,
        )
        df = loader.load_full()
        assert len(df) == 1_000

    def test_sample_rows_respected(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        from training.shared.data_loader import CriteoDataLoader

        synthetic = tmp_path / "train.txt"
        generate_synthetic_criteo(n_rows=2_000, output_path=synthetic)

        loader = CriteoDataLoader(
            file_path=synthetic,
            chunk_size=500,
            sample_rows=800,
        )
        df = loader.load_full()
        assert len(df) == 800

    def test_label_column_is_int8(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        from training.shared.data_loader import CriteoDataLoader

        synthetic = tmp_path / "train.txt"
        generate_synthetic_criteo(n_rows=500, output_path=synthetic)

        loader = CriteoDataLoader(file_path=synthetic, sample_rows=500)
        df = loader.load_full()
        assert df["label"].dtype == "int8"

    def test_missing_file_raises_file_not_found(self):
        from training.shared.data_loader import CriteoDataLoader
        with pytest.raises(FileNotFoundError):
            CriteoDataLoader(file_path=Path("/nonexistent/path/train.txt"))

    def test_schema_summary_returns_expected_keys(self, tmp_path):
        from data.raw.criteo.download import generate_synthetic_criteo
        from training.shared.data_loader import CriteoDataLoader

        synthetic = tmp_path / "train.txt"
        generate_synthetic_criteo(n_rows=500, output_path=synthetic)

        loader = CriteoDataLoader(file_path=synthetic, sample_rows=500)
        df = loader.load_full()
        summary = loader.schema_summary(df)

        assert "total_rows" in summary
        assert "positive_rate" in summary
        assert "missing_rates" in summary
        assert 0 <= summary["positive_rate"] <= 1


# ═══════════════════════════════════════════════════════════════════════════════
# Config tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestConfig:
    """Tests for the configuration system."""

    def test_load_config_returns_config_object(self):
        from config import Config, load_config
        cfg = load_config()
        assert isinstance(cfg, Config)

    def test_config_directories_created_on_init(self, tmp_path, monkeypatch):
        import os
        monkeypatch.setenv("PROCESSED_DATA_DIR", str(tmp_path / "processed"))
        monkeypatch.setenv("FEATURES_DIR", str(tmp_path / "features"))
        monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))

        from config import load_config
        cfg = load_config()
        # Directories should be auto-created
        assert cfg.processed_data_dir.exists()

    def test_random_seed_is_integer(self):
        from config import load_config
        cfg = load_config()
        assert isinstance(cfg.random_seed, int)
