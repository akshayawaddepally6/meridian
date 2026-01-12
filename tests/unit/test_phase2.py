"""
tests/unit/test_phase2.py
──────────────────────────
Unit tests for Phase 2: Feature engineering pipeline.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ── Fixtures ──────────────────────────────────────────────────────────────────

INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]


def _make_df(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    data = {"label": rng.binomial(1, 0.25, n).astype("int8")}
    for col in INTEGER_COLS:
        data[col] = rng.normal(1.5, 1.0, n).clip(0).astype("float32")
    for col in CATEGORICAL_COLS:
        # Low cardinality so groupby stats are meaningful in small test data
        data[col] = rng.integers(0, 50, n).astype("int32")
    data["day"] = (np.arange(n) // (n // 30) + 1).clip(1, 30).astype("int8")
    data["split"] = ["train"] * n
    return pd.DataFrame(data)


# ═══════════════════════════════════════════════════════════════════════════════
# definitions.py tests
# ═══════════════════════════════════════════════════════════════════════════════

def test_model_features_not_empty():
    from features.definitions import MODEL_FEATURES
    assert len(MODEL_FEATURES) > 30

def test_no_duplicate_features():
    from features.definitions import MODEL_FEATURES
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))

def test_label_col_not_in_model_features():
    from features.definitions import MODEL_FEATURES, LABEL_COL
    assert LABEL_COL not in MODEL_FEATURES

def test_get_feature_names_by_group():
    from features.definitions import get_feature_names_by_group
    user_feats = get_feature_names_by_group("user")
    assert len(user_feats) > 0
    cross_feats = get_feature_names_by_group("cross")
    assert "user_category_affinity" in cross_feats


# ═══════════════════════════════════════════════════════════════════════════════
# FeatureEngineer tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureEngineer:

    def _get_engineer(self, tmp_path):
        from features.engineering import FeatureEngineer
        return FeatureEngineer(stats_dir=tmp_path / "store")

    def test_fit_returns_self(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        result = eng.fit(df)
        assert result is eng

    def test_transform_adds_all_engineered_features(self, tmp_path):
        from features.definitions import ENGINEERED_FEATURES
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        for feat in ENGINEERED_FEATURES:
            assert feat in out.columns, f"Missing: {feat}"

    def test_transform_preserves_row_count(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df(1000)
        out = eng.fit_transform(df)
        assert len(out) == 1000

    def test_transform_preserves_label(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        assert (out["label"].values == df["label"].values).all()

    def test_no_leakage_test_uses_train_stats(self, tmp_path):
        """Test split must use stats computed from train only."""
        eng = self._get_engineer(tmp_path)
        train = _make_df(1500, seed=1)
        test = _make_df(500, seed=99)
        eng.fit(train)
        # Should work without error (uses pre-fitted stats)
        out = eng.transform(test, "test")
        assert "user_click_rate_proxy" in out.columns

    def test_unseen_bucket_gets_global_ctr_fallback(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        train = _make_df(500, seed=0)
        # Force very high C1 values (unseen in test)
        test = _make_df(100, seed=5)
        test["C1"] = 99999  # Bucket never seen in train

        eng.fit(train)
        out = eng.transform(test)
        # Should not be NaN — must use global CTR fallback
        assert not out["user_click_rate_proxy"].isna().any()
        # Should be close to global CTR
        global_ctr = float(train["label"].mean())
        assert abs(out["user_click_rate_proxy"].mean() - global_ctr) < 0.1

    def test_ctr_proxy_values_are_valid_probabilities(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        for col in ["user_click_rate_proxy", "publisher_ctr_proxy", "category_ctr_proxy"]:
            assert out[col].between(0, 1).all(), f"{col} has values outside [0,1]"

    def test_cross_feature_is_product_of_components(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        expected = out["user_click_rate_proxy"] * out["category_ctr_proxy"]
        assert np.allclose(out["user_category_affinity"].values, expected.values, rtol=1e-4)

    def test_contextual_features_are_bounded(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        assert out["hour_sin"].between(-1, 1).all()
        assert out["hour_cos"].between(-1, 1).all()
        assert out["is_weekend"].isin([0.0, 1.0]).all()

    def test_integer_features_remain_float32(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        for col in INTEGER_COLS:
            assert out[col].dtype == "float32", f"{col}: expected float32"

    def test_categorical_features_remain_int(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        out = eng.fit_transform(df)
        for col in CATEGORICAL_COLS:
            assert "int" in str(out[col].dtype), f"{col}: expected int"

    def test_save_and_load_roundtrip(self, tmp_path):
        """Stats saved by fit() must be loadable and produce same results."""
        eng1 = self._get_engineer(tmp_path)
        df = _make_df()
        out1 = eng1.fit_transform(df)

        # Load fresh engineer from saved stats
        eng2 = self._get_engineer(tmp_path).load()
        out2 = eng2.transform(df)

        assert np.allclose(
            out1["user_click_rate_proxy"].values,
            out2["user_click_rate_proxy"].values,
            rtol=1e-4,
        )

    def test_transform_without_fit_raises(self, tmp_path):
        eng = self._get_engineer(tmp_path)
        df = _make_df()
        try:
            eng.transform(df)
            assert False, "Should have raised RuntimeError"
        except RuntimeError:
            pass

    def test_bayesian_smoothing_reduces_extremes(self, tmp_path):
        """Buckets with very few samples should have CTR closer to global mean."""
        eng = self._get_engineer(tmp_path)
        # Create data where C1=1 has 2 clicks out of 2 impressions (100% CTR)
        # Without smoothing this bucket would get CTR=1.0, poisoning the model
        df = _make_df(2000)
        rare_mask = df.index < 2
        df.loc[rare_mask, "C1"] = 9999
        df.loc[rare_mask, "label"] = 1  # 100% clicks for this rare bucket

        out = eng.fit_transform(df)

        rare_ctr = out[out["C1"] == 9999]["user_click_rate_proxy"]
        global_ctr = float(df["label"].mean())
        # Smoothed CTR must be pulled toward global mean (not 1.0)
        assert rare_ctr.mean() < 0.8, f"Smoothing failed: rare bucket CTR = {rare_ctr.mean():.3f}"
        assert rare_ctr.mean() > global_ctr * 0.5


# ═══════════════════════════════════════════════════════════════════════════════
# FeatureAnalyzer tests (smoke tests — just check they don't crash)
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureAnalyzer:

    def _make_engineered_df(self, n=500):
        from features.engineering import FeatureEngineer
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            eng = FeatureEngineer(stats_dir=Path(tmp) / "store")
            df = _make_df(n)
            return eng.fit_transform(df)

    def test_plot_label_distribution_saves_file(self, tmp_path):
        from features.analysis import FeatureAnalyzer
        analyzer = FeatureAnalyzer(output_dir=tmp_path)
        df = self._make_engineered_df()
        path = analyzer.plot_label_distribution(df)
        assert path.exists()
        assert path.suffix == ".png"

    def test_plot_feature_breakdown_saves_file(self, tmp_path):
        from features.analysis import FeatureAnalyzer
        analyzer = FeatureAnalyzer(output_dir=tmp_path)
        path = analyzer.plot_feature_group_breakdown()
        assert path.exists()

    def test_plot_cross_feature_saves_file(self, tmp_path):
        from features.analysis import FeatureAnalyzer
        analyzer = FeatureAnalyzer(output_dir=tmp_path)
        df = self._make_engineered_df()
        path = analyzer.plot_cross_feature_affinity(df)
        assert path.exists()

    def test_generate_summary_stats_returns_dict(self, tmp_path):
        from features.analysis import FeatureAnalyzer
        analyzer = FeatureAnalyzer(output_dir=tmp_path)
        df = self._make_engineered_df()
        stats = analyzer.generate_summary_stats(df, df)
        assert "train_rows" in stats
        assert "total_features" in stats
        assert 0 < stats["train_ctr"] < 1


# ── Run tests directly ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    tests = [
        test_model_features_not_empty,
        test_no_duplicate_features,
        test_label_col_not_in_model_features,
        test_get_feature_names_by_group,
    ]

    class_tests = {
        "TestFeatureEngineer": TestFeatureEngineer,
        "TestFeatureAnalyzer": TestFeatureAnalyzer,
    }

    passed = 0
    failed = 0

    # Module-level tests
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ✗ {t.__name__}: {e}")
            failed += 1

    # Class-level tests
    import tempfile
    for cls_name, cls in class_tests.items():
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]
        for method_name in methods:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    getattr(instance, method_name)(tmp_path=Path(tmp))
                    print(f"  ✓ {cls_name}.{method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ✗ {cls_name}.{method_name}: {e}")
                    traceback.print_exc()
                    failed += 1

    print(f"\n{'='*40}")
    print(f"  {passed} passed | {failed} failed")
    if failed:
        sys.exit(1)
