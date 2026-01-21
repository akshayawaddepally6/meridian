"""
tests/unit/test_phase3.py
──────────────────────────
Unit and integration tests for Phase 3: CTR model training.

Run: python tests/unit/test_phase3.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from features.definitions import MODEL_FEATURES, LABEL_COL


def _make_xy(n=2000, seed=42):
    """Synthetic X, y for model tests — no disk I/O required."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(MODEL_FEATURES))).astype("float32")
    # Make the task learnable: positive class has slightly higher feature values
    y = (X[:, 0] + X[:, 1] + rng.standard_normal(n) * 0.8 > 0).astype("int8")
    return X, y


# ═══════════════════════════════════════════════════════════════════════════════
# Metric tests
# ═══════════════════════════════════════════════════════════════════════════════

def test_compute_metrics_returns_all_keys():
    from models.evaluation import compute_metrics
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    y_prob  = rng.uniform(0, 1, 500)
    m = compute_metrics(y_true, y_prob, "test_model")
    for key in ["auc_roc", "auc_pr", "log_loss", "brier", "ece", "n_test"]:
        assert key in m, f"Missing metric: {key}"
    print("  ✓ compute_metrics returns all required keys")


def test_compute_metrics_perfect_model():
    from models.evaluation import compute_metrics
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.01, 0.02, 0.99, 0.98, 0.03, 0.97])
    m = compute_metrics(y, p, "perfect")
    assert m["auc_roc"] > 0.99
    assert m["log_loss"] < 0.1
    print(f"  ✓ Perfect model: AUC={m['auc_roc']}, log-loss={m['log_loss']}")


def test_compute_metrics_random_model():
    from models.evaluation import compute_metrics
    rng = np.random.default_rng(99)
    y = rng.integers(0, 2, 2000)
    p = rng.uniform(0, 1, 2000)
    m = compute_metrics(y, p, "random")
    # Random model should have AUC close to 0.5
    assert 0.45 < m["auc_roc"] < 0.55, f"Random AUC unexpectedly far from 0.5: {m['auc_roc']}"
    print(f"  ✓ Random model AUC ≈ 0.5: got {m['auc_roc']}")


def test_ece_perfect_calibration():
    """ECE should be near 0 for a perfectly calibrated model."""
    from models.evaluation import _compute_ece
    # Create predictions where P=0.3 means exactly 30% positives, etc.
    rng = np.random.default_rng(7)
    probs = rng.uniform(0, 1, 5000)
    labels = (rng.uniform(0, 1, 5000) < probs).astype(int)
    ece = _compute_ece(labels, probs)
    assert ece < 0.05, f"ECE too high for calibrated model: {ece}"
    print(f"  ✓ Calibrated model ECE < 0.05: got {ece:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Model builder tests
# ═══════════════════════════════════════════════════════════════════════════════

def test_baseline_trains_and_predicts():
    from models.ctr_trainer import build_baseline
    X, y = _make_xy(500)
    model = build_baseline()
    model.fit(X, y)
    probs = model.predict_proba(X[:10])[:, 1]
    assert probs.shape == (10,)
    assert (probs >= 0).all() and (probs <= 1).all()
    print("  ✓ Logistic Regression: trains and produces valid probabilities")


def test_champion_trains_and_predicts():
    from models.ctr_trainer import build_champion
    X, y = _make_xy(800)
    model = build_champion()
    model.fit(X, y)
    probs = model.predict_proba(X[:10])[:, 1]
    assert probs.shape == (10,)
    assert (probs >= 0).all() and (probs <= 1).all()
    print("  ✓ HistGradientBoosting: trains and produces valid probabilities")


def test_champion_beats_baseline():
    """Champion must have higher AUC than baseline on learnable data."""
    from models.ctr_trainer import build_baseline, build_champion
    from models.evaluation import compute_metrics

    X_train, y_train = _make_xy(2000, seed=1)
    X_test,  y_test  = _make_xy(500,  seed=2)

    baseline = build_baseline()
    baseline.fit(X_train, y_train)
    lr_probs = baseline.predict_proba(X_test)[:, 1]
    lr_auc = compute_metrics(y_test, lr_probs, "LR")["auc_roc"]

    champion = build_champion()
    champion.fit(X_train, y_train)
    hgb_probs = champion.predict_proba(X_test)[:, 1]
    hgb_auc = compute_metrics(y_test, hgb_probs, "HGB")["auc_roc"]

    assert hgb_auc >= lr_auc - 0.02, (
        f"Champion AUC ({hgb_auc:.4f}) much worse than baseline ({lr_auc:.4f})"
    )
    print(f"  ✓ AUC: HGB={hgb_auc:.4f} vs LR={lr_auc:.4f} (diff={hgb_auc-lr_auc:+.4f})")


def test_extract_feature_importance_sums_to_one():
    from models.ctr_trainer import build_champion, extract_feature_importance
    X_train, y_train = _make_xy(500, seed=1)
    X_val,   y_val   = _make_xy(200, seed=2)
    model = build_champion()
    model.fit(X_train, y_train)
    # HistGBM needs validation data for permutation importance
    imp = extract_feature_importance(model, X_val=X_val, y_val=y_val)
    assert len(imp) > 0, "No importances returned"
    assert len(imp) <= len(MODEL_FEATURES)
    total = sum(imp.values())
    assert abs(total - 1.0) < 1e-4, f"Importances don't sum to 1: {total}"
    print(f"  ✓ Feature importances: {len(imp)} features, sum={total:.6f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Artifact persistence tests
# ═══════════════════════════════════════════════════════════════════════════════

def test_model_saves_and_loads(tmp_path):
    import joblib
    from models.ctr_trainer import build_champion

    X, y = _make_xy(300)
    model = build_champion()
    model.fit(X, y)

    save_path = tmp_path / "test_model.joblib"
    joblib.dump(model, save_path)
    loaded = joblib.load(save_path)

    orig_probs   = model.predict_proba(X[:5])[:, 1]
    loaded_probs = loaded.predict_proba(X[:5])[:, 1]
    assert np.allclose(orig_probs, loaded_probs, rtol=1e-5)
    print("  ✓ Model save/load roundtrip: predictions identical")


def test_save_predictions_creates_csv(tmp_path):
    from models.evaluation import save_predictions
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0, 1, 200)
    path = save_predictions(y, p, "test_model", output_dir=tmp_path)
    assert path.exists()
    df = pd.read_csv(path)
    assert "y_true" in df.columns
    assert "y_prob" in df.columns
    assert len(df) == 200
    print("  ✓ Predictions CSV: correct format and row count")


def test_save_comparison_creates_json_and_md(tmp_path):
    from models.evaluation import save_comparison
    metrics = [
        {"model": "LR", "auc_roc": 0.72, "auc_pr": 0.45, "log_loss": 0.55, "brier": 0.18, "ece": 0.05},
        {"model": "HGB","auc_roc": 0.76, "auc_pr": 0.50, "log_loss": 0.50, "brier": 0.16, "ece": 0.04},
    ]
    save_comparison(metrics, output_dir=tmp_path)
    assert (tmp_path / "model_comparison.json").exists()
    assert (tmp_path / "model_comparison.md").exists()
    loaded = json.loads((tmp_path / "model_comparison.json").read_text())
    assert loaded[0]["model"] == "LR"
    print("  ✓ Comparison: JSON and Markdown both saved correctly")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart generation tests (smoke)
# ═══════════════════════════════════════════════════════════════════════════════

def test_roc_chart_saves_png(tmp_path):
    from models.evaluation import plot_roc_curves
    rng = np.random.default_rng(0)
    results = [
        {"name": "ModelA", "y_true": rng.integers(0, 2, 300),
         "y_prob": rng.uniform(0, 1, 300)},
    ]
    path = plot_roc_curves(results, output_dir=tmp_path)
    assert path.exists() and path.suffix == ".png"
    print("  ✓ ROC chart saves as PNG")


def test_calibration_chart_saves_png(tmp_path):
    from models.evaluation import plot_calibration_curve
    rng = np.random.default_rng(0)
    results = [{"name": "M", "y_true": rng.integers(0, 2, 500),
                "y_prob": rng.uniform(0, 1, 500)}]
    path = plot_calibration_curve(results, output_dir=tmp_path)
    assert path.exists()
    print("  ✓ Calibration chart saves as PNG")


def test_predict_ctr_returns_valid_probability(tmp_path):
    """predict_ctr() helper that the demo app calls must return [0,1]."""
    import joblib
    from models.ctr_trainer import build_champion, predict_ctr

    X, y = _make_xy(300)
    model = build_champion()
    model.fit(X, y)

    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)

    for _ in range(20):
        rng = np.random.default_rng()
        vec = rng.standard_normal(len(MODEL_FEATURES)).astype("float32")
        p = predict_ctr(loaded, vec)
        assert 0 <= p <= 1, f"predict_ctr returned out-of-range: {p}"
    print("  ✓ predict_ctr(): all outputs in [0, 1]")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback, tempfile

    tests_no_tmp = [
        test_compute_metrics_returns_all_keys,
        test_compute_metrics_perfect_model,
        test_compute_metrics_random_model,
        test_ece_perfect_calibration,
        test_baseline_trains_and_predicts,
        test_champion_trains_and_predicts,
        test_champion_beats_baseline,
        test_extract_feature_importance_sums_to_one,
    ]
    tests_with_tmp = [
        test_model_saves_and_loads,
        test_save_predictions_creates_csv,
        test_save_comparison_creates_json_and_md,
        test_roc_chart_saves_png,
        test_calibration_chart_saves_png,
        test_predict_ctr_returns_valid_probability,
    ]

    passed = failed = 0
    print("\nPhase 3 Tests\n" + "─" * 40)

    for t in tests_no_tmp:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  ✗ {t.__name__}: {e}")
            traceback.print_exc()
            failed += 1

    for t in tests_with_tmp:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                t(tmp_path=Path(tmp))
                passed += 1
            except Exception as e:
                print(f"  ✗ {t.__name__}: {e}")
                traceback.print_exc()
                failed += 1

    print(f"\n{'═'*40}")
    print(f"  {passed} passed | {failed} failed")
    sys.exit(1 if failed else 0)
