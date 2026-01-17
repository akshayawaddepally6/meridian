"""
models/ctr_trainer.py
──────────────────────
CTR model training pipeline.

MODELS TRAINED:
  1. Logistic Regression (baseline)
     Why: Fast, interpretable, always the sanity check. If gradient boosting
     doesn't beat logistic regression on your features, your features are bad,
     not your model. Keep this baseline forever.

  2. HistGradientBoostingClassifier (champion)
     Why: sklearn's native histogram-based gradient boosting. Same algorithm
     class as LightGBM and XGBoost — histogram binning, leaf-wise growth,
     L2 regularisation. No external dependencies. On your machine you can
     swap the model block for LightGBM with zero changes to the rest of
     this pipeline (the adapter pattern handles it).

     Interview answer: "We use gradient boosting because it handles the mixed
     feature types (continuous integers + hashed categoricals) without
     preprocessing, naturally captures non-linear interactions between user
     and publisher features, and is the industry standard for CTR prediction
     at companies like Meta, Alibaba, and Criteo."

WHAT THIS DOES NOT DO (intentionally):
  - No hyperparameter search (Optuna, GridSearch). For a portfolio build,
    sensible defaults beat a 2-hour grid search. Document the defaults.
  - No cross-validation. The temporal split IS the validation strategy.
    Cross-validation on time-series data requires more care than it's worth
    at this stage.
  - No MLflow server (optional, graceful fallback).

WHAT THIS PRODUCES (for the demo):
  models/artifacts/
    baseline_lr.joblib          ← Logistic Regression model
    champion_hgb.joblib         ← HistGradientBoosting model
    champion_hgb_meta.json      ← Model metadata (Streamlit reads this)
    feature_importances.json    ← Feature importance scores
  models/evaluation/
    predictions_*.csv           ← Test predictions (Streamlit interactive)
    model_comparison.json       ← All metrics (Streamlit KPI cards)
    model_comparison.md         ← Markdown table for GitHub
  demo/charts/
    roc_curves.png              ← Demo "Model Performance" tab
    pr_curves.png
    calibration_curves.png
    score_distributions.png
    model_comparison.png
    feature_importance.png      ← Reuses Phase 2 FeatureAnalyzer
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from models.data import get_feature_names, load_split, to_X_y
from models.evaluation import (
    compute_metrics,
    plot_calibration_curve,
    plot_metric_comparison,
    plot_pr_curves,
    plot_roc_curves,
    plot_score_distribution,
    save_comparison,
    save_predictions,
)
from features.definitions import MODEL_FEATURES

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path("models/artifacts")
EVAL_DIR     = Path("models/evaluation")
CHART_DIR    = Path("demo/charts")


# ── Optional MLflow ───────────────────────────────────────────────────────────

def _try_start_mlflow(experiment_name: str):
    """
    Attempt to connect to MLflow. Returns a run context or a no-op stub.

    This means the pipeline runs identically with or without MLflow installed.
    On HuggingFace Spaces: no MLflow, no problem.
    Locally with mlflow installed: full experiment tracking.
    """
    try:
        import mlflow
        mlflow.set_experiment(experiment_name)
        run = mlflow.start_run()
        logger.info("MLflow tracking active (run_id: %s)", run.info.run_id)
        return mlflow, run
    except ImportError:
        logger.info("MLflow not installed — skipping experiment tracking (optional).")
        return None, None
    except Exception as e:
        logger.warning("MLflow unavailable (%s) — continuing without it.", e)
        return None, None


# ── Model builders ────────────────────────────────────────────────────────────

def build_baseline() -> Pipeline:
    """
    Logistic Regression with StandardScaler.

    LR needs scaling because its solver (lbfgs) is sensitive to feature
    magnitude. Our integer features are log1p-normalised (good) but our
    hashed categoricals are raw bucket indices (bad scale for LR).

    C=0.1: mild regularisation to prevent overfitting on 26 hashed
    categorical features that are just integers 0-99,999.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=0.1,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",   # Handles 74/26 class imbalance
            random_state=42,
            n_jobs=-1,
        )),
    ])


def build_champion() -> HistGradientBoostingClassifier:
    """
    HistGradientBoostingClassifier — sklearn's gradient boosting.

    Key parameter choices (explain these in interviews):
      max_iter=300    : Equivalent to n_estimators. Enough trees to converge
                        on 100k rows without overfitting.
      learning_rate=0.05 : Conservative step size. Slower convergence but
                           better generalisation than default 0.1.
      max_leaf_nodes=31  : Controls model complexity. 31 leaves ≈ depth-5 tree.
                           Balances signal capture vs. overfitting.
      min_samples_leaf=50: Prevents tiny leaves on rare feature combinations.
                           Especially important with high-cardinality hashed
                           categoricals (bucket 77,432 might have 2 samples).
      l2_regularization=0.1: Shrinks leaf values toward zero. Similar to
                              lambda in LightGBM.
      class_weight=None  : We handle imbalance via evaluation metrics (AUC-PR)
                           rather than reweighting, so the model learns the
                           true decision boundary.

    This model natively handles NaN values (no imputation needed),
    which is why we don't wrap it in a Pipeline with an imputer.
    """
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=0.1,
        max_bins=255,           # Maximum histogram resolution
        early_stopping=True,    # Stop if validation score doesn't improve
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=0,
    )


# ── Feature importance ────────────────────────────────────────────────────────

def extract_feature_importance(
    model,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Extract feature importance from the champion model.

    HistGradientBoostingClassifier in sklearn >= 1.0 does NOT expose
    feature_importances_. We use permutation importance on a validation
    sample — this is actually more reliable as it reflects true predictive
    value rather than internal tree structure.

    For models with feature_importances_ (LightGBM, RandomForest), we use
    that directly as it is faster.
    """
    feature_names = get_feature_names()

    # Fast path: model exposes feature_importances_ directly (LightGBM etc.)
    if hasattr(model, "feature_importances_"):
        raw = model.feature_importances_
        total = raw.sum()
        if total > 0:
            raw = raw / total
        return dict(sorted(
            {name: round(float(val), 6) for name, val in zip(feature_names, raw)}.items(),
            key=lambda x: x[1], reverse=True
        ))

    # Pipeline (LR baseline): use abs(coef)
    if hasattr(model, "named_steps"):
        inner = model.named_steps.get("model")
        if hasattr(inner, "coef_"):
            raw = np.abs(inner.coef_[0])
            total = raw.sum()
            if total > 0:
                raw = raw / total
            return {name: round(float(val), 6) for name, val in zip(feature_names, raw)}
        return {}

    # HistGBM path: permutation importance (requires validation data)
    if X_val is None or y_val is None:
        logger.warning("HistGBM needs X_val/y_val for importance. Skipping.")
        return {}

    from sklearn.inspection import permutation_importance
    logger.info("Computing permutation importance on %d samples...", len(X_val))
    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=3, random_state=42, scoring="roc_auc",
    )
    raw = np.clip(result.importances_mean, 0, None)
    total = raw.sum()
    if total > 0:
        raw = raw / total
    importance_dict = {name: round(float(val), 6) for name, val in zip(feature_names, raw)}
    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))


# ── Main trainer ──────────────────────────────────────────────────────────────

class CTRTrainer:
    """
    Trains, evaluates, and saves CTR prediction models.

    Args:
        data_dir: Directory containing Phase 2 engineered splits.
        artifact_dir: Where to save model .joblib files.
        chart_dir: Where to save demo charts.
        mlflow_experiment: MLflow experiment name (optional).
    """

    def __init__(
        self,
        data_dir:   Path = Path("features/dataset"),
        artifact_dir: Path = ARTIFACT_DIR,
        chart_dir:  Path = CHART_DIR,
        mlflow_experiment: str = "meridian-ctr",
    ) -> None:
        self.data_dir     = Path(data_dir)
        self.artifact_dir = Path(artifact_dir)
        self.chart_dir    = Path(chart_dir)
        self.mlflow_experiment = mlflow_experiment

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.chart_dir.mkdir(parents=True, exist_ok=True)
        EVAL_DIR.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict:
        """
        Full training pipeline. Returns final metrics dict.

        Steps:
          1. Load train, calibration, test splits
          2. Train logistic regression baseline
          3. Train HistGradientBoosting champion
          4. Evaluate both on test split
          5. Save models, metrics, predictions, charts
          6. Return champion metrics
        """
        overall_start = time.time()
        mlflow, mlflow_run = _try_start_mlflow(self.mlflow_experiment)

        logger.info("=" * 55)
        logger.info("MERIDIAN Phase 3 — CTR Model Training")
        logger.info("=" * 55)

        # ── Step 1: Load data ─────────────────────────────────────────────────
        logger.info("Loading engineered datasets...")
        train_df = load_split(self.data_dir / "train.csv")
        calib_df = load_split(self.data_dir / "calibration.csv")
        test_df  = load_split(self.data_dir / "test.csv")

        X_train, y_train = to_X_y(train_df)
        X_calib, y_calib = to_X_y(calib_df)
        X_test,  y_test  = to_X_y(test_df)

        # Combine train + calibration for final model fit
        # (Calibration set is used for Phase 6 calibration, but gradient
        #  boosting can use it for early stopping validation set)
        X_fit = np.vstack([X_train, X_calib])
        y_fit = np.concatenate([y_train, y_calib])

        logger.info(
            "Data loaded: train=%s | calib=%s | test=%s | features=%d",
            f"{len(X_train):,}", f"{len(X_calib):,}",
            f"{len(X_test):,}", X_train.shape[1],
        )

        all_results   = []   # For chart generation
        all_metrics   = []   # For comparison table

        # ── Step 2: Baseline — Logistic Regression ────────────────────────────
        logger.info("\n[1/2] Training Logistic Regression baseline...")
        t0 = time.time()
        baseline = build_baseline()
        baseline.fit(X_train, y_train)
        lr_time = time.time() - t0

        lr_probs = baseline.predict_proba(X_test)[:, 1]
        lr_metrics = compute_metrics(y_test, lr_probs, "Logistic Regression")
        lr_metrics["train_seconds"] = round(lr_time, 1)

        save_predictions(y_test, lr_probs, "logistic_regression")
        joblib.dump(baseline, self.artifact_dir / "baseline_lr.joblib")
        logger.info("  Baseline saved (%.1fs)", lr_time)

        all_results.append({"name": "Logistic Regression", "y_true": y_test, "y_prob": lr_probs})
        all_metrics.append(lr_metrics)

        if mlflow:
            mlflow.log_metrics({f"lr_{k}": v for k, v in lr_metrics.items()
                                if isinstance(v, float)})

        # ── Step 3: Champion — HistGradientBoosting ───────────────────────────
        logger.info("\n[2/2] Training HistGradientBoosting champion...")
        t0 = time.time()
        champion = build_champion()
        # Use train only for fitting; early stopping uses internal 10% validation
        champion.fit(X_train, y_train)
        hgb_time = time.time() - t0

        actual_iters = champion.n_iter_
        logger.info("  Converged at %d iterations (%.1fs)", actual_iters, hgb_time)

        hgb_probs = champion.predict_proba(X_test)[:, 1]
        hgb_metrics = compute_metrics(y_test, hgb_probs, "HistGradientBoosting")
        hgb_metrics["train_seconds"] = round(hgb_time, 1)
        hgb_metrics["actual_iterations"] = actual_iters

        save_predictions(y_test, hgb_probs, "hist_gradient_boosting")
        joblib.dump(champion, self.artifact_dir / "champion_hgb.joblib")

        all_results.append({"name": "HistGradientBoosting", "y_true": y_test, "y_prob": hgb_probs})
        all_metrics.append(hgb_metrics)

        if mlflow:
            mlflow.log_params({
                "max_iter": 300, "learning_rate": 0.05,
                "max_leaf_nodes": 31, "min_samples_leaf": 50,
            })
            mlflow.log_metrics({f"hgb_{k}": v for k, v in hgb_metrics.items()
                                if isinstance(v, float)})

        # ── Step 4: Feature importance ────────────────────────────────────────
        logger.info("\nExtracting feature importance...")
        importances = extract_feature_importance(champion, X_val=X_calib, y_val=y_calib)
        imp_path = self.artifact_dir / "feature_importances.json"
        with open(imp_path, "w") as f:
            json.dump(importances, f, indent=2)

        # Generate the feature importance chart (wired to demo)
        if importances:
            from features.analysis import FeatureAnalyzer
            analyzer = FeatureAnalyzer(output_dir=self.chart_dir)
            analyzer.plot_feature_importance(importances, top_n=20)
            logger.info("Feature importance chart generated.")

        # ── Step 5: Save champion metadata ────────────────────────────────────
        champion_meta = {
            "model_type":     "HistGradientBoostingClassifier",
            "model_path":     str(self.artifact_dir / "champion_hgb.joblib"),
            "feature_names":  get_feature_names(),
            "n_features":     len(MODEL_FEATURES),
            "metrics":        hgb_metrics,
            "train_rows":     int(len(X_train)),
            "positive_rate":  round(float(y_train.mean()), 4),
            "trained_at":     time.strftime("%Y-%m-%d %H:%M:%S"),
            "sklearn_version": __import__("sklearn").__version__,
        }
        meta_path = self.artifact_dir / "champion_hgb_meta.json"
        with open(meta_path, "w") as f:
            json.dump(champion_meta, f, indent=2)

        # ── Step 6: Generate all charts ───────────────────────────────────────
        logger.info("\nGenerating evaluation charts...")
        plot_roc_curves(all_results,       output_dir=self.chart_dir)
        plot_pr_curves(all_results,        output_dir=self.chart_dir)
        plot_calibration_curve(all_results, output_dir=self.chart_dir)
        plot_score_distribution(all_results, output_dir=self.chart_dir)
        plot_metric_comparison(all_metrics,  output_dir=self.chart_dir)

        # ── Step 7: Save comparison table ─────────────────────────────────────
        save_comparison(all_metrics, output_dir=EVAL_DIR)

        # ── Wrap up MLflow ────────────────────────────────────────────────────
        if mlflow and mlflow_run:
            mlflow.log_artifact(str(self.artifact_dir / "champion_hgb.joblib"))
            mlflow.log_artifact(str(imp_path))
            mlflow.end_run()

        total_time = time.time() - overall_start
        logger.info("\n✓ Training complete in %.1fs", total_time)

        return {
            "baseline": lr_metrics,
            "champion": hgb_metrics,
            "artifact_dir": str(self.artifact_dir),
            "chart_dir":    str(self.chart_dir),
            "total_seconds": round(total_time, 1),
        }


# ── Inference helper (used by demo app) ──────────────────────────────────────

def load_champion() -> tuple:
    """
    Load the saved champion model and its metadata.

    Returns:
        (model, meta_dict) — ready for inference.

    Used by the Streamlit demo's bid simulator tab.
    """
    model_path = ARTIFACT_DIR / "champion_hgb.joblib"
    meta_path  = ARTIFACT_DIR / "champion_hgb_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}.\n"
            "Run Phase 3 first: python run_phase3.py"
        )

    model = joblib.load(model_path)
    meta  = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model, meta


def predict_ctr(model, feature_vector: np.ndarray) -> float:
    """
    Predict CTR for a single feature vector.

    Args:
        model: Loaded champion model (from load_champion).
        feature_vector: 1D array of length len(MODEL_FEATURES).

    Returns:
        float probability in [0, 1].
    """
    x = feature_vector.reshape(1, -1).astype("float32")
    x = np.nan_to_num(x, nan=0.0)
    return float(model.predict_proba(x)[0, 1])
