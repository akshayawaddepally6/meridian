"""
models/evaluation.py
─────────────────────
Evaluation metrics and charts for CTR model comparison.

Every chart here is rendered directly in the Streamlit demo's
"Model Performance" tab. Every metric ends up in model_comparison.json
which the demo reads for its KPI cards.

Metrics we care about for CTR prediction (and why):
  AUC-ROC   : Rank-ordering quality. Does the model correctly rank
               high-CTR impressions above low-CTR ones? This is the
               primary metric because the bid optimizer needs a ranking,
               not a perfect probability.

  AUC-PR    : Precision-recall under class imbalance. With ~26% positives
               this matters less than in a 1% CVR scenario, but still
               more honest than accuracy.

  Log-loss  : Calibration-sensitive metric. Penalises confident wrong
               predictions heavily. Important because bid prices depend
               on the actual probability value, not just the ranking.

  Brier     : Mean squared error of probabilities. Interpretable:
               a perfect model scores 0, random scoring p*(1-p).

  ECE       : Expected Calibration Error. Is predicted P(click=0.3)
               actually followed by 30% clicks? Needed for Phase 6
               calibration. Computed here as a preview.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

CHART_DIR = Path("demo/charts")
EVAL_DIR  = Path("models/evaluation")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, model_name: str) -> dict:
    """
    Compute the full evaluation metric suite for one model.

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted probabilities for class 1.
        model_name: Human-readable model name for logging.

    Returns:
        Dict of metric_name → float value.
    """
    metrics = {
        "model":    model_name,
        "auc_roc":  round(float(roc_auc_score(y_true, y_prob)), 4),
        "auc_pr":   round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "brier":    round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece":      round(float(_compute_ece(y_true, y_prob)), 4),
        "n_test":   int(len(y_true)),
        "pos_rate": round(float(y_true.mean()), 4),
    }

    logger.info(
        "%-22s | AUC-ROC: %.4f | AUC-PR: %.4f | log-loss: %.4f | Brier: %.4f | ECE: %.4f",
        model_name,
        metrics["auc_roc"], metrics["auc_pr"],
        metrics["log_loss"], metrics["brier"], metrics["ece"],
    )
    return metrics


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error — are predicted probabilities trustworthy?

    Bins predictions into n_bins buckets. For each bucket, computes the
    gap between mean predicted probability and mean observed frequency.
    ECE is the weighted average gap across all buckets.

    A well-calibrated model has ECE < 0.02. Raw gradient boosting
    models typically have ECE 0.05-0.15 before calibration (Phase 6).
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bucket_size = mask.sum()
        mean_pred = y_prob[mask].mean()
        mean_true = y_true[mask].mean()
        ece += (bucket_size / n) * abs(mean_pred - mean_true)
    return ece


# ── Chart generators ──────────────────────────────────────────────────────────

def plot_roc_curves(
    results: list[dict],  # Each dict: {name, y_true, y_prob}
    output_dir: Path = CHART_DIR,
) -> Path:
    """ROC curves for all models on one chart — the classic comparison plot."""
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{res['name']}  (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — CTR Model Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    path = output_dir / "roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("ROC curve chart → %s", path)
    return path


def plot_pr_curves(
    results: list[dict],
    output_dir: Path = CHART_DIR,
) -> Path:
    """Precision-Recall curves — more informative than ROC under imbalance."""
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for res, color in zip(results, colors):
        prec, rec, _ = precision_recall_curve(res["y_true"], res["y_prob"])
        ap = average_precision_score(res["y_true"], res["y_prob"])
        ax.plot(rec, prec, color=color, linewidth=2,
                label=f"{res['name']}  (AP = {ap:.4f})")

    # Baseline: random classifier at observed positive rate
    pos_rate = float(results[0]["y_true"].mean())
    ax.axhline(y=pos_rate, color="k", linestyle="--", linewidth=1, alpha=0.5,
               label=f"Random (AP = {pos_rate:.4f})")

    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves — CTR Model Comparison",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    path = output_dir / "pr_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_calibration_curve(
    results: list[dict],
    output_dir: Path = CHART_DIR,
    n_bins: int = 10,
) -> Path:
    """
    Reliability diagram — are our predicted probabilities actually trustworthy?

    A perfectly calibrated model produces a diagonal line.
    The gap from the diagonal is the calibration error.
    This chart motivates Phase 6 (calibration pipeline).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Calibration Analysis — Reliability Diagrams",
                 fontsize=13, fontweight="bold")

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.6, label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives (Observed CTR)")
        ax.spines[["top", "right"]].set_visible(False)

    bins = np.linspace(0, 1, n_bins + 1)

    for idx, (res, color) in enumerate(zip(results, colors)):
        y_true, y_prob = res["y_true"], res["y_prob"]
        ece = _compute_ece(y_true, y_prob, n_bins)

        bin_centers, observed_fracs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (y_prob >= lo) & (y_prob < hi)
            if mask.sum() > 0:
                bin_centers.append(y_prob[mask].mean())
                observed_fracs.append(y_true[mask].mean())

        ax = axes[idx % 2]
        ax.scatter(bin_centers, observed_fracs, color=color, s=60, zorder=3,
                   label=f"{res['name']} (ECE={ece:.3f})")
        ax.plot(bin_centers, observed_fracs, color=color, linewidth=1.5, alpha=0.7)

    for ax in axes:
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    axes[0].set_title("All Models")
    axes[1].set_title("Zoom: 0–0.6 range")
    axes[1].set_xlim(0, 0.6)
    axes[1].set_ylim(0, 0.6)

    plt.tight_layout()
    path = output_dir / "calibration_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_score_distribution(
    results: list[dict],
    output_dir: Path = CHART_DIR,
) -> Path:
    """
    Distribution of predicted scores by label — shows model discrimination.
    A good model has clearly separated distributions for click vs no-click.
    """
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 4), squeeze=False)
    fig.suptitle("Predicted Score Distributions by True Label",
                 fontsize=13, fontweight="bold")

    for ax, res in zip(axes[0], results):
        y_true, y_prob = res["y_true"], res["y_prob"]
        pos_scores = y_prob[y_true == 1]
        neg_scores = y_prob[y_true == 0]

        bins = np.linspace(0, 1, 40)
        ax.hist(neg_scores, bins=bins, alpha=0.65, color="#FF5722",
                label="No click", density=True)
        ax.hist(pos_scores, bins=bins, alpha=0.65, color="#2196F3",
                label="Click", density=True)

        ax.set_title(res["name"], fontweight="bold")
        ax.set_xlabel("Predicted P(click)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = output_dir / "score_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_comparison(
    all_metrics: list[dict],
    output_dir: Path = CHART_DIR,
) -> Path:
    """
    Bar chart comparing all models on all four key metrics.
    This is the 'executive summary' chart for the demo's Model tab.
    """
    metrics_to_plot = ["auc_roc", "auc_pr", "log_loss", "brier"]
    display_names   = ["AUC-ROC ↑", "AUC-PR ↑", "Log-Loss ↓", "Brier Score ↓"]
    lower_is_better = [False, False, True, True]

    models = [m["model"] for m in all_metrics]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(models)]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle("Model Comparison — All Metrics", fontsize=13, fontweight="bold")

    for ax, metric, display, lower in zip(axes, metrics_to_plot, display_names, lower_is_better):
        values = [m[metric] for m in all_metrics]
        bars = ax.bar(models, values, color=colors, edgecolor="white",
                      linewidth=1.5, width=0.5)

        # Highlight the best model
        best_idx = (np.argmin if lower else np.argmax)(values)
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(3)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.01,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

        ax.set_title(display, fontweight="bold")
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        y_min = min(values) * 0.95
        y_max = max(values) * 1.08
        ax.set_ylim(y_min, y_max)

    plt.tight_layout()
    path = output_dir / "model_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    output_dir: Path = EVAL_DIR,
) -> Path:
    """
    Save test predictions to CSV — used by Streamlit for interactive exploration.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.lower().replace(" ", "_")
    df = pd.DataFrame({
        "y_true": y_true,
        "y_prob": y_prob.round(6),
        "predicted_label": (y_prob >= 0.5).astype(int),
    })
    path = output_dir / f"predictions_{safe_name}.csv"
    df.to_csv(path, index=False)
    logger.info("Predictions saved → %s (%d rows)", path, len(df))
    return path


def save_comparison(all_metrics: list[dict], output_dir: Path = EVAL_DIR) -> Path:
    """
    Save model comparison table as JSON and Markdown.
    JSON is read by Streamlit; Markdown is shown on GitHub.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON for Streamlit
    json_path = output_dir / "model_comparison.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Markdown table for GitHub README
    md_lines = [
        "## CTR Model Comparison\n",
        "| Model | AUC-ROC | AUC-PR | Log-Loss | Brier | ECE |",
        "|-------|---------|--------|----------|-------|-----|",
    ]
    for m in all_metrics:
        md_lines.append(
            f"| {m['model']} | {m['auc_roc']} | {m['auc_pr']} | "
            f"{m['log_loss']} | {m['brier']} | {m['ece']} |"
        )
    md_path = output_dir / "model_comparison.md"
    md_path.write_text("\n".join(md_lines))

    logger.info("Comparison saved → %s + %s", json_path, md_path)
    return json_path
