"""
features/analysis.py
─────────────────────
Generates feature analysis charts and statistics for the demo app.

Every chart produced here is directly embedded in the Streamlit HF Spaces demo.
This is not exploratory analysis — it's the content that makes the
"Feature Engineering" tab of the demo look impressive.

Charts produced:
  1. Feature importance (after model training — called from Phase 4)
  2. Missing rate heatmap
  3. Feature distribution comparison (train vs test)
  4. Cross-feature affinity distribution
  5. Feature group breakdown pie chart
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from features.definitions import (
    CATEGORICAL_RAW,
    ENGINEERED_FEATURES,
    INTEGER_RAW,
    LABEL_COL,
    MODEL_FEATURES,
    get_feature_names_by_group,
)

logger = logging.getLogger(__name__)

# Consistent colour palette across all charts
PALETTE = {
    "integer":     "#4C72B0",
    "categorical": "#DD8452",
    "contextual":  "#55A868",
    "user":        "#C44E52",
    "item":        "#8172B2",
    "cross":       "#937860",
    "positive":    "#2196F3",
    "negative":    "#FF5722",
}


class FeatureAnalyzer:
    """
    Generates all feature analysis charts for the demo.

    Args:
        output_dir: Where to save chart PNGs. Demo app loads from here.
    """

    def __init__(self, output_dir: Path = Path("demo/charts")) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_all(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_importances: dict[str, float] | None = None,
    ) -> list[Path]:
        """
        Generate all charts. Returns list of saved paths.

        Args:
            train_df: Engineered training DataFrame.
            test_df: Engineered test DataFrame.
            feature_importances: Optional dict of feature_name → importance score.
                                  If provided, generates importance chart.

        Returns:
            List of paths to saved chart files.
        """
        saved = []
        saved.append(self.plot_label_distribution(train_df))
        saved.append(self.plot_missing_rates(train_df))
        saved.append(self.plot_feature_group_breakdown())
        saved.append(self.plot_integer_distributions(train_df))
        saved.append(self.plot_engineered_feature_distributions(train_df))
        saved.append(self.plot_train_test_ctr_comparison(train_df, test_df))
        saved.append(self.plot_cross_feature_affinity(train_df))

        if feature_importances:
            saved.append(self.plot_feature_importance(feature_importances))

        logger.info("✓ Generated %d charts → %s", len(saved), self.output_dir)
        return saved

    def plot_label_distribution(self, df: pd.DataFrame) -> Path:
        """CTR distribution — the first chart any ML interviewer wants to see."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle("Label Distribution (Training Split)", fontsize=13, fontweight="bold")

        pos_rate = df[LABEL_COL].mean()
        counts = df[LABEL_COL].value_counts().sort_index()

        # Bar chart
        bars = axes[0].bar(
            ["No Click (0)", "Click (1)"],
            counts.values,
            color=[PALETTE["negative"], PALETTE["positive"]],
            width=0.5, edgecolor="white", linewidth=1.5,
        )
        axes[0].set_title("Click vs No-Click Count")
        axes[0].set_ylabel("Rows")
        for bar, count in zip(bars, counts.values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 0.97,
                f"{count:,}", ha="center", va="top", color="white",
                fontweight="bold", fontsize=11,
            )
        axes[0].set_ylim(0, counts.max() * 1.1)
        axes[0].spines[["top", "right"]].set_visible(False)

        # Pie chart
        axes[1].pie(
            counts.values,
            labels=[f"No Click\n{(1-pos_rate)*100:.1f}%", f"Click\n{pos_rate*100:.1f}%"],
            colors=[PALETTE["negative"], PALETTE["positive"]],
            startangle=90, wedgeprops=dict(width=0.6, edgecolor="white"),
        )
        axes[1].set_title(f"Positive Rate: {pos_rate:.3f}")

        plt.tight_layout()
        path = self.output_dir / "label_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_missing_rates(self, df: pd.DataFrame) -> Path:
        """Show missing rates per feature — data quality signal."""
        fig, ax = plt.subplots(figsize=(12, 4))

        # Integer features only (categoricals have no NaN after hashing)
        missing = {col: df[col].isna().mean() * 100 for col in INTEGER_RAW if col in df.columns}
        cols = list(missing.keys())
        rates = list(missing.values())

        colors = [PALETTE["positive"] if r < 3 else PALETTE["negative"] for r in rates]
        bars = ax.bar(cols, rates, color=colors, edgecolor="white", linewidth=0.8)

        ax.set_title("Missing Rate per Integer Feature (Training Split)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Missing Rate (%)")
        ax.set_xlabel("Feature")
        ax.axhline(y=5, color="red", linestyle="--", alpha=0.5, label="5% threshold")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)

        for bar, rate in zip(bars, rates):
            if rate > 0.1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{rate:.1f}%", ha="center", va="bottom", fontsize=8,
                )

        plt.tight_layout()
        path = self.output_dir / "missing_rates.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_feature_group_breakdown(self) -> Path:
        """Pie chart of feature groups — shows the feature landscape."""
        groups = {
            "Integer features (13)":     len(INTEGER_RAW),
            "Categorical features (26)":  len(CATEGORICAL_RAW),
            "Contextual (5)":             5,
            "User behaviour (2)":         2,
            "Item/publisher (2)":         2,
            "Cross features (1)":         1,
        }
        colors = [
            PALETTE["integer"], PALETTE["categorical"],
            PALETTE["contextual"], PALETTE["user"],
            PALETTE["item"], PALETTE["cross"],
        ]

        fig, ax = plt.subplots(figsize=(8, 6))
        wedges, texts, autotexts = ax.pie(
            groups.values(),
            labels=groups.keys(),
            colors=colors,
            autopct="%1.0f%%",
            startangle=140,
            wedgeprops=dict(width=0.6, edgecolor="white", linewidth=2),
            pctdistance=0.75,
        )
        for t in autotexts:
            t.set_fontsize(9)
            t.set_fontweight("bold")
            t.set_color("white")

        ax.set_title(
            f"Feature Landscape: {sum(groups.values())} Total Features",
            fontsize=13, fontweight="bold", pad=20,
        )
        plt.tight_layout()
        path = self.output_dir / "feature_breakdown.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_integer_distributions(self, df: pd.DataFrame) -> Path:
        """Distribution of integer features split by label — shows signal."""
        cols = [c for c in INTEGER_RAW[:6] if c in df.columns]  # First 6 for readability
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        fig.suptitle("Integer Feature Distributions by Label (log1p normalised)",
                     fontsize=12, fontweight="bold")

        for ax, col in zip(axes.flat, cols):
            clicks = df[df[LABEL_COL] == 1][col].dropna()
            noclicks = df[df[LABEL_COL] == 0][col].dropna()

            bins = np.linspace(
                min(clicks.min(), noclicks.min()),
                max(clicks.max(), noclicks.max()),
                40,
            )
            ax.hist(noclicks, bins=bins, alpha=0.6, color=PALETTE["negative"],
                    label="No click", density=True)
            ax.hist(clicks, bins=bins, alpha=0.6, color=PALETTE["positive"],
                    label="Click", density=True)
            ax.set_title(col, fontweight="bold")
            ax.set_xlabel("Value (log1p)")
            ax.set_ylabel("Density")
            ax.spines[["top", "right"]].set_visible(False)

        axes[0][0].legend(fontsize=8)
        for ax in axes.flat[len(cols):]:
            ax.set_visible(False)

        plt.tight_layout()
        path = self.output_dir / "integer_distributions.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_engineered_feature_distributions(self, df: pd.DataFrame) -> Path:
        """Show the engineered features — the 'value add' of Phase 2."""
        eng_numeric = ["user_click_rate_proxy", "publisher_ctr_proxy",
                        "category_ctr_proxy", "user_category_affinity"]
        cols = [c for c in eng_numeric if c in df.columns]

        fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
        if len(cols) == 1:
            axes = [axes]
        fig.suptitle("Engineered Feature Distributions by Label",
                     fontsize=12, fontweight="bold")

        for ax, col in zip(axes, cols):
            clicks = df[df[LABEL_COL] == 1][col].dropna()
            noclicks = df[df[LABEL_COL] == 0][col].dropna()
            bins = np.linspace(0, max(clicks.max(), noclicks.max()) * 1.1, 40)

            ax.hist(noclicks.clip(upper=bins[-1]), bins=bins, alpha=0.6,
                    color=PALETTE["negative"], label="No click", density=True)
            ax.hist(clicks.clip(upper=bins[-1]), bins=bins, alpha=0.6,
                    color=PALETTE["positive"], label="Click", density=True)

            display_name = col.replace("_", " ").replace("proxy", "").title().strip()
            ax.set_title(display_name, fontweight="bold", fontsize=9)
            ax.set_xlabel("Value")
            ax.spines[["top", "right"]].set_visible(False)

        axes[0].legend(fontsize=8)
        plt.tight_layout()
        path = self.output_dir / "engineered_distributions.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_train_test_ctr_comparison(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Path:
        """Compare CTR across splits — shows no distribution shift (data is healthy)."""
        fig, ax = plt.subplots(figsize=(8, 4))

        # CTR by day bucket
        train_by_day = train_df.groupby("day")[LABEL_COL].mean()
        test_by_day = test_df.groupby("day")[LABEL_COL].mean()

        ax.plot(train_by_day.index, train_by_day.values, "o-",
                color=PALETTE["positive"], label="Train CTR", linewidth=2, markersize=4)
        ax.plot(test_by_day.index, test_by_day.values, "s-",
                color=PALETTE["negative"], label="Test CTR", linewidth=2, markersize=4)

        ax.axvline(x=train_df["day"].max() + 0.5, color="gray",
                   linestyle="--", alpha=0.7, label="Train/test boundary")

        ax.set_xlabel("Synthetic Day Bucket")
        ax.set_ylabel("Click-Through Rate")
        ax.set_title("CTR Stability Across Time (Train vs Test Split)",
                     fontsize=12, fontweight="bold")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)

        # Annotate drift
        if len(train_by_day) > 0 and len(test_by_day) > 0:
            drift = abs(test_by_day.mean() - train_by_day.mean())
            ax.text(
                0.02, 0.95,
                f"CTR drift: {drift:.4f} ({drift/train_by_day.mean()*100:.1f}%)",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
            )

        plt.tight_layout()
        path = self.output_dir / "ctr_stability.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_cross_feature_affinity(self, df: pd.DataFrame) -> Path:
        """
        Show the user × category affinity signal.
        This is the chart that demonstrates cross-feature engineering value.
        """
        if "user_category_affinity" not in df.columns:
            return self.output_dir / "cross_feature_placeholder.png"

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle("Cross Feature: User × Category Affinity",
                     fontsize=12, fontweight="bold")

        col = "user_category_affinity"
        clicks = df[df[LABEL_COL] == 1][col].dropna()
        noclicks = df[df[LABEL_COL] == 0][col].dropna()
        clip_max = df[col].quantile(0.99)

        # Distribution
        bins = np.linspace(0, clip_max, 50)
        axes[0].hist(noclicks.clip(upper=clip_max), bins=bins, alpha=0.65,
                     color=PALETTE["negative"], label="No click", density=True)
        axes[0].hist(clicks.clip(upper=clip_max), bins=bins, alpha=0.65,
                     color=PALETTE["positive"], label="Click", density=True)
        axes[0].set_title("Distribution by Label")
        axes[0].set_xlabel("Affinity Score")
        axes[0].set_ylabel("Density")
        axes[0].legend()
        axes[0].spines[["top", "right"]].set_visible(False)

        # CTR by affinity quartile
        df_temp = df[[col, LABEL_COL]].copy()
        df_temp["affinity_quartile"] = pd.qcut(
            df_temp[col].clip(upper=clip_max), q=4,
            labels=["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"]
        )
        quartile_ctr = df_temp.groupby("affinity_quartile")[LABEL_COL].mean()

        bars = axes[1].bar(
            quartile_ctr.index.astype(str),
            quartile_ctr.values * 100,
            color=[PALETTE["negative"], "#FFA07A", "#90EE90", PALETTE["positive"]],
            edgecolor="white", linewidth=1.5,
        )
        for bar, v in zip(bars, quartile_ctr.values):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{v*100:.2f}%", ha="center", va="bottom", fontsize=9,
            )
        axes[1].set_title("CTR by Affinity Quartile")
        axes[1].set_xlabel("Affinity Quartile")
        axes[1].set_ylabel("CTR (%)")
        axes[1].spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        path = self.output_dir / "cross_feature_affinity.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_feature_importance(
        self, importances: dict[str, float], top_n: int = 20
    ) -> Path:
        """
        Horizontal bar chart of top-N feature importances.
        Called from Phase 4 after model training.
        """
        from features.engineering import FeatureEngineer
        labels = FeatureEngineer.get_feature_importance_labels()

        sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
        names = [labels.get(k, k) for k, _ in sorted_items]
        values = [v for _, v in sorted_items]

        # Colour by feature group
        group_colors = []
        for k, _ in sorted_items:
            if k.startswith("I"):
                group_colors.append(PALETTE["integer"])
            elif k.startswith("C"):
                group_colors.append(PALETTE["categorical"])
            elif k in ("user_click_rate_proxy", "user_freq_proxy"):
                group_colors.append(PALETTE["user"])
            elif "category" in k or "publisher" in k:
                group_colors.append(PALETTE["item"])
            elif "affinity" in k:
                group_colors.append(PALETTE["cross"])
            else:
                group_colors.append(PALETTE["contextual"])

        fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.35)))
        bars = ax.barh(range(len(names)), values, color=group_colors,
                       edgecolor="white", linewidth=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Feature Importance (gain)")
        ax.set_title(f"Top {top_n} Feature Importances", fontsize=12, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

        # Legend for feature groups
        legend_items = [
            mpatches.Patch(color=PALETTE["integer"], label="Integer"),
            mpatches.Patch(color=PALETTE["categorical"], label="Categorical"),
            mpatches.Patch(color=PALETTE["user"], label="User behaviour"),
            mpatches.Patch(color=PALETTE["item"], label="Item/publisher"),
            mpatches.Patch(color=PALETTE["cross"], label="Cross feature"),
        ]
        ax.legend(handles=legend_items, loc="lower right", fontsize=8)

        plt.tight_layout()
        path = self.output_dir / "feature_importance.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Feature importance chart saved → %s", path)
        return path

    def generate_summary_stats(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> dict:
        """
        Generate a summary statistics dict for the demo's metrics panel.
        This dict is loaded by the Streamlit app to populate KPI cards.
        """
        import json

        stats = {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_ctr": round(float(train_df[LABEL_COL].mean()), 4),
            "test_ctr": round(float(test_df[LABEL_COL].mean()), 4),
            "total_features": len(MODEL_FEATURES),
            "engineered_features": len(ENGINEERED_FEATURES),
            "raw_features": len(INTEGER_RAW) + len(CATEGORICAL_RAW),
            "missing_rates": {
                col: round(float(train_df[col].isna().mean()), 4)
                for col in INTEGER_RAW if col in train_df.columns
            },
            "feature_groups": {
                "integer": len(INTEGER_RAW),
                "categorical": len(CATEGORICAL_RAW),
                "engineered": len(ENGINEERED_FEATURES),
            },
        }

        # Save for demo app
        stats_path = self.output_dir / "feature_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info("Summary stats saved → %s", stats_path)
        return stats
