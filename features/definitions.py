"""
features/definitions.py
────────────────────────
Single source of truth for all feature names, groups, and metadata.

PORTFOLIO NOTE:
  This file is the contract between your feature pipeline and your models.
  Every downstream consumer (model training, demo app, monitoring) imports
  from here instead of hard-coding column lists. This is the pattern real
  ML platforms use — one place to add a feature, everything else picks it up.

  In a full production system (Feast, Tecton), this would be a feature
  registry with versioning, lineage, and online/offline parity checks.
  For this portfolio, it's a clean Python module that does the same job
  at 1% of the complexity.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

# ── Raw column names (from Phase 1 output) ────────────────────────────────────

LABEL_COL = "label"
DAY_COL   = "day"
SPLIT_COL = "split"

INTEGER_RAW  = [f"I{i}" for i in range(1, 14)]   # Already log1p-normalised
CATEGORICAL_RAW = [f"C{i}" for i in range(1, 27)] # Already hashed to int32

# ── Engineered feature groups ──────────────────────────────────────────────────
# These are produced by features/engineering.py and used by model training.

# Contextual features derived from the auction itself (no lookup needed)
# Simulated from Criteo row metadata in portfolio; real system reads bid request
CONTEXTUAL_FEATURES = [
    "hour_sin",           # sin(2π × hour/24) — cyclical encoding
    "hour_cos",           # cos(2π × hour/24)
    "is_weekend",         # 0/1
    "day_of_week_sin",    # cyclical
    "day_of_week_cos",
]

# User behavioural aggregates (real system: Flink → Redis, 1h/24h rolling)
# Portfolio: computed from historical Criteo rows grouped by synthetic user proxy
USER_FEATURES = [
    "user_click_rate_proxy",     # Proxy for user CTR (C1 bucket aggregate)
    "user_freq_proxy",           # How often this user-bucket appears
]

# Ad/publisher features
ITEM_FEATURES = [
    "publisher_ctr_proxy",       # Historical CTR for this publisher slot (C2 bucket)
    "category_ctr_proxy",        # Historical CTR for this ad category (C3 bucket)
]

# Cross features: user × ad interaction signal
CROSS_FEATURES = [
    "user_category_affinity",    # user_click_rate_proxy × category_ctr_proxy
]

# All engineered features that go into model training
ENGINEERED_FEATURES = CONTEXTUAL_FEATURES + USER_FEATURES + ITEM_FEATURES + CROSS_FEATURES

# Complete model feature set: raw (already processed by Phase 1) + engineered
MODEL_FEATURES = INTEGER_RAW + CATEGORICAL_RAW + ENGINEERED_FEATURES

# ── Feature metadata (for demo UI and feature catalog) ────────────────────────

@dataclass
class FeatureMeta:
    name: str
    group: Literal["integer", "categorical", "contextual", "user", "item", "cross"]
    description: str
    source: Literal["raw", "engineered"]
    staleness_ok_seconds: int = 86400  # How stale this feature can be before recomputing

FEATURE_CATALOG: list[FeatureMeta] = [
    # Integer features
    *[FeatureMeta(f"I{i}", "integer", f"Criteo integer feature {i} (log1p normalised)", "raw")
      for i in range(1, 14)],
    # Categorical features
    *[FeatureMeta(f"C{i}", "categorical", f"Criteo categorical feature {i} (hashed, dim=100k)", "raw")
      for i in range(1, 27)],
    # Contextual
    FeatureMeta("hour_sin", "contextual", "Cyclical hour-of-day encoding (sin)", "engineered", 3600),
    FeatureMeta("hour_cos", "contextual", "Cyclical hour-of-day encoding (cos)", "engineered", 3600),
    FeatureMeta("is_weekend", "contextual", "Weekend flag", "engineered", 3600),
    FeatureMeta("day_of_week_sin", "contextual", "Cyclical day-of-week (sin)", "engineered", 3600),
    FeatureMeta("day_of_week_cos", "contextual", "Cyclical day-of-week (cos)", "engineered", 3600),
    # User
    FeatureMeta("user_click_rate_proxy", "user", "Proxy CTR for this user cohort", "engineered", 3600),
    FeatureMeta("user_freq_proxy", "user", "Impression frequency for this user cohort", "engineered", 3600),
    # Item
    FeatureMeta("publisher_ctr_proxy", "item", "Historical CTR for this publisher bucket", "engineered", 86400),
    FeatureMeta("category_ctr_proxy", "item", "Historical CTR for this ad category bucket", "engineered", 86400),
    # Cross
    FeatureMeta("user_category_affinity", "cross",
                "User × category interaction: user_ctr × category_ctr", "engineered", 3600),
]

def get_feature_names_by_group(group: str) -> list[str]:
    """Return feature names for a given group. Useful for feature importance analysis."""
    return [f.name for f in FEATURE_CATALOG if f.group == group]

def get_model_feature_count() -> int:
    return len(MODEL_FEATURES)
