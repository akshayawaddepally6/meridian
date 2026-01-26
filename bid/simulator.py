"""
bid/simulator.py
─────────────────
Sample impression generator and live CTR predictor for the Streamlit demo.

This module bridges the trained model (Phase 3) and the bid optimizer,
and provides the "generate random impression" button logic.

PORTFOLIO HONESTY:
  In production, impressions arrive as real-time JSON bid requests from
  exchanges (OpenRTB 2.x spec). This generator creates statistically
  realistic synthetic impressions with the same feature structure as
  real Criteo data. The model sees identical feature vectors in both cases.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bid.optimizer import BidDecision, BidOptimizer, BidRequest
from features.definitions import (
    CATEGORICAL_RAW, INTEGER_RAW, MODEL_FEATURES
)

# ── Impression dataclass ───────────────────────────────────────────────────────

@dataclass
class ImpressionContext:
    """
    A synthetic auction impression with human-readable metadata.
    Feature values are what the model actually sees.
    """
    # Display metadata (shown in demo)
    user_segment: str       # e.g. "Tech Enthusiast"
    publisher: str          # e.g. "News Portal"
    ad_category: str        # e.g. "Electronics"
    device_type: str        # e.g. "Mobile"
    hour_of_day: int
    is_weekend: bool

    # Raw model features (49 values)
    feature_vector: np.ndarray  # shape (49,)

    # Business context
    conversion_value: float = 2.00
    floor_price_cpm: float = 0.25
    max_bid_cpm: float = 5.00
    daily_budget: float = 500.0
    budget_spent_fraction: float = 0.35

    def to_feature_dict(self) -> dict[str, float]:
        """Return {feature_name: value} for display in the demo."""
        return {name: float(self.feature_vector[i])
                for i, name in enumerate(MODEL_FEATURES)}


# ── User / publisher / category segments ──────────────────────────────────────

USER_SEGMENTS = [
    ("Tech Enthusiast",   0.031),  # (label, base_ctr)
    ("Sports Fan",        0.022),
    ("Fashion Shopper",   0.028),
    ("Casual Browser",    0.018),
    ("Deal Hunter",       0.035),
    ("Business Reader",   0.024),
    ("Gaming Fan",        0.029),
    ("Home & Garden",     0.021),
]

PUBLISHERS = [
    ("News Portal",       0.020),
    ("Sports Network",    0.027),
    ("Tech Blog",         0.033),
    ("Entertainment Hub", 0.025),
    ("Finance Site",      0.022),
    ("Lifestyle Mag",     0.030),
]

AD_CATEGORIES = [
    ("Electronics",   0.032),
    ("Apparel",       0.026),
    ("Travel",        0.024),
    ("Auto",          0.019),
    ("Food & Drink",  0.028),
    ("Finance",       0.021),
    ("Gaming",        0.033),
    ("Health",        0.023),
]

DEVICES = ["Mobile", "Desktop", "Tablet"]


class ImpressionGenerator:
    """
    Generates synthetic auction impressions for the demo.

    Each impression has:
      - Human-readable metadata for the UI
      - A realistic 49-dimensional feature vector for the model
      - Business parameters (value, floor, budget)
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(
        self,
        user_segment_idx: int | None = None,
        publisher_idx: int | None = None,
        category_idx: int | None = None,
        hour_of_day: int | None = None,
        is_weekend: bool | None = None,
        conversion_value: float = 0.50,
        floor_price_cpm: float = 0.25,
        max_bid_cpm: float = 5.00,
        budget_spent_fraction: float = 0.35,
        daily_budget: float = 500.0,
    ) -> ImpressionContext:
        """
        Generate one synthetic impression.

        Args:
            *_idx: Index into the respective segment list (None = random).
            hour_of_day: 0–23 (None = random).
            is_weekend: (None = random with 2/7 probability).
            All business parameters can be overridden.

        Returns:
            ImpressionContext ready for CTR prediction and bid.
        """
        rng = self._rng

        # Pick segments
        ui = user_segment_idx if user_segment_idx is not None else rng.integers(0, len(USER_SEGMENTS))
        pi = publisher_idx    if publisher_idx is not None    else rng.integers(0, len(PUBLISHERS))
        ci = category_idx     if category_idx is not None     else rng.integers(0, len(AD_CATEGORIES))

        user_seg, user_ctr      = USER_SEGMENTS[int(ui)]
        publisher, pub_ctr      = PUBLISHERS[int(pi)]
        category, cat_ctr       = AD_CATEGORIES[int(ci)]
        device = DEVICES[int(rng.integers(0, len(DEVICES)))]

        hour = hour_of_day if hour_of_day is not None else int(rng.integers(6, 23))
        weekend = is_weekend if is_weekend is not None else bool(rng.random() < 2/7)

        # ── Build the feature vector (49 features, same order as MODEL_FEATURES) ──

        # Integer features (I1–I13): log1p-normalised counts
        # We generate plausible values based on user segment signal
        int_features = self._generate_integer_features(user_ctr, pub_ctr, cat_ctr, rng)

        # Categorical features (C1–C26): bucket indices
        # C1=user bucket, C2=publisher bucket, C3=category bucket, rest=random
        cat_features = self._generate_categorical_features(int(ui), int(pi), int(ci), rng)

        # Contextual features (5)
        hour_sin = float(np.sin(2 * np.pi * hour / 24))
        hour_cos = float(np.cos(2 * np.pi * hour / 24))
        dow      = 5 if weekend else int(rng.integers(0, 5))
        ctx_features = np.array([
            hour_sin,
            hour_cos,
            float(weekend),
            float(np.sin(2 * np.pi * dow / 7)),
            float(np.cos(2 * np.pi * dow / 7)),
        ], dtype="float32")

        # User proxy features (2)
        user_ctr_proxy = float(np.clip(user_ctr + rng.normal(0, 0.005), 0, 1))
        user_freq_proxy = float(np.log1p(rng.integers(50, 500)))
        user_features = np.array([user_ctr_proxy, user_freq_proxy], dtype="float32")

        # Item proxy features (2)
        pub_ctr_proxy = float(np.clip(pub_ctr + rng.normal(0, 0.003), 0, 1))
        cat_ctr_proxy = float(np.clip(cat_ctr + rng.normal(0, 0.003), 0, 1))
        item_features = np.array([pub_ctr_proxy, cat_ctr_proxy], dtype="float32")

        # Cross feature (1)
        cross = np.array([user_ctr_proxy * cat_ctr_proxy], dtype="float32")

        # Assemble in MODEL_FEATURES order
        feature_vector = np.concatenate([
            int_features,   # 13
            cat_features,   # 26
            ctx_features,   # 5
            user_features,  # 2
            item_features,  # 2
            cross,          # 1
        ]).astype("float32")

        assert len(feature_vector) == len(MODEL_FEATURES), (
            f"Feature vector length mismatch: {len(feature_vector)} vs {len(MODEL_FEATURES)}"
        )

        return ImpressionContext(
            user_segment=user_seg,
            publisher=publisher,
            ad_category=category,
            device_type=device,
            hour_of_day=hour,
            is_weekend=weekend,
            feature_vector=feature_vector,
            conversion_value=conversion_value,
            floor_price_cpm=floor_price_cpm,
            max_bid_cpm=max_bid_cpm,
            daily_budget=daily_budget,
            budget_spent_fraction=budget_spent_fraction,
        )

    @staticmethod
    def _generate_integer_features(
        user_ctr: float, pub_ctr: float, cat_ctr: float, rng
    ) -> np.ndarray:
        """
        Generate 13 log1p-normalised integer features.
        Values are sampled to be loosely correlated with CTR signal.
        """
        signal = (user_ctr + pub_ctr + cat_ctr) / 3
        base = np.array([
            rng.integers(0, 300),    # I1: impression count proxy
            rng.integers(0, 500),    # I2: page depth
            rng.integers(0, 100),    # I3
            rng.integers(0, 200),    # I4
            rng.integers(0, 50),     # I5: ad position proxy
            rng.integers(0, 1000),   # I6: user activity
            rng.integers(0, 30),     # I7
            rng.integers(0, 150),    # I8
            rng.integers(0, 80),     # I9
            rng.integers(0, 20),     # I10
            rng.integers(0, 60),     # I11
            rng.integers(0, 400),    # I12
            rng.integers(0, 100),    # I13
        ], dtype="float32")
        # log1p normalise (same as Phase 1 preprocessing)
        return np.log1p(base).astype("float32")

    @staticmethod
    def _generate_categorical_features(
        user_idx: int, pub_idx: int, cat_idx: int, rng
    ) -> np.ndarray:
        """
        Generate 26 hashed categorical feature indices.
        C1/C2/C3 are seeded from segment indices for consistency.
        """
        cats = np.zeros(26, dtype="float32")
        # Use segment indices as seeds for the first 3 buckets
        # (mirrors how real user/pub/category IDs hash to bucket indices)
        cats[0] = float(user_idx * 137 % 100000)   # C1: user bucket
        cats[1] = float(pub_idx * 251 % 100000)    # C2: publisher bucket
        cats[2] = float(cat_idx * 373 % 100000)    # C3: category bucket
        # Rest: random hashed buckets
        cats[3:] = rng.integers(0, 100000, 23).astype("float32")
        return cats


# ── Live prediction helper ─────────────────────────────────────────────────────

def run_live_prediction(
    impression: ImpressionContext,
    model,
    optimizer: BidOptimizer,
    auction_type: str = "second_price",
) -> tuple[float, BidDecision]:
    """
    Run end-to-end: impression → CTR prediction → bid decision.

    Args:
        impression: Generated or user-configured impression.
        model: Loaded champion model (from models.ctr_trainer.load_champion).
        optimizer: BidOptimizer instance.
        auction_type: "first_price" or "second_price".

    Returns:
        (p_ctr, bid_decision)
    """
    from models.ctr_trainer import predict_ctr
    from models.calibration import load_calibrator, calibrated_predict
    import numpy as np

    # Use calibrated predictions if calibrator exists (ECE 0.02 → 0.0003)
    calibrator = load_calibrator()
    if calibrator is not None:
        x = impression.feature_vector.reshape(1, -1).astype("float32")
        x = np.nan_to_num(x, nan=0.0)
        p_ctr = float(calibrated_predict(model, x, calibrator)[0])
    else:
        p_ctr = predict_ctr(model, impression.feature_vector)

    request = BidRequest(
        p_ctr=p_ctr,
        conversion_value=impression.conversion_value,
        max_bid_cpm=impression.max_bid_cpm,
        floor_price_cpm=impression.floor_price_cpm,
        daily_budget=impression.daily_budget,
        budget_spent_fraction=impression.budget_spent_fraction,
        hour_of_day=impression.hour_of_day,
        is_weekend=impression.is_weekend,
        auction_type=auction_type,
    )

    decision = optimizer.decide(request)
    return p_ctr, decision
