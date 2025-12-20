"""
meridian/config.py
──────────────────
Central configuration for the Meridian platform.

Design decision (senior note):
  All configuration lives in ONE place — a typed dataclass loaded from
  environment variables.  This means:
    • No magic strings scattered across modules.
    • Every parameter is overridable without touching code (12-factor app).
    • Type checkers catch mistakes at import time, not at 3 AM.

  We use stdlib `dataclasses` + `os.environ` instead of Pydantic here so
  that Phase 1 has zero external dependencies beyond the standard library.
  When you wire in FastAPI (Phase 8) you can swap this for pydantic.BaseSettings
  and get free .env parsing, validation, and JSON schema generation.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    """
    Configure root logger with both console and rotating file handlers.

    Senior note: Always configure logging at the application entry point,
    not inside library modules.  Library modules should only do:
        logger = logging.getLogger(__name__)
    and never call basicConfig().  This lets the caller decide the format.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "meridian.log"

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    # Avoid duplicate handlers if called multiple times (e.g. in tests)
    if not root_logger.handlers:
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    return logging.getLogger("meridian")


# ── Configuration dataclass ───────────────────────────────────────────────────

@dataclass
class Config:
    """
    Immutable(ish) platform configuration.

    All fields have defaults so the project works out-of-the-box without
    any .env file.  Production deployments override via environment variables.
    """

    # ── Paths ─────────────────────────────────────────────────────────────────
    project_root: Path = field(default_factory=lambda: Path(__file__).parent)
    data_dir: Path = field(default_factory=lambda: Path("data"))
    raw_data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    processed_data_dir: Path = field(default_factory=lambda: Path("data/processed"))
    features_dir: Path = field(default_factory=lambda: Path("data/features"))
    synthetic_data_dir: Path = field(default_factory=lambda: Path("data/synthetic"))
    log_dir: Path = field(default_factory=lambda: Path("logs"))

    # ── Criteo ────────────────────────────────────────────────────────────────
    criteo_raw_path: Path = field(
        default_factory=lambda: Path("data/raw/criteo/train.txt")
    )
    # How many rows to load during development (None = full dataset)
    criteo_sample_rows: int | None = 500_000

    # ── Attribution window ────────────────────────────────────────────────────
    attribution_window_hours: int = 24

    # ── Temporal split (in "day buckets" — Criteo has no real timestamps,
    #    so we synthesise day labels from row position) ─────────────────────
    train_days: int = 21
    calibration_days: int = 4
    test_days: int = 5

    # ── Feature engineering ───────────────────────────────────────────────────
    feature_hash_dim: int = 100_000   # Hashing trick dimension
    negative_sample_ratio: int = 50   # 1 positive : N negatives

    # ── Reproducibility ───────────────────────────────────────────────────────
    random_seed: int = 42

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "meridian-phase1"

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Coerce string env-var values to correct types and create directories."""
        # Ensure all data directories exist
        for dir_attr in (
            "data_dir",
            "raw_data_dir",
            "processed_data_dir",
            "features_dir",
            "synthetic_data_dir",
            "log_dir",
        ):
            path: Path = getattr(self, dir_attr)
            path.mkdir(parents=True, exist_ok=True)


def load_config() -> Config:
    """
    Build a Config instance from environment variables, falling back to defaults.

    Senior note: We read env vars here rather than at module import time.
    Reading at import time means tests cannot monkey-patch os.environ before
    the config is constructed — a very common source of flaky tests.
    """
    def _path(key: str, default: str) -> Path:
        return Path(os.environ.get(key, default))

    def _int(key: str, default: int) -> int:
        return int(os.environ.get(key, default))

    def _int_or_none(key: str, default: int | None) -> int | None:
        val = os.environ.get(key)
        if val is None:
            return default
        return int(val) if val.strip() else None

    return Config(
        raw_data_dir=_path("RAW_DATA_DIR", "data/raw"),
        processed_data_dir=_path("PROCESSED_DATA_DIR", "data/processed"),
        features_dir=_path("FEATURES_DIR", "data/features"),
        synthetic_data_dir=_path("SYNTHETIC_DATA_DIR", "data/synthetic"),
        log_dir=_path("LOG_DIR", "logs"),
        criteo_raw_path=_path("CRITEO_RAW_PATH", "data/raw/criteo/train.txt"),
        criteo_sample_rows=_int_or_none("CRITEO_SAMPLE_ROWS", 500_000),
        attribution_window_hours=_int("ATTRIBUTION_WINDOW_HOURS", 24),
        train_days=_int("TRAIN_DAYS", 21),
        calibration_days=_int("CALIBRATION_DAYS", 4),
        test_days=_int("TEST_DAYS", 5),
        feature_hash_dim=_int("FEATURE_HASH_DIM", 100_000),
        negative_sample_ratio=_int("NEGATIVE_SAMPLE_RATIO", 50),
        random_seed=_int("RANDOM_SEED", 42),
        mlflow_tracking_uri=os.environ.get(
            "MLFLOW_TRACKING_URI", "http://localhost:5000"
        ),
        mlflow_experiment_name=os.environ.get(
            "MLFLOW_EXPERIMENT_NAME", "meridian-phase1"
        ),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )
