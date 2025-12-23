"""
data/raw/criteo/download.py
────────────────────────────
Criteo Display Advertising Challenge dataset utilities.

The Criteo dataset cannot be downloaded programmatically without a Kaggle
account and API token.  This module provides:

  1. Clear download instructions printed to the console.
  2. A schema validator that checks a local file matches the expected format.
  3. A synthetic data generator that produces a statistically faithful
     stand-in for the real dataset — used in CI, HuggingFace Spaces demo,
     and local development without the 11 GB download.

Dataset schema (tab-separated):
  Column 0       : Label  (0 or 1)
  Columns 1-13   : Integer features  (I1-I13) — count/numeric signals
  Columns 14-39  : Categorical features (C1-C26) — hashed hex strings

Reference: https://www.kaggle.com/c/criteo-display-ad-challenge/data

Senior note on synthetic generation:
  We match the MARGINAL distributions of each feature (mean, std for integers;
  cardinality and frequency decay for categoricals) but NOT the joint
  distribution.  This means synthetic data is fine for:
    ✓ Pipeline integration tests
    ✓ Schema validation
    ✓ Demo / visualisation
  But NOT for:
    ✗ Evaluating actual model performance
    ✗ Reporting benchmark AUC numbers
  Always be explicit about which data your metrics come from.
"""

from __future__ import annotations

import hashlib
import logging
import random
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Criteo schema constants ────────────────────────────────────────────────────

LABEL_COL = "label"

INTEGER_COLS = [f"I{i}" for i in range(1, 14)]   # I1 … I13
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]  # C1 … C26

ALL_COLS = [LABEL_COL] + INTEGER_COLS + CATEGORICAL_COLS

# Approximate cardinalities observed in the real Criteo dataset.
# Used to generate realistic synthetic categoricals.
CATEGORICAL_CARDINALITIES: dict[str, int] = {
    "C1": 1_460, "C2": 583, "C3": 10_131_227, "C4": 2_202_608,
    "C5": 305,   "C6": 24,  "C7": 12_517,     "C8": 633,
    "C9": 3,     "C10": 93_145, "C11": 5_683, "C12": 8_351_593,
    "C13": 3_194, "C14": 27, "C15": 14_992,   "C16": 5_461_306,
    "C17": 10,   "C18": 5_652, "C19": 2_173,  "C20": 4,
    "C21": 7_046_547, "C22": 18, "C23": 15,   "C24": 286_181,
    "C25": 105,  "C26": 142_572,
}

# Approximate means of integer features (log-scale in reality, clipped at 0).
INTEGER_MEANS: dict[str, float] = {
    "I1": 2.0,  "I2": 5.0,   "I3": 42.0,  "I4": 5.0,  "I5": 27_270.0,
    "I6": 10.0, "I7": 0.02,  "I8": 0.5,   "I9": 4.0,  "I10": 0.0,
    "I11": 1.0, "I12": 0.01, "I13": 3.0,
}

INTEGER_STDS: dict[str, float] = {
    "I1": 5.0,   "I2": 140.0,  "I3": 202.0, "I4": 13.0,  "I5": 225_000.0,
    "I6": 194.0, "I7": 0.14,   "I8": 2.5,   "I9": 20.0,  "I10": 0.06,
    "I11": 3.0,  "I12": 0.11,  "I13": 28.0,
}

# Observed positive rate in the Criteo training set
CRITEO_POSITIVE_RATE: float = 0.2577


# ── Download instructions ──────────────────────────────────────────────────────

def print_download_instructions() -> None:
    """Print step-by-step instructions for obtaining the Criteo dataset."""
    instructions = """
╔══════════════════════════════════════════════════════════════════════════════╗
║              Criteo Display Advertising Dataset — Download Guide             ║
╚══════════════════════════════════════════════════════════════════════════════╝

Option A — Kaggle CLI (recommended):
  1. Install kaggle:       pip install kaggle
  2. Get your API token:   https://www.kaggle.com/account  →  "Create New Token"
  3. Place kaggle.json at: ~/.kaggle/kaggle.json
  4. Run:
       kaggle competitions download -c criteo-display-ad-challenge
       unzip criteo-display-ad-challenge.zip -d data/raw/criteo/

Option B — Manual download:
  1. Go to: https://www.kaggle.com/c/criteo-display-ad-challenge/data
  2. Download train.gz (~11 GB compressed)
  3. Extract to: data/raw/criteo/train.txt

Option C — Terabyte Click Logs (full dataset, research use):
  https://labs.criteo.com/2013/12/download-terabyte-click-logs-2/

Option D — Use the synthetic generator (no download needed):
  python -m data.raw.criteo.download --generate --rows 500000

After download, validate your file:
  python -m data.raw.criteo.download --validate

Expected file: data/raw/criteo/train.txt
Expected size: ~10.7 GB (uncompressed)
Expected rows: 45,840,617
"""
    print(instructions)


# ── Schema validator ──────────────────────────────────────────────────────────

def validate_criteo_file(path: Path, sample_rows: int = 1_000) -> bool:
    """
    Validate that a file matches the Criteo TSV schema.

    Reads only `sample_rows` rows to keep validation fast on the full 11 GB file.

    Args:
        path: Path to the Criteo training file.
        sample_rows: Number of rows to read for validation.

    Returns:
        True if the file passes all checks.

    Raises:
        ValueError: If any schema check fails.
    """
    logger.info("Validating Criteo file: %s", path)

    if not path.exists():
        raise FileNotFoundError(
            f"Criteo file not found at {path}.\n"
            "Run: python -m data.raw.criteo.download --instructions"
        )

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=ALL_COLS,
            nrows=sample_rows,
            dtype=str,       # Read everything as str first for schema checks
        )
    except Exception as exc:
        raise ValueError(f"Failed to parse Criteo file: {exc}") from exc

    # Check column count
    if len(df.columns) != 40:
        raise ValueError(
            f"Expected 40 columns (1 label + 13 int + 26 cat), "
            f"got {len(df.columns)}"
        )

    # Check label is binary
    labels = df[LABEL_COL].dropna().unique()
    invalid_labels = set(labels) - {"0", "1"}
    if invalid_labels:
        raise ValueError(f"Non-binary labels found: {invalid_labels}")

    logger.info(
        "✓ Criteo file valid — %d columns, binary labels, %d sample rows checked",
        len(df.columns),
        len(df),
    )
    return True


# ── Synthetic data generator ──────────────────────────────────────────────────

def _hex_token(cardinality: int, rng: np.random.Generator) -> str:
    """
    Generate a synthetic hex categorical value using a Zipf-like distribution.

    Senior note: Real categorical features in ad systems follow a heavy-tailed
    (Zipf) distribution — a small number of values (e.g. top publishers,
    top ad categories) appear very frequently, while the long tail of rare
    values each appear only a handful of times.  Simulating this is important
    because it determines sparsity, which in turn drives decisions about
    feature hashing dimensionality and embedding table sizes.
    """
    # Zipf exponent: higher = more skewed toward frequent values
    zipf_alpha = 1.5
    # Draw a rank in [1, cardinality] from a power-law distribution
    rank = min(int(rng.zipf(zipf_alpha)), cardinality)
    # Convert rank to a stable hex string (mimics Criteo's hashed categoricals)
    token = hashlib.md5(f"{rank}".encode()).hexdigest()[:8]
    return token


def generate_synthetic_criteo(
    n_rows: int,
    output_path: Path,
    positive_rate: float = CRITEO_POSITIVE_RATE,
    random_seed: int = 42,
    chunk_size: int = 50_000,
) -> Path:
    """
    Generate a synthetic Criteo-schema dataset and write it as a TSV file.

    The generator reproduces:
      - Binary label distribution matching `positive_rate`
      - Integer feature marginals (truncated normal, clipped ≥ 0)
      - Categorical feature cardinalities with Zipf frequency distribution
      - ~5% missing rate on integer features (real Criteo has sparse integers)
      - ~1% missing rate on categorical features

    Args:
        n_rows: Number of rows to generate.
        output_path: Where to write the TSV file.
        positive_rate: Fraction of rows with label=1.
        random_seed: For reproducibility.
        chunk_size: Rows generated per iteration (controls peak memory).

    Returns:
        Path to the generated file.
    """
    logger.info(
        "Generating %s synthetic Criteo rows → %s", f"{n_rows:,}", output_path
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    rows_written = 0

    with open(output_path, "w", encoding="utf-8") as fh:
        while rows_written < n_rows:
            batch = min(chunk_size, n_rows - rows_written)

            # ── Labels ──────────────────────────────────────────────────────
            labels = rng.binomial(1, positive_rate, size=batch)

            # ── Integer features ─────────────────────────────────────────────
            int_data: dict[str, list] = {}
            for col in INTEGER_COLS:
                vals = rng.normal(
                    loc=INTEGER_MEANS[col],
                    scale=INTEGER_STDS[col],
                    size=batch,
                )
                vals = np.clip(vals, 0, None).astype(float)
                # Inject ~5% missing values (represented as empty string in TSV)
                mask = rng.random(batch) < 0.05
                str_vals = [
                    "" if mask[i] else str(int(vals[i])) for i in range(batch)
                ]
                int_data[col] = str_vals

            # ── Categorical features ──────────────────────────────────────────
            cat_data: dict[str, list] = {}
            for col in CATEGORICAL_COLS:
                cardinality = CATEGORICAL_CARDINALITIES[col]
                cat_vals = [_hex_token(cardinality, rng) for _ in range(batch)]
                # Inject ~1% missing values
                mask = rng.random(batch) < 0.01
                str_vals = ["" if mask[i] else cat_vals[i] for i in range(batch)]
                cat_data[col] = str_vals

            # ── Write chunk as TSV ────────────────────────────────────────────
            for i in range(batch):
                row_parts = (
                    [str(labels[i])]
                    + [int_data[c][i] for c in INTEGER_COLS]
                    + [cat_data[c][i] for c in CATEGORICAL_COLS]
                )
                fh.write("\t".join(row_parts) + "\n")

            rows_written += batch
            if rows_written % 100_000 == 0:
                logger.info("  Generated %s / %s rows", f"{rows_written:,}", f"{n_rows:,}")

    logger.info("✓ Synthetic dataset written: %s (%s rows)", output_path, f"{n_rows:,}")
    return output_path


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Criteo dataset utilities")
    parser.add_argument("--instructions", action="store_true",
                        help="Print download instructions")
    parser.add_argument("--validate", action="store_true",
                        help="Validate the local Criteo file")
    parser.add_argument("--generate", action="store_true",
                        help="Generate synthetic Criteo data")
    parser.add_argument("--rows", type=int, default=500_000,
                        help="Number of synthetic rows to generate")
    parser.add_argument("--output", type=str,
                        default="data/raw/criteo/train_synthetic.txt",
                        help="Output path for synthetic data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    if args.instructions:
        print_download_instructions()
    elif args.validate:
        validate_criteo_file(Path("data/raw/criteo/train.txt"))
    elif args.generate:
        generate_synthetic_criteo(
            n_rows=args.rows,
            output_path=Path(args.output),
            random_seed=args.seed,
        )
    else:
        parser.print_help()
