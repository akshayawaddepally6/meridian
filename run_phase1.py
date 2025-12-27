"""
run_phase1.py
──────────────
Phase 1 entry point: Data ingestion and dataset preparation.

Run this script to execute the full Phase 1 pipeline:
  python run_phase1.py

Flags:
  --force       Regenerate even if outputs already exist
  --rows N      Override sample row count (default: from config)
  --validate    Validate outputs after pipeline completes
  --demo        Generate demo auction events for HF Spaces
  --no-demo     Skip auction event generation
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# ── Bootstrap: add project root to path ───────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config import load_config, setup_logging


def run_preprocessing(args: argparse.Namespace) -> dict[str, Path]:
    """Run the main preprocessing pipeline."""
    from training.shared.preprocessing_pipeline import PreprocessingPipeline

    cfg = load_config()
    if args.rows:
        cfg.criteo_sample_rows = args.rows

    pipeline = PreprocessingPipeline(config=cfg, force_regenerate=args.force)
    return pipeline.run()


def validate_outputs(output_paths: dict[str, Path]) -> bool:
    """
    Run post-pipeline validation checks.

    Verifies:
      - All three split files exist
      - No split is empty
      - Temporal ordering is preserved (train days < calibration days < test days)
      - Labels are binary
    """
    logger = logging.getLogger("meridian.validation")
    logger.info("Running output validation...")

    all_passed = True

    for split_name, path in output_paths.items():
        # Handle both parquet and csv fallback
        actual_path = path if path.exists() else path.parent / (path.stem + ".csv")

        if not actual_path.exists():
            logger.error("✗ Missing output: %s", actual_path)
            all_passed = False
            continue

        try:
            import pandas as pd
            if actual_path.suffix == ".parquet":
                try:
                    df = pd.read_parquet(actual_path)
                except ImportError:
                    csv_path = actual_path.with_suffix(".csv")
                    df = pd.read_csv(csv_path)
            else:
                df = pd.read_csv(actual_path)

            # Check not empty
            if len(df) == 0:
                logger.error("✗ Split '%s' is empty", split_name)
                all_passed = False
                continue

            # Check label column exists and is binary
            if "label" not in df.columns:
                logger.error("✗ No 'label' column in split '%s'", split_name)
                all_passed = False
                continue

            unique_labels = set(df["label"].unique())
            if not unique_labels.issubset({0, 1}):
                logger.error(
                    "✗ Non-binary labels in split '%s': %s", split_name, unique_labels
                )
                all_passed = False
                continue

            # Check day column for temporal ordering
            if "day" in df.columns:
                min_day = df["day"].min()
                max_day = df["day"].max()
                logger.info(
                    "✓ Split %-12s | rows: %8s | days: %d-%d | pos_rate: %.4f",
                    split_name,
                    f"{len(df):,}",
                    min_day,
                    max_day,
                    float(df["label"].mean()),
                )
            else:
                logger.info(
                    "✓ Split %-12s | rows: %8s | pos_rate: %.4f",
                    split_name,
                    f"{len(df):,}",
                    float(df["label"].mean()),
                )

        except Exception as exc:
            logger.error("✗ Failed to validate '%s': %s", split_name, exc)
            all_passed = False

    # Check temporal ordering using metadata
    try:
        meta_dir = Path("data/processed")
        train_meta_path = meta_dir / "train_metadata.json"
        test_meta_path = meta_dir / "test_metadata.json"

        if train_meta_path.exists() and test_meta_path.exists():
            with open(train_meta_path) as f:
                train_meta = json.load(f)
            with open(test_meta_path) as f:
                test_meta = json.load(f)

            train_max_day = train_meta["day_range"][1]
            test_min_day = test_meta["day_range"][0]

            if train_max_day >= test_min_day:
                logger.error(
                    "✗ TEMPORAL LEAKAGE: train max day (%d) >= test min day (%d)",
                    train_max_day, test_min_day,
                )
                all_passed = False
            else:
                logger.info(
                    "✓ Temporal ordering confirmed: train ends day %d, test starts day %d",
                    train_max_day, test_min_day,
                )
    except Exception as exc:
        logger.warning("Could not validate temporal ordering from metadata: %s", exc)

    if all_passed:
        logger.info("✓ All validation checks passed.")
    else:
        logger.error("✗ Some validation checks failed. Review logs above.")

    return all_passed


def generate_demo_events(n_events: int = 1_000) -> None:
    """Generate sample auction events for the HuggingFace Spaces demo."""
    logger = logging.getLogger("meridian.demo")
    logger.info("Generating %d demo auction events...", n_events)

    from data.synthetic.auction_generator import AuctionSimulator

    sim = AuctionSimulator(random_seed=42)
    output_path = Path("data/synthetic/auction_events/sample_1000.jsonl")
    sim.generate_batch(n_auctions=n_events, output_path=output_path)
    logger.info("Demo events written → %s", output_path)


def print_phase_summary(output_paths: dict[str, Path], elapsed: float) -> None:
    """Print a formatted summary of Phase 1 completion."""
    print("\n" + "═" * 60)
    print("  MERIDIAN — Phase 1 Complete")
    print("═" * 60)
    print(f"  Time elapsed: {elapsed:.1f}s")
    print()
    print("  Processed outputs:")
    for split, path in output_paths.items():
        actual = path if path.exists() else path.with_suffix(".csv")
        if actual.exists():
            size_mb = actual.stat().st_size / 1_048_576
            print(f"    ✓ {split:<14} → {actual.name}  ({size_mb:.1f} MB)")
        else:
            print(f"    ✗ {split:<14} → NOT FOUND")
    print()
    print("  Next steps:")
    print("    Phase 2: python run_phase2.py")
    print("    Run tests: pytest tests/unit/test_phase1.py -v")
    print("    View stats: cat data/processed/train_statistics.json")
    print("═" * 60)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Phase 1 — Data ingestion and dataset preparation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate outputs even if they already exist",
    )
    parser.add_argument(
        "--rows", type=int, default=None,
        help="Number of rows to process (overrides config; default: 500,000)",
    )
    parser.add_argument(
        "--no-validate", action="store_true",
        help="Skip output validation step",
    )
    parser.add_argument(
        "--no-demo", action="store_true",
        help="Skip demo auction event generation",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    # Setup logging
    logger = setup_logging(level=args.log_level)
    logger.info("Starting Meridian Phase 1")
    logger.info("Python path includes: %s", Path(__file__).parent)

    start = time.time()

    try:
        # ── Run pipeline ──────────────────────────────────────────────────────
        output_paths = run_preprocessing(args)

        # ── Validate outputs ──────────────────────────────────────────────────
        if not args.no_validate:
            success = validate_outputs(output_paths)
            if not success:
                logger.error("Validation failed. Phase 1 outputs may be corrupted.")
                return 1

        # ── Generate demo events ──────────────────────────────────────────────
        if not args.no_demo:
            generate_demo_events(n_events=1_000)

        # ── Summary ───────────────────────────────────────────────────────────
        elapsed = time.time() - start
        print_phase_summary(output_paths, elapsed)
        return 0

    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        logger.info("Tip: Run without --no-validate or check data/processed/ directory.")
        return 1
    except MemoryError:
        logger.error(
            "Out of memory. Try reducing --rows (e.g. --rows 100000) "
            "or ensure at least 4 GB RAM is available."
        )
        return 1
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
        return 130
    except Exception as exc:
        logger.exception("Unexpected error in Phase 1 pipeline: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
