"""
run_phase2.py
──────────────
Phase 2 entry point: Feature engineering pipeline.

What this does:
  1. Loads the Phase 1 processed CSVs (train / calibration / test)
  2. Fits feature aggregation stats on train only (no leakage)
  3. Transforms all three splits to add engineered features
  4. Saves model-ready datasets to features/dataset/
  5. Generates all analysis charts for the demo app
  6. Saves feature statistics for the demo dashboard

Run:
  python run_phase2.py

After this, run:
  python run_phase3.py   (CTR model training)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config, setup_logging


def load_splits(cfg) -> tuple:
    """Load Phase 1 processed CSVs."""
    import pandas as pd

    splits = {}
    for name in ("train", "calibration", "test"):
        # Try parquet first, fall back to CSV
        parquet = cfg.processed_data_dir / f"criteo_{name}.parquet"
        csv = cfg.processed_data_dir / f"criteo_{name}.csv"

        if parquet.exists():
            splits[name] = pd.read_parquet(parquet)
        elif csv.exists():
            splits[name] = pd.read_csv(csv)
        else:
            raise FileNotFoundError(
                f"Phase 1 output not found: {csv}\n"
                "Run Phase 1 first: python run_phase1.py"
            )
        logger.info("Loaded %s: %s rows", name, f"{len(splits[name]):,}")

    return splits["train"], splits["calibration"], splits["test"]


def save_engineered(df, name: str, output_dir: Path) -> Path:
    """Save engineered DataFrame, parquet preferred, CSV fallback."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = output_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path
    except Exception:
        path = output_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        return path


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Meridian Phase 2 — Feature Engineering")
    parser.add_argument("--force", action="store_true", help="Rerun even if outputs exist")
    parser.add_argument("--no-charts", action="store_true", help="Skip chart generation")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    global logger
    logger = setup_logging(level=args.log_level)
    cfg = load_config()

    output_dir = Path("features/dataset")
    chart_dir = Path("demo/charts")

    # Check if already done
    if not args.force and (output_dir / "train.csv").exists():
        logger.info("Phase 2 outputs already exist. Use --force to rerun.")
        print("\n✓ Phase 2 already complete. Outputs in features/dataset/")
        return 0

    start = time.time()
    logger.info("=" * 55)
    logger.info("MERIDIAN Phase 2 — Feature Engineering")
    logger.info("=" * 55)

    # ── Step 1: Load Phase 1 outputs ──────────────────────────────────────────
    logger.info("Step 1: Loading Phase 1 processed splits...")
    train_df, calib_df, test_df = load_splits(cfg)

    # ── Step 2: Fit feature engineer on train only ────────────────────────────
    logger.info("Step 2: Fitting feature statistics on training split...")
    from features.engineering import FeatureEngineer
    engineer = FeatureEngineer(stats_dir=Path("features/store"))
    train_eng = engineer.fit_transform(train_df)

    # ── Step 3: Transform calibration and test ────────────────────────────────
    logger.info("Step 3: Transforming calibration and test splits...")
    calib_eng  = engineer.transform(calib_df, "calibration")
    test_eng   = engineer.transform(test_df,  "test")

    # ── Step 4: Save engineered datasets ─────────────────────────────────────
    logger.info("Step 4: Saving engineered datasets...")
    paths = {
        "train":       save_engineered(train_eng, "train",       output_dir),
        "calibration": save_engineered(calib_eng, "calibration", output_dir),
        "test":        save_engineered(test_eng,  "test",        output_dir),
    }

    # Save a small sample for quick inspection
    train_eng.head(500).to_csv(output_dir / "train_sample.csv", index=False)

    # ── Step 5: Generate charts ───────────────────────────────────────────────
    if not args.no_charts:
        logger.info("Step 5: Generating analysis charts for demo...")
        from features.analysis import FeatureAnalyzer
        analyzer = FeatureAnalyzer(output_dir=chart_dir)
        chart_paths = analyzer.run_all(train_df=train_eng, test_df=test_eng)
        stats = analyzer.generate_summary_stats(train_eng, test_eng)
        logger.info("Generated %d charts", len(chart_paths))
    else:
        stats = {}

    # ── Step 6: Save pipeline metadata ───────────────────────────────────────
    elapsed = time.time() - start
    meta = {
        "phase": "phase2_feature_engineering",
        "elapsed_seconds": round(elapsed, 1),
        "train_rows": len(train_eng),
        "calibration_rows": len(calib_eng),
        "test_rows": len(test_eng),
        "total_features": len([c for c in train_eng.columns if c not in ("label","day","split")]),
        "outputs": {k: str(v) for k, v in paths.items()},
        "feature_stats": stats,
    }
    with open(output_dir / "phase2_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  MERIDIAN — Phase 2 Complete")
    print("═" * 55)
    print(f"  Time: {elapsed:.1f}s")
    print()
    print("  Engineered datasets:")
    for name, path in paths.items():
        actual = path if path.exists() else path.with_suffix(".csv")
        if actual.exists():
            size_kb = actual.stat().st_size / 1024
            print(f"    ✓ {name:<14} → {actual.name} ({size_kb:.0f} KB)")
    print()
    print("  Feature store:")
    for f in Path("features/store").glob("*.csv"):
        print(f"    ✓ {f.name}")
    if not args.no_charts:
        print()
        print("  Demo charts:")
        for p in sorted(chart_dir.glob("*.png")):
            print(f"    ✓ {p.name}")
    print()
    print("  Next: python run_phase3.py   (CTR model training)")
    print("═" * 55)
    return 0


if __name__ == "__main__":
    sys.exit(main())
