"""
run_phase3.py
──────────────
Phase 3 entry point: CTR model training.

Run:
  python run_phase3.py

Flags:
  --force         Retrain even if artifacts already exist
  --no-charts     Skip chart generation (faster)
  --log-level     DEBUG | INFO | WARNING
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Meridian Phase 3 — CTR Model Training")
    parser.add_argument("--force",     action="store_true", help="Retrain even if model exists")
    parser.add_argument("--no-charts", action="store_true", help="Skip chart generation")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logger = setup_logging(level=args.log_level)

    # Check Phase 2 prerequisites
    if not Path("features/dataset/train.csv").exists():
        logger.error("Phase 2 outputs not found. Run: python run_phase2.py")
        return 1

    # Skip if already trained
    artifact = Path("models/artifacts/champion_hgb.joblib")
    if artifact.exists() and not args.force:
        logger.info("Model already trained. Use --force to retrain.")
        meta = json.loads(Path("models/artifacts/champion_hgb_meta.json").read_text())
        _print_summary(meta["metrics"], {}, already_done=True)
        return 0

    # Run training
    from models.ctr_trainer import CTRTrainer
    trainer = CTRTrainer()
    results = trainer.run()

    _print_summary(results["champion"], results["baseline"])
    return 0


def _print_summary(champion: dict, baseline: dict, already_done: bool = False) -> None:
    print("\n" + "═" * 58)
    if already_done:
        print("  MERIDIAN — Phase 3 already complete (use --force to retrain)")
    else:
        print("  MERIDIAN — Phase 3 Complete: CTR Model Training")
    print("═" * 58)

    if baseline:
        print(f"\n  Baseline (Logistic Regression):")
        print(f"    AUC-ROC:  {baseline.get('auc_roc', '–')}")
        print(f"    Log-loss: {baseline.get('log_loss', '–')}")
        print(f"    Train time: {baseline.get('train_seconds', '–')}s")

    print(f"\n  Champion (HistGradientBoosting):")
    print(f"    AUC-ROC:  {champion.get('auc_roc', '–')}")
    print(f"    AUC-PR:   {champion.get('auc_pr', '–')}")
    print(f"    Log-loss: {champion.get('log_loss', '–')}")
    print(f"    Brier:    {champion.get('brier', '–')}")
    print(f"    ECE:      {champion.get('ece', '–')}")

    if baseline:
        lift = champion.get("auc_roc", 0) - baseline.get("auc_roc", 0)
        print(f"\n  AUC-ROC lift over baseline: +{lift:.4f}")

    print(f"\n  Saved artifacts:")
    for p in sorted(Path("models/artifacts").glob("*")):
        print(f"    ✓ {p.name}")

    print(f"\n  Demo charts:")
    for p in sorted(Path("demo/charts").glob("*.png")):
        print(f"    ✓ {p.name}")

    print(f"\n  Next: python run_phase4.py   (bid optimizer + demo assembly)")
    print("═" * 58)


if __name__ == "__main__":
    sys.exit(main())
