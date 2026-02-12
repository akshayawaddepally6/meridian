#!/usr/bin/env python3
"""
demo_check.py
──────────────
Pre-flight validator. Run this before deploying to HuggingFace Spaces
or presenting the demo. Checks every artifact, import, and data path.

Usage:
  python demo_check.py          # Full check
  python demo_check.py --quick  # Skip heavy model load test

Exit code 0 = ready to deploy. Exit code 1 = fix the listed issues.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

PASS = "  ✓"
FAIL = "  ✗"
WARN = "  ⚠"


def check(label: str, ok: bool, detail: str = "") -> bool:
    symbol = PASS if ok else FAIL
    line = f"{symbol}  {label}"
    if detail:
        line += f"  [{detail}]"
    print(line)
    return ok


def section(title: str) -> None:
    print(f"\n{'─'*52}")
    print(f"  {title}")
    print(f"{'─'*52}")


def main(quick: bool = False) -> int:
    print("\n" + "═"*52)
    print("  MERIDIAN — Pre-flight Check")
    print("═"*52)

    passed = 0
    failed = 0

    def record(ok: bool) -> bool:
        nonlocal passed, failed
        if ok:
            passed += 1
        else:
            failed += 1
        return ok

    # ── 1. Required files ──────────────────────────────────────────────────
    section("Required Files")

    required = {
        "app.py":                              "Streamlit entry point",
        "requirements.txt":                    "HF Spaces dependencies",
        "models/artifacts/champion_hgb.joblib":"Trained CTR model",
        "models/artifacts/champion_hgb_meta.json": "Model metadata",
        "models/artifacts/feature_importances.json": "Feature importances",
        "models/artifacts/calibrator.joblib":  "Probability calibrator",
        "models/artifacts/calibrator_meta.json": "Calibration metrics",
        "models/evaluation/model_comparison.json": "Evaluation metrics",
        "features/store/user_stats.csv":       "User CTR statistics",
        "features/store/publisher_stats.csv":  "Publisher CTR statistics",
        "features/store/category_stats.csv":   "Category CTR statistics",
        "features/store/meta.json":            "Feature store metadata",
        "demo/charts/feature_stats.json":      "Feature statistics",
    }

    for path, desc in required.items():
        p = ROOT / path
        record(check(f"{path}", p.exists(), desc if not p.exists() else f"{p.stat().st_size//1024}KB"))

    # ── 2. Demo charts ─────────────────────────────────────────────────────
    section("Demo Charts (PNG)")

    expected_charts = [
        "label_distribution.png", "feature_breakdown.png",
        "integer_distributions.png", "engineered_distributions.png",
        "cross_feature_affinity.png", "ctr_stability.png",
        "missing_rates.png", "roc_curves.png", "pr_curves.png",
        "calibration_curves.png", "calibration_comparison.png",
        "score_distributions.png", "model_comparison.png",
        "feature_importance.png",
    ]
    chart_dir = ROOT / "demo/charts"
    for name in expected_charts:
        p = chart_dir / name
        record(check(f"demo/charts/{name}", p.exists()))

    # ── 3. Python imports ──────────────────────────────────────────────────
    section("Python Imports")

    imports = [
        ("numpy",          "import numpy"),
        ("pandas",         "import pandas"),
        ("sklearn",        "import sklearn"),
        ("joblib",         "import joblib"),
        ("matplotlib",     "import matplotlib"),
        ("PIL/Pillow",     "from PIL import Image"),
        ("features.definitions", "from features.definitions import MODEL_FEATURES"),
        ("features.engineering", "from features.engineering import FeatureEngineer"),
        ("models.ctr_trainer",   "from models.ctr_trainer import load_champion"),
        ("models.calibration",   "from models.calibration import load_calibrator"),
        ("bid.optimizer",        "from bid.optimizer import BidOptimizer, BidRequest"),
        ("bid.simulator",        "from bid.simulator import ImpressionGenerator"),
    ]

    for label, stmt in imports:
        try:
            exec(stmt)
            record(check(label, True))
        except ImportError as e:
            record(check(label, False, str(e)))
        except Exception as e:
            record(check(label, False, str(e)[:60]))

    # Warn about optional
    for pkg in ["streamlit", "plotly"]:
        try:
            __import__(pkg)
            print(f"{PASS}  {pkg}  [installed]")
        except ImportError:
            print(f"{WARN}  {pkg}  [not installed — install before running app]")

    # ── 4. Model + calibrator load ─────────────────────────────────────────
    section("Model Artifacts")

    try:
        from models.ctr_trainer import load_champion
        model, meta = load_champion()
        record(check("Champion model loads", True, meta.get("model_type", "?")))
    except Exception as e:
        record(check("Champion model loads", False, str(e)[:60]))
        model = None

    try:
        from models.calibration import load_calibrator
        cal = load_calibrator()
        record(check("Calibrator loads", cal is not None))
        if cal is not None:
            meta_path = ROOT / "models/artifacts/calibrator_meta.json"
            if meta_path.exists():
                cmeta = json.loads(meta_path.read_text())
                print(f"       ECE before={cmeta['ece_before']:.4f}  after={cmeta['ece_after']:.4f}")
    except Exception as e:
        record(check("Calibrator loads", False, str(e)[:60]))
        cal = None

    # ── 5. End-to-end inference ────────────────────────────────────────────
    section("End-to-End Inference")

    if not quick and model is not None:
        try:
            import numpy as np
            from bid.simulator import ImpressionGenerator, run_live_prediction
            from bid.optimizer import BidOptimizer

            gen = ImpressionGenerator(seed=42)
            opt = BidOptimizer()
            imp = gen.generate()
            t0 = time.time()
            p_ctr, decision = run_live_prediction(imp, model, opt)
            latency_ms = (time.time() - t0) * 1000

            ok = 0 <= p_ctr <= 1 and decision.bid_cpm >= 0
            record(check(
                f"Inference: {imp.user_segment} → pCTR={p_ctr:.3%} bid=${decision.bid_cpm:.4f}",
                ok, f"{latency_ms:.1f}ms"
            ))

            # Test all segment combos don't crash
            errors_inf = 0
            for ui in range(8):
                for pi in range(6):
                    try:
                        imp2 = gen.generate(user_segment_idx=ui, publisher_idx=pi)
                        p2, d2 = run_live_prediction(imp2, model, opt)
                        assert 0 <= p2 <= 1
                    except Exception:
                        errors_inf += 1
            record(check("All 48 segment combos valid", errors_inf == 0,
                         f"{errors_inf} errors" if errors_inf else ""))
        except Exception as e:
            record(check("End-to-end inference", False, str(e)[:60]))
    else:
        print(f"  (skipped — use without --quick for full inference test)")

    # ── 6. JSON artifacts valid ────────────────────────────────────────────
    section("JSON Content Validation")

    json_checks = [
        ("models/evaluation/model_comparison.json", lambda d: isinstance(d, list) and len(d) >= 2),
        ("demo/charts/feature_stats.json",          lambda d: "total_features" in d),
        ("models/artifacts/champion_hgb_meta.json", lambda d: "metrics" in d),
    ]
    for path, validator in json_checks:
        try:
            data = json.loads((ROOT / path).read_text())
            record(check(path, validator(data)))
        except Exception as e:
            record(check(path, False, str(e)[:50]))

    # ── 7. HF Spaces structure ─────────────────────────────────────────────
    section("Hugging Face Spaces Readiness")

    hf_checks = [
        ("README.md exists at root",        (ROOT / "README.md").exists()),
        ("requirements.txt at root",         (ROOT / "requirements.txt").exists()),
        ("app.py at root",                   (ROOT / "app.py").exists()),
    ]
    # Check README has HF front matter
    readme = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
    hf_checks.append(("README.md has HF front matter (---)", readme.startswith("---")))
    hf_checks.append(("README.md has sdk: streamlit",        "sdk: streamlit" in readme))
    hf_checks.append(("README.md has app_file: app.py",      "app_file: app.py" in readme))

    for label, ok in hf_checks:
        record(check(label, ok))

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'═'*52}")
    total = passed + failed
    if failed == 0:
        print(f"  ✓ READY TO DEPLOY  ({passed}/{total} checks passed)")
        print(f"\n  Run:  streamlit run app.py")
    else:
        print(f"  ✗ NOT READY  ({failed} issue{'s' if failed > 1 else ''} to fix)")
        print(f"  Passed: {passed}/{total}")
        print(f"\n  Fix the ✗ items above, then re-run: python demo_check.py")
    print("═"*52)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Skip heavy inference test")
    args = parser.parse_args()
    sys.exit(main(quick=args.quick))
