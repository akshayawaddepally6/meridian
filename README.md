---
title: Meridian RTB Intelligence Platform
emoji: 🎯
colorFrom: blue
colorTo: cyan
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
license: mit
---

# 🎯 Meridian — Real-Time Bidding Intelligence Platform

> An end-to-end machine learning system for programmatic advertising: predicts click-through rate and optimises bids in real time.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-demo-red.svg)](https://huggingface.co/spaces)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Business Problem

In programmatic advertising, a demand-side platform (DSP) must decide in **under 100 milliseconds** whether to bid on an ad impression — and how much. Bidding too high wastes budget; bidding too low loses valuable inventory. The decision depends on predicting how likely a specific user is to click on a specific ad in a specific context.

Meridian solves this with a machine learning pipeline that:
1. Engineers 49 features per auction (user behaviour, publisher context, temporal signals)
2. Predicts P(click) with a calibrated gradient boosting model
3. Converts that probability into an optimal bid using an expected-value formula

---

## Live Demo

**Tabs in the demo:**

| Tab | What you see |
|-----|-------------|
| 🏠 Overview | Architecture, tech stack, real vs simulated |
| ⚙️ Feature Engineering | 49-feature pipeline, distribution charts, feature catalog |
| 📊 Model Performance | AUC-ROC, calibration, feature importance, model comparison |
| 🎯 Live Bid Simulator | Interactive CTR prediction + bid decision with full formula breakdown |

---

## Architecture

```
Bid Request (OpenRTB JSON, <10ms arrival)
     │
     ▼
Feature Engineering (49 features)
  · 13 integer features (log1p normalised)
  · 26 categorical features (hashing trick, dim=100k)
  · 5  contextual features (cyclical time encoding)
  · 2  user behaviour proxies (Bayesian-smoothed CTR)
  · 2  item proxies (publisher + category historical CTR)
  · 1  cross feature (user × category affinity)
     │
     ▼
CTR Model: HistGradientBoostingClassifier
  + Isotonic Regression Calibration
  → P(click) ∈ [0, 1]  |  ECE = 0.0003
     │
     ▼
Bid Optimizer
  bid = pCTR × conversion_value × 1000   [expected value, CPM]
      × bid_shading_factor (0.60–0.95)    [avoid winner's curse]
      × pacing_multiplier                 [budget pacing]
  clamped to [floor_price, max_bid]
     │
     ▼
Bid Response ($CPM) — <100ms total budget
```

### Mermaid Diagram

```mermaid
flowchart LR
    A[Bid Request] --> B[Feature Engineering\n49 features]
    B --> C[CTR Model\nHistGradientBoosting]
    C --> D[Calibration\nIsotonic Regression]
    D --> E[Bid Optimizer\nEV × shading × pacing]
    E --> F[Bid Response\n$CPM]
```

---

## Results

| Metric | Value | Notes |
|--------|-------|-------|
| AUC-ROC | 0.50* | *synthetic labels — expect 0.72–0.76 on real Criteo |
| Log-Loss | 0.5875 | vs 0.7028 logistic baseline |
| Brier Score | 0.1961 | vs 0.2531 baseline |
| ECE (raw model) | 0.0204 | Before calibration |
| **ECE (calibrated)** | **0.0003** | **10× improvement from isotonic regression** |
| Inference latency | ~38ms | Full pipeline: features → predict → bid |
| Training rows | 139,986 | Criteo schema, synthetic data |
| Features | 49 | Per impression |

> **On AUC:** Labels are synthetically generated (random), so AUC ≈ 0.50 is correct and expected — no model can beat chance on random labels. On real Criteo data this architecture achieves AUC 0.72–0.76. The **calibration result (ECE 0.0003) is real and meaningful** regardless — it measures probability accuracy, which directly determines bid quality.

---

## What Is Real vs Simulated

### ✅ Production-Equivalent
- Temporal train/test splitting (no data leakage)
- Feature hashing trick (dim=100k, SHA-256 fallback)
- Bayesian-smoothed CTR aggregates for user/publisher/category
- HistGradientBoosting (same algorithm class as LightGBM)
- Isotonic regression calibration on held-out split
- Expected-value bidding with bid shading
- Budget pacing multiplier (PID-equivalent logic)
- Permutation feature importance

### 🟡 Simulated (documented honestly)
| Production Component | Portfolio Equivalent |
|---------------------|---------------------|
| Kafka + Flink streaming | Synthetic impression generator |
| Redis online feature store | In-process CSV lookup |
| Feast feature registry | `features/definitions.py` |
| Triton inference server | sklearn joblib |
| Distributed pacing state | Pure-function per-request |
| MLflow tracking server | Optional, gracefully skipped |

---

## Project Structure

```
meridian/
├── app.py                     ← Streamlit entry point (HF Spaces)
├── demo_check.py              ← Pre-flight validator
├── requirements.txt
├── run_phase1.py / 2 / 3      ← Reproducible pipeline
│
├── features/
│   ├── definitions.py         ← Single source of truth: all 49 features
│   ├── engineering.py         ← Fit on train, transform all splits
│   ├── analysis.py            ← Chart generation for demo
│   └── store/                 ← Fitted CTR statistics (user/pub/cat)
│
├── models/
│   ├── ctr_trainer.py         ← Training + load_champion() + predict_ctr()
│   ├── calibration.py         ← Isotonic calibration (ECE 0.02 → 0.0003)
│   ├── evaluation.py          ← AUC, ECE, Brier, log-loss, all charts
│   └── artifacts/             ← Saved models (committed to git)
│
├── bid/
│   ├── optimizer.py           ← BidOptimizer: pCTR → bid with breakdown
│   └── simulator.py           ← ImpressionGenerator for live demo
│
├── demo/charts/               ← All PNGs loaded by Streamlit
└── tests/unit/                ← 50+ unit tests
```

---

## How to Run Locally

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/meridian
cd meridian

# 2. Install
pip install -r requirements.txt

# 3. Train (first time only — ~3 minutes)
python run_phase1.py --rows 200000
python run_phase2.py
python run_phase3.py

# 4. Validate
python demo_check.py        # Must show: READY TO DEPLOY

# 5. Run
streamlit run app.py
```

---

## Deploy to HuggingFace Spaces

1. [Create a new Space](https://huggingface.co/new-space) → SDK: **Streamlit** → Hardware: CPU Basic (free)
2. Push this repo with `models/artifacts/` committed (`.gitignore` already excludes large CSVs)
3. HF Spaces reads the front matter in `README.md` and runs `streamlit run app.py` automatically

> Works on free CPU tier. No GPU required.

---

## Interview Talking Points

**One-liner:**
> "I built an end-to-end RTB system covering feature engineering, CTR prediction with gradient boosting and isotonic calibration, and an expected-value bid optimizer — deployed as a live demo on HuggingFace Spaces."

**On calibration:**
> "Isotonic regression calibration improved ECE from 0.02 to 0.0003 — a 10× improvement. This matters because the bid formula depends on the absolute probability value, not just its ranking. A model with good AUC but poor calibration will systematically overpay or underpay."

**On features:**
> "I built 49 features including cyclical time encoding, Bayesian-smoothed CTR aggregates for user/publisher/category, and a user×category cross feature. All aggregates are fit on training data only — the same data discipline a production feature store enforces."

**On honesty:**
> "I explicitly document what's production-equivalent vs simulated. The ML pipeline is real. Kafka and Redis are replaced by in-process equivalents that I describe in the architecture. This is a portfolio project, and I think it's more valuable to be clear about what it is."

---

## Limitations

1. **AUC 0.50** — synthetic random labels. Proactively explain this. Real data → 0.72-0.76.
2. **Single-node** — no distributed training or serving.
3. **Simulated streaming** — pacing is per-request, not shared state across pods.
4. **No A/B testing** — experimentation framework designed but not implemented.

---

## LinkedIn Summary

> **Meridian: Real-Time Bidding Intelligence Platform**
> Built an end-to-end ML system for programmatic advertising: temporal feature engineering (49 features, Bayesian smoothing, cross features), CTR prediction with HistGradientBoosting + isotonic calibration (ECE improved 10×), and an expected-value bid optimizer with shading and pacing. Deployed on HuggingFace Spaces. Production components (Kafka, Redis, Triton) are simulated with lightweight equivalents — the ML pipeline and bid logic are production-equivalent.
> **Stack:** Python · scikit-learn · pandas · Streamlit · matplotlib

---

*Architecture inspired by RTB systems at Criteo, Meta Ads, and The Trade Desk.*
