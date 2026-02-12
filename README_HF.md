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

# Meridian · Real-Time Bidding Intelligence Platform

An end-to-end ML system for programmatic advertising:
predicts click-through rate and optimises bids in real time.

## Live Demo Tabs
- **Overview** — Architecture, tech stack, real vs simulated
- **Feature Engineering** — 49-feature pipeline with distribution charts
- **Model Performance** — AUC-ROC, calibration, feature importance
- **Live Bid Simulator** — Interactive CTR prediction + bid decision engine

## Local Setup
```bash
git clone <your-repo>
cd meridian
pip install -r requirements.txt

# Run all phases (generates model artifacts)
python run_phase1.py --rows 200000
python run_phase2.py
python run_phase3.py

# Launch demo
streamlit run app.py
```

## Architecture
```
Bid Request → Feature Engineering (49 features)
           → CTR Model (HistGradientBoosting)
           → Bid Optimizer (EV × shading × pacing)
           → Bid Response (<100ms)
```

## Tech Stack
`scikit-learn` · `pandas` · `numpy` · `streamlit` · `matplotlib` · `joblib`
