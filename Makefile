# ── Meridian Makefile ─────────────────────────────────────────────────────────
.PHONY: help install phase1 test clean lint

PYTHON := python3
PIP    := pip3

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install all dependencies
	$(PIP) install -r requirements.txt --break-system-packages

phase1:  ## Run Phase 1 pipeline (500k rows)
	$(PYTHON) run_phase1.py --rows 500000

phase1-dev:  ## Run Phase 1 pipeline (50k rows, fast dev mode)
	$(PYTHON) run_phase1.py --rows 50000 --force

test:  ## Run unit tests
	$(PYTHON) -m pytest tests/ -v --tb=short

test-phase1:  ## Run Phase 1 unit tests only
	$(PYTHON) -m pytest tests/unit/test_phase1.py -v

clean:  ## Remove generated data files (keeps raw data)
	rm -f data/processed/criteo_*.csv data/processed/criteo_*.parquet
	rm -f data/processed/*_metadata.json data/processed/pipeline_run.json
	rm -f data/synthetic/criteo_synthetic.txt
	rm -f monitoring/evidently-reports/*.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

lint:  ## Run ruff linter
	ruff check . --fix

generate-demo:  ## Generate synthetic demo auction events
	$(PYTHON) -m data.synthetic.auction_generator --auctions 1000

download-instructions:  ## Print Criteo dataset download instructions
	$(PYTHON) -m data.raw.criteo.download --instructions
