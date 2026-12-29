# SynthSim & DST481 Research Reproducibility Makefile
# Run `make help` to list available targets.

PYTHON ?= .venv/bin/python
VENV   ?= .venv
PROVIDER ?= stub

.DEFAULT_GOAL := help
.PHONY: help venv install test test-dst481 test-all coverage lint schema \
        reproduce reproduce-poc reproduce-eval reproduce-dst481 reproduce-all \
        phase1 phase2 phase3 phase4 phase5 clean

help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

venv: ## Create a local virtual environment
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip

install: venv ## Install SynthSim (editable) with dev and study dependencies
	$(PYTHON) -m pip install -e ".[dev,study]"

test: ## Run the offline SynthSim unit & evaluation test suite (437 tests)
	$(PYTHON) -m pytest tests/

test-dst481: ## Run the offline DST481 dissertation test suite (25 tests)
	$(PYTHON) -m pytest studies/dst481_gcro/tests/

test-all: test test-dst481 ## Run ALL offline test suites across SynthSim + DST481 (462 tests)

coverage: ## Run SynthSim tests with branch coverage report for src/synthsim
	$(PYTHON) -m coverage run -m pytest tests/
	$(PYTHON) -m coverage report --show-missing

lint: ## Check formatting and linting with ruff
	$(PYTHON) -m ruff check src/ tests/ scripts/

schema: ## Regenerate docs/report.schema.json from the Pydantic Report model
	$(PYTHON) scripts/export_schema.py

reproduce-poc: ## Recompute same-seed similarity metrics from recorded POC traces (offline)
	$(PYTHON) scripts/compare_runs.py --runs-dir results/poc/runs

phase1: ## Run Phase 1 context-attribution pilot (deterministic stub by default)
	$(PYTHON) scripts/context_ablation.py --provider $(PROVIDER) --repeats 2 \
		--out /tmp/synthsim_phase1_check.json

phase2: ## Run Phase 2 board-dynamics pilot (deterministic stub by default)
	$(PYTHON) scripts/board_pilot.py --provider $(PROVIDER) \
		--out /tmp/synthsim_phase2_check.json \
		--trace-out /tmp/synthsim_phase2_check.trace.json

phase3: ## Re-score Phase 3 human-fidelity labelled fixture (offline)
	$(PYTHON) scripts/evaluate_benchmark.py \
		--items data/fixtures/evaluation/benchmark_fixture.json \
		--out /tmp/synthsim_phase3_check.json

phase4: ## Re-score Phase 4 forecast comparison labelled fixture (offline)
	$(PYTHON) scripts/evaluate_forecast.py \
		--pairs data/fixtures/evaluation/forecast_fixture.json \
		--out /tmp/synthsim_phase4_check.json

phase5: ## Re-score Phase 5 report-usefulness labelled fixture (offline)
	$(PYTHON) scripts/evaluate_usability.py \
		--ratings data/fixtures/evaluation/usability_fixture.json \
		--out /tmp/synthsim_phase5_check.json

reproduce-eval: phase1 phase2 phase3 phase4 phase5 ## Re-verify all 5 SynthSim evaluation phases offline

reproduce: reproduce-poc reproduce-eval ## Run all offline SynthSim metric verifications

reproduce-dst481: ## Recompute all DST481 tables, figures, registry & M1-M13 metrics offline
	$(PYTHON) studies/dst481_gcro/tools/reproduce_all.py

reproduce-all: reproduce reproduce-dst481 ## Run ALL offline metric reproductions (SynthSim + DST481)

clean: ## Remove caches and temporary build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist *.egg-info
