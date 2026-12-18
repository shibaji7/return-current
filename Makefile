.DEFAULT_GOAL := help

PYTHON ?= python
ENV    ?= retcur
export MPLBACKEND = Agg

.PHONY: help env env-lock install test coverage verify figures figures-all electrojet-figures fem-figures depth-figures fem-shelf-figures concept-figures docs-figures proof clean clean-outputs

help: ## Show available make targets
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z0-9_.-]+:.*##/ {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

env: ## Create the conda environment (retcur) from environment.yml
	conda env create -f environment.yml

env-lock: ## Re-export exact versions of the retcur env to environment.lock.yml
	{ echo "# Exact package versions of the tested '$(ENV)' environment (conda env export --no-builds)."; \
	  echo "# Recreate with: conda env create -f environment.lock.yml && conda activate $(ENV) && pip install -e . --no-deps"; \
	  conda env export -n $(ENV) --no-builds | grep -v '^prefix:' | grep -viE '^\s+- return-current(==|$$)' | sed '$${/^  - pip:$$/d}'; } > environment.lock.yml

install: ## Install this package in editable mode into the active env
	$(PYTHON) -m pip install -e . --no-deps

test: ## Run the test suite
	$(PYTHON) -m pytest

coverage: ## Run tests with a coverage report
	$(PYTHON) -m pytest --cov --cov-report=term-missing --cov-report=html

verify: ## Plain-print acceptance checks (no pytest)
	$(PYTHON) scripts/verify_checks.py

figures: ## Paper-facing figures + tables -> outputs/
	$(PYTHON) scripts/make_all_figures.py

figures-all: ## Also the E(z) diagnostic figures
	$(PYTHON) scripts/make_all_figures.py --include-e-diagnostics

electrojet-figures: ## Finite-electrojet figures (PV98 profiles, ground and return current) -> outputs/
	$(PYTHON) scripts/make_electrojet_figures.py

fem-figures: ## FEM feasibility study, FEM electrojet, coast and sea-floor figures (about 12 min) -> outputs/fem/
	$(PYTHON) scripts/fem_feasibility.py
	$(PYTHON) scripts/make_fem_electrojet_figures.py
	$(PYTHON) scripts/make_fem_coast_figures.py
	$(PYTHON) scripts/make_fem_seafloor_figures.py

depth-figures: ## How deep the induced current goes: theory, maps and sections at depth (about 6 min) -> outputs/depth/
	$(PYTHON) scripts/make_depth_figures.py

fem-shelf-figures: ## Continental shelf (2.5-D FEM, about 15 min) and the local CIM vs FEM at a coast -> outputs/fem/
	$(PYTHON) scripts/make_fem_shelf_figures.py
	$(PYTHON) scripts/make_local_cim_figures.py

concept-figures: ## 3-D and map-view illustrations of where the return currents are; the US Atlantic margin by thin sheet (first run downloads ETOPO1 to data/, about 12 min) -> outputs/illustrations/
	$(PYTHON) scripts/make_concept_figures.py
	$(PYTHON) scripts/make_atlantic_figures.py

docs-figures: ## Regenerate figures and copy them into docs/figures (tracked)
	$(PYTHON) scripts/make_all_figures.py --docs
	$(PYTHON) scripts/make_electrojet_figures.py --docs
	$(PYTHON) scripts/fem_feasibility.py --docs
	$(PYTHON) scripts/make_fem_electrojet_figures.py --docs
	$(PYTHON) scripts/make_fem_coast_figures.py --docs
	$(PYTHON) scripts/make_fem_seafloor_figures.py --docs
	$(PYTHON) scripts/make_depth_figures.py --docs
	$(PYTHON) scripts/make_fem_shelf_figures.py --docs
	$(PYTHON) scripts/make_concept_figures.py --docs
	$(PYTHON) scripts/make_local_cim_figures.py --docs
	$(PYTHON) scripts/make_atlantic_figures.py --docs

proof: ## True-size A4 proof PDFs of the figures (check legibility at 100 % zoom)
	$(PYTHON) scripts/make_a4_proof.py outputs/return_current/*.png -o outputs/return_current/a4_proof.pdf
	$(PYTHON) scripts/make_a4_proof.py outputs/electrojet_cim/*.png -o outputs/electrojet_cim/a4_proof.pdf
	$(PYTHON) scripts/make_a4_proof.py outputs/fem/fem_*.png outputs/fem/local_*.png -o outputs/fem/a4_proof.pdf
	$(PYTHON) scripts/make_a4_proof.py outputs/depth/*.png -o outputs/depth/a4_proof.pdf
	$(PYTHON) scripts/make_a4_proof.py outputs/illustrations/*.png -o outputs/illustrations/a4_proof.pdf

clean: ## Remove caches and build/coverage artefacts (keeps outputs/)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage .coverage.* coverage.xml htmlcov build dist src/*.egg-info
	find . -path ./private -prune -o -type d -name '__pycache__' -prune -exec rm -rf {} +

clean-outputs: ## Delete generated figures and tables in outputs/
	rm -rf outputs/
