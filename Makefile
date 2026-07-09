# LA Housing — reproducible build. `make all` regenerates every figure, table, and the paper.
.PHONY: all env analysis paper test lint clean reset help
.DEFAULT_GOAL := help

PY ?= python3
VENV := .venv
BIN := $(VENV)/bin
export PYTHONPATH := src
export PYTHONWARNINGS := ignore

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

env:  ## Create an isolated virtualenv with the locked dependencies
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-lock.txt
	$(BIN)/pip install -e .

analysis:  ## Run the baseline pipeline -> figures/ + tables/
	$(PY) -m la_housing.pipeline

full:  ## Run the FULL pipeline: baseline + tuned sweep + causal ML (long; overnight)
	$(PY) -m la_housing.pipeline_full

paper: full  ## Build the PDF paper (depends on all generated figures/tables)
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

test:  ## Run the test suite
	$(PY) -m pytest -q

lint:  ## Lint with ruff
	ruff check src tests

clean:  ## Remove generated figures, tables, and LaTeX build artifacts
	rm -f figures/*.pdf figures/*.png tables/*.tex tables/*.json
	cd paper && latexmk -C >/dev/null 2>&1 || true

reset: clean  ## clean + remove the virtualenv
	rm -rf $(VENV)

all: full paper  ## Regenerate everything (full analysis + paper)
