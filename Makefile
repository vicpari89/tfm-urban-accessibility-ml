#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = temp_proj
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset: clean data/raw into data/interim and unify it into data/processed
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.data.dataset


## Same as `make data`, but running the notebooks 0.01-0.06 in order
.PHONY: unified
unified: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.data.dataset --notebooks


## Tune the hyperparameters in the 17 partitions, the feature sets and the sets of the sensitivity analysis (resumable) and write reports/results/best_params.json
.PHONY: tune
tune: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.tuning.tuning_run


## Tune the tree models with another seed and with 100 candidates (several hours) and run the matrix and the sensitivity for each; results in reports/results/variants/
.PHONY: tune-variants
tune-variants: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.tuning.tuning_variants


## Run the experiment matrix with the default and the tuned hyperparameters and write the 2 CSV in reports/results/
.PHONY: experiments
experiments: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.experiments_run


## Run the matrix for the feature sets of every viability threshold (sensitivity analysis) and write reports/results/sensitivity.csv
.PHONY: sensitivity
sensitivity: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.sensitivity_run

## Compute the importances of H6 (permutation, Gini and SHAP) of the three profiles and write the h6-*.csv in reports/results/
.PHONY: shap
shap: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.explain.explain_run

## Add noise to the test of the feature sets from images or maps and write reports/results/ruido.csv (several minutes)
.PHONY: noise
noise: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.noise_run

## Repeat the noise with the level 0.001 (and 0.1) into reports/results/ruido-nivel-minimo.csv, without touching ruido.csv
.PHONY: noise-nivel-minimo
noise-nivel-minimo: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.noise_run --level 0.1 --level 0.001 --output reports/results/ruido-nivel-minimo.csv

## Summarize ruido-nivel-minimo.csv (states, changes, loss) into reports/results/nivel-minimo/, without touching the main ruido-*.csv
.PHONY: noise-nivel-minimo-resumen
noise-nivel-minimo-resumen: requirements
	$(PYTHON_INTERPRETER) -m urban_accessibility_ml.modeling.noise_summary --noise-file reports/results/ruido-nivel-minimo.csv --folder reports/results/nivel-minimo

## Build the documentation site in docs/site/ (runs the notebooks; EXECUTE=0 skips it)
.PHONY: docs
docs:
	bash scripts/build_docs.sh


#################################################################################
# Self Documenting Commands                                                    #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
