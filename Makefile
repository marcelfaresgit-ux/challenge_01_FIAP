PYTHON ?= python

.PHONY: install lint test train run-api

install:
	$(PYTHON) -m pip install -e .[dev]

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test:
	$(PYTHON) -m pytest

train:
	$(PYTHON) -m churn_prediction.models.train

run-api:
	$(PYTHON) -m uvicorn churn_prediction.api.main:app --reload
