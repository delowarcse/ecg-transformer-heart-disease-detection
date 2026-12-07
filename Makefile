.PHONY: install test lint data experiments report

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests && ruff format --check src tests

data:
	ecgdx prepare

experiments:
	bash scripts/run_experiments.sh

report:
	ecgdx report
