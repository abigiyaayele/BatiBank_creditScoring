.PHONY: setup check pipeline demo score api test lint format clean

setup:  ## Install the locked dependencies
	uv sync

check:  ## Check data/raw/training.csv
	uv run batibank check

pipeline:  ## Check, train, test and write models/ and reports/
	uv run batibank train

demo:  ## The same workflow on made-up transactions, written to demo/
	uv run batibank sample
	uv run batibank train --data demo/training.csv --artifacts demo/models --reports demo/reports

score:  ## Score every customer in the data on its last day, to demo/scores.csv
	uv run batibank score --output demo/scores.csv

api:  ## http://localhost:8000/docs
	uv run uvicorn --factory batibank_scoring.api:from_environment

test:
	uv run pytest --cov=batibank_scoring --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

clean:  ## Delete the demo output
	rm -rf demo
