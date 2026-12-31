.PHONY: setup check sample test lint format clean

setup:  ## Install the locked dependencies
	uv sync

check:  ## Check data/raw/training.csv
	uv run batibank check

sample:  ## Write made-up transactions to demo/training.csv
	uv run batibank sample

test:
	uv run pytest --cov=batibank_scoring --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

clean:  ## Delete everything the commands above can rebuild
	rm -rf artifacts demo
