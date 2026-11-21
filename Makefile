# RAG - Makefile
# All commands run inside the uv-managed environment.

.PHONY: install run debug lint lint-strict clean

ARGS ?= --help

install:
	uv sync

run:
	uv run python -m src ${ARGS}

debug:
	uv run python -m pdb -m src

lint:
	uv run flake8 ./src
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 ./src
	uv run mypy . --strict

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .mypy_cache .pytest_cache
	rm -rf data/output
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
