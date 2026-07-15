.PHONY: install test lint typecheck run compile validate

install:
	python -m pip install -e '.[dev]'

test:
	pytest

lint:
	ruff check src tests

typecheck:
	mypy src

compile:
	python -m compileall -q src tests

run:
	uvicorn sciquery.main:app --host 127.0.0.1 --port 8000 --reload

validate: compile test lint
