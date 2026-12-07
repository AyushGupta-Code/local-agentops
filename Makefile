.PHONY: install run test lint format evals eval-worker

install:
	pip install -e .[dev]

run:
	uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

test:
	pytest

evals:
	python -m scripts.evaluate_agents --scenarios tests/fixtures/agents/scenarios.json

eval-worker:
	python -m scripts.evaluation_worker

lint:
	ruff check app tests
	mypy app

format:
	ruff check --fix app tests
