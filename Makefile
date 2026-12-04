.PHONY: install up ingest dev test lint

install:
	pip install -e ".[dev]"

up:
	docker compose up -d --build

ingest:
	docker compose exec api python -m app.ingest

dev:
	uvicorn app.main:app --reload

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
