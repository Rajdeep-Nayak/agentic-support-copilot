.PHONY: install up ingest seed dev mcp test lint eval eval-smoke

install:
	pip install -e ".[dev]"

up:
	docker compose up -d --build

ingest:
	docker compose exec api python -m app.ingest

seed:
	docker compose exec api python -m app.ops.seed

mcp:
	python -m mcp_server.novamart_ops

dev:
	uvicorn app.main:app --reload

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

eval:
	python -m evals.run all

eval-smoke:
	python -m evals.run all --smoke --gate
