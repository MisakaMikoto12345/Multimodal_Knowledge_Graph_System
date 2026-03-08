.PHONY: install dev format lint test run-api run-web docker-up docker-down

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

format:
	ruff check --fix .
	ruff format .

lint:
	ruff check .

test:
	pytest tests/ -v

run-api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-web:
	streamlit run web/app.py --server.port 8501

docker-up:
	docker compose up -d

docker-down:
	docker compose down
