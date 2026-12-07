.PHONY: setup ingest validate dataset train optimize governance figures api dashboard lint test

setup:
	uv sync --all-groups

ingest:
	uv run python -m src.data.ingest

validate:
	uv run python -m src.data.validate

dataset:
	uv run python -m src.features.build_dataset

train:
	uv run python -m src.models.train_uplift

optimize:
	uv run python -m src.models.policy_optimizer

governance:
	uv run python -m src.monitoring.governance_audit

figures:
	uv run python -m src.reporting.build_figures

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	uv run streamlit run app/dashboard.py

lint:
	uv run ruff check .

test:
	uv run pytest -v
