.PHONY: setup pdfs ingest index ask eval extract app test lint docker

setup:            ## install dependencies and create .env
	uv sync
	@test -f .env || cp .env.example .env

pdfs:             ## download the open-access PDFs listed in data/sources.csv
	uv run python scripts/download_pdfs.py

ingest:           ## PDFs -> data/chunks.jsonl
	uv run python -m lubrirag.ingest

index:            ## chunks -> Chroma vector index
	uv run python -m lubrirag.index

ask:              ## make ask Q="your question"
	uv run python -m lubrirag.rag "$(Q)"

eval:             ## retrieval metrics logged to MLflow (see: uv run mlflow ui)
	uv run python -m lubrirag.evaluate

extract:          ## chunks -> data/measurements.csv
	uv run python -m lubrirag.extract

app:              ## Streamlit interface on http://localhost:8501
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q

lint:
	uv run ruff check .

docker:           ## full local demo in containers
	docker compose up --build
