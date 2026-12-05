# AeroSentinel — common tasks. Every target runs through uv (never pip).
.PHONY: setup data-cmapss data-ncmapss test test-all lint train report app api \
	export package-models fetch-models bench bundle docker-build docker-run space screenshots \
	site-data site site-dev site-screens

setup:
	uv sync

data-cmapss:
	uv run python scripts/download_data.py cmapss

data-ncmapss:
	uv run python scripts/download_data.py ncmapss

test:
	uv run pytest -q -m "not slow"

test-all:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

# Usage: make train EXP=<dataset>_<model>_<setting>
train:
	@test -n "$(EXP)" || { echo "usage: make train EXP=<dataset>_<model>_<setting>"; exit 2; }
	uv run python -m aerosentinel.train experiment=$(EXP)

report:
	@if [ -f scripts/make_tables.py ]; then \
		uv run python scripts/make_tables.py; \
	else \
		echo "scripts/make_tables.py does not exist yet (arrives in Phase 1)."; \
	fi

app:
	uv run streamlit run app/dashboard.py

api:
	uv run uvicorn aerosentinel.serve.api:app --reload

# --- Phase 6: serving ---------------------------------------------------------
IMAGE ?= aerosentinel-api:0.6
MODEL_VERSION ?= models-2026.12

# Download + verify the exported model from the GitHub release (no data or training needed).
fetch-models:
	python3 scripts/fetch_models.py

# Re-export models/serve from the trained Phase 4 run (needs data + outputs/).
export:
	uv run python -m aerosentinel.serve.export_onnx

package-models:
	python3 scripts/package_models.py --version $(MODEL_VERSION)

bench:
	uv run python scripts/benchmark_serving.py

bundle:
	uv run python scripts/build_demo_bundle.py

docker-build:
	@test -f models/serve/manifest.json || { echo "models/serve missing: run make fetch-models"; exit 2; }
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE)

# Stage the Hugging Face Space (Docker SDK) into build/hf-space/.
space:
	python3 scripts/stage_space.py

# Playwright screenshots of every dashboard view (+ replay GIF with ffmpeg).
screenshots:
	uv run python scripts/screenshot_dashboard.py --gif

# --- Phase 6b: landing page (site/) --------------------------------------------
# Every number on the page: reports/results -> site/data.json.
site-data:
	python3 scripts/make_site_data.py

site:
	cd site && npm ci && npm run build

site-dev:
	cd site && npm run dev

# Playwright screenshots of every section (+ scroll GIF) into reports/figures/site/.
site-screens:
	uv run python scripts/screenshot_site.py --gif
