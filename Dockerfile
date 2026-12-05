# AeroSentinel RUL API: onnxruntime only (no torch, no lightgbm).
#   make fetch-models   # or: uv run python -m aerosentinel.serve.export_onnx
#   docker build -t aerosentinel-api:0.6 .
#   docker run --rm -p 8000:8000 aerosentinel-api:0.6
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements/serve.txt /tmp/serve.txt
RUN pip install -r /tmp/serve.txt && rm /tmp/serve.txt \
    && useradd --create-home --uid 1000 app

# Only the torch-free modules the service imports (export/replay stay out of the image).
COPY src/aerosentinel/__init__.py src/aerosentinel/features.py aerosentinel/
COPY src/aerosentinel/uncertainty/__init__.py src/aerosentinel/uncertainty/conformal.py \
     aerosentinel/uncertainty/
COPY src/aerosentinel/serve/__init__.py src/aerosentinel/serve/api.py \
     src/aerosentinel/serve/engine.py src/aerosentinel/serve/schemas.py \
     src/aerosentinel/serve/baseline_fit.py src/aerosentinel/serve/onnx_graphs.py \
     aerosentinel/serve/
COPY models/serve/ models/serve/

ENV PYTHONPATH=/app \
    AEROSENTINEL_MODEL_DIR=/app/models/serve

# Fail the build if the service needs anything outside the image (e.g. torch).
RUN python -c "import aerosentinel.serve.api, importlib.util as u; \
assert u.find_spec('torch') is None and u.find_spec('lightgbm') is None"

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "aerosentinel.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
