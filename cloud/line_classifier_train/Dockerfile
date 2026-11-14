FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_PROJECT_ENVIRONMENT=/app/.venv \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

COPY src/line-classifier/pyproject.toml src/line-classifier/uv.lock /app/src/line-classifier/
RUN uv sync --frozen --project src/line-classifier --extra nn
RUN uv pip install --python /app/.venv/bin/python google-cloud-storage google-cloud-secret-manager

COPY src/line-classifier /app/src/line-classifier
COPY src/jd-parser/clause_router.py /app/src/jd-parser/clause_router.py
COPY schemas/models.py /app/schemas/models.py
COPY data/labels/lines /app/data/labels/lines
COPY cloud/line_classifier_train/run.py /app/cloud/line_classifier_train/run.py
COPY cloud/line_classifier_train/steps.py /app/cloud/line_classifier_train/steps.py

ENTRYPOINT ["/app/.venv/bin/python", "cloud/line_classifier_train/run.py"]
